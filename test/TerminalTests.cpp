#include "compilerinfra/Assembly.h"
#include "compilerinfra/Terminal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <type_traits>

using namespace compilerinfra;
using namespace mlir;

namespace {
void testLocalPrinterAndTemplates(MLIRContext &ctx) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main(%a: i32, %b: i32) -> i32 {
        %c = arith.addi %a, %b {ci.implementation = "exits/demo::fast_add", tag = "vec4"} : i32
        return %c : i32
      }
    }
  )mlir",
                                         &ctx);
  assert(mod && "failed to parse test IR");

  TerminalPrinter printer;
  printer.implementationSymbols["exits/demo::fast_add"] = "__demo_add_v4";
  printer.operations["builtin.module"] =
      PrintRule::regionFormat("/* module */", "", "", "", false);
  printer.operations["func.func"] = PrintRule::local(
      [](const LocalOpView &op, PrintPoint pt, PrintContext &p) {
        if (pt == PrintPoint::Enter) {
          auto sym = op.attrOfType<StringAttr>("sym_name");
          p.line("fn " + sym.getValue() + " {");
          ++p.indent;
        } else if (pt == PrintPoint::Leave) {
          --p.indent;
          p.line("}");
        }
        return llvm::Error::success();
      });
  printer.operations["arith.addi"] =
      PrintRule::format("$r0 = $symbol($0, $1) /* {tag} */;");
  printer.operations["func.return"] = PrintRule::format("return $0;");
  printer.package = [](DictionaryAttr, const auto &files,
                       llvm::raw_pwrite_stream &out) {
    out << files.at("");
    return llvm::Error::success();
  };

  assert(!printer.operations["arith.addi"].isCustom());
  assert(!printer.operations["func.func"].isCustom());

  auto rawOpFn = [](Operation &, PrintPoint, PrintContext &) {
    return llvm::Error::success();
  };
  static_assert(!std::is_constructible_v<PrintRule, decltype(rawOpFn)>,
                "Operation& callback must not implicitly convert to PrintRule");
  PrintRule explicitCustom = PrintRule::custom(rawOpFn, "audited_escape");
  assert(explicitCustom.isCustom());
  assert(explicitCustom.reason() == "audited_escape");

  llvm::SmallString<256> buf;
  llvm::raw_svector_ostream os(buf);
  llvm::cantFail(printer.emit(mod->getOperation(), os));
  llvm::StringRef text = buf.str();
  assert(text.contains("v2 = __demo_add_v4(v0, v1) /* vec4 */;"));
  assert(text.contains("return v2;"));
}

void testLLVMIRTerminalPrinter(MLIRContext &ctx) {
  auto validMod = parseSourceString<ModuleOp>(R"mlir(
    module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu"} {
      llvm.func @ext_microkernel(i32) -> i32
      llvm.func @vec_add(%a: i32, %b: i32) -> i32 {
        %sum = llvm.add %a, %b : i32
        %res = llvm.call @ext_microkernel(%sum) {ci.implementation = "exits/x86::ukernel_i32"} : (i32) -> i32
        llvm.return %res : i32
      }
    }
  )mlir",
                                              &ctx);
  assert(validMod && "failed to parse valid llvm dialect module");

  TargetProfile target;
  target.name = "x86";
  target.reuse = Reuse::Vendor;
  ImplementationContract impl;
  impl.name = "ukernel_i32";
  impl.operation = "llvm.call";
  impl.symbol = "ext_microkernel";
  impl.estimator = "exits/x86::est";
  impl.available = [](const TargetProfile &) { return llvm::Error::success(); };
  impl.verify = [](Operation *) { return success(); };
  target.implementations["exits/x86::ukernel_i32"] = impl;
  target.implementationOps.insert("llvm.call");

  // 1. Direct LLVM IR emission without package wrapper.
  TerminalPrinter direct = TerminalPrinter::llvmIR();
  assert(direct.mode == TerminalPrinter::Mode::LLVMIR);
  assert(succeeded(direct.verify(validMod->getOperation(), target)));
  llvm::SmallString<512> rawBuf;
  llvm::raw_svector_ostream rawOS(rawBuf);
  llvm::cantFail(direct.emit(validMod->getOperation(), rawOS));
  llvm::StringRef llText = rawBuf.str();
  assert(llText.contains("define i32 @vec_add(i32 %0, i32 %1)"));
  assert(llText.contains("add i32"));
  assert(llText.contains("call i32 @ext_microkernel"));

  // 2. Packaged LLVM IR emission receives {"module.ll": ...} + runtimeSources.
  bool sawModuleLL = false;
  bool sawRuntimeHelper = false;
  TerminalPrinter packaged = TerminalPrinter::llvmIR(
      [&](DictionaryAttr, const std::map<std::string, std::string> &files,
          llvm::raw_pwrite_stream &out) -> llvm::Error {
        sawModuleLL = files.count("module.ll") &&
                      llvm::StringRef(files.at("module.ll"))
                          .contains("define i32 @vec_add");
        sawRuntimeHelper = files.count("exits/x86::ukernel_i32") &&
                           files.at("exits/x86::ukernel_i32") == "/* helper */";
        out << files.at("module.ll");
        return llvm::Error::success();
      });
  packaged.runtimeSources["exits/x86::ukernel_i32"] = "/* helper */";
  llvm::SmallString<512> pkgBuf;
  llvm::raw_svector_ostream pkgOS(pkgBuf);
  llvm::cantFail(packaged.emit(validMod->getOperation(), pkgOS));
  assert(sawModuleLL && sawRuntimeHelper);

  // 3. Reject non-empty operations map in Mode::LLVMIR (no custom rule backdoor).
  TerminalPrinter illegalHybrid = TerminalPrinter::llvmIR();
  illegalHybrid.operations["llvm.add"] = PrintRule::format("bad");
  {
    ScopedDiagnosticHandler handler(&ctx, [](Diagnostic &) { return success(); });
    assert(failed(illegalHybrid.verify(validMod->getOperation(), target)));
  }

  // 4. Reject unlowered arith / func operations with location-anchored diagnostics.
  auto unloweredArith = parseSourceString<ModuleOp>(R"mlir(
    module {
      llvm.func @bad_arith(%a: i32, %b: i32) -> i32 {
        %c = arith.addi %a, %b : i32
        llvm.return %c : i32
      }
    }
  )mlir",
                                                    &ctx);
  assert(unloweredArith && "failed to parse unlowered arith module");
  std::string capturedDiag;
  {
    ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
      capturedDiag = d.str();
      return success();
    });
    assert(failed(direct.verify(unloweredArith->getOperation(), target)));
  }
  assert(llvm::StringRef(capturedDiag)
             .contains("unlowered non-llvm operation in llvmir terminal module: arith.addi"));

  auto unloweredFunc = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @bad_func(%a: i32) -> i32 {
        return %a : i32
      }
    }
  )mlir",
                                                   &ctx);
  assert(unloweredFunc && "failed to parse unlowered func module");
  capturedDiag.clear();
  {
    ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
      capturedDiag = d.str();
      return success();
    });
    assert(failed(direct.verify(unloweredFunc->getOperation(), target)));
  }
  assert(llvm::StringRef(capturedDiag)
             .contains("unlowered non-llvm operation in llvmir terminal module: func.func"));

  // 5. Reject unknown ci.implementation on llvm.call via checkImplementationForOp.
  auto badImplMod = parseSourceString<ModuleOp>(R"mlir(
    module {
      llvm.func @ext_microkernel(i32) -> i32
      llvm.func @bad_impl(%a: i32) -> i32 {
        %res = llvm.call @ext_microkernel(%a) {ci.implementation = "exits/x86::missing"} : (i32) -> i32
        llvm.return %res : i32
      }
    }
  )mlir",
                                                &ctx);
  assert(badImplMod);
  capturedDiag.clear();
  {
    ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
      capturedDiag = d.str();
      return success();
    });
    assert(failed(direct.verify(badImplMod->getOperation(), target)));
  }
  assert(llvm::StringRef(capturedDiag).contains("unknown target implementation"));
}
} // namespace

namespace compilerinfra {
class InstalledProduct {
public:
  static llvm::Expected<Compiler> link(const Assembly &a,
                                       const llvm::json::Object &manifest,
                                       const llvm::json::Object &config) {
    return a.link(manifest, config);
  }
};
} // namespace compilerinfra

namespace {
void testLinkedLLVMIRCompiler() {
  Assembly assembly;
  assembly.bind("frontend/python", [](Unit &u) {
    u.dialects = [](DialectRegistry &r) { r.insert<LLVM::LLVMDialect>(); };
  });
  assembly.bind("levels/algorithm/demo", [](Unit &u) {
    u.boundaries.push_back(
        {Boundary{"imported",
                  [](OpPassManager &, const TargetProfile &) {
                    return llvm::Error::success();
                  },
                  [](ModuleOp, const TargetProfile &) { return success(); }},
         SourceRef{"test/TerminalTests.cpp", 1}});
  });
  assembly.bind("exits/x86", [](Unit &u) {
    u.dialects = [](DialectRegistry &r) { r.insert<LLVM::LLVMDialect>(); };
    u.boundaries.push_back(
        {Boundary{"legal",
                  [](OpPassManager &, const TargetProfile &) {
                    return llvm::Error::success();
                  },
                  [](ModuleOp, const TargetProfile &) { return success(); }},
         SourceRef{"test/TerminalTests.cpp", 2}});
    u.exit = Located<ExitImplementation>{
        ExitImplementation{nullptr, TerminalPrinter::llvmIR()},
        SourceRef{"test/TerminalTests.cpp", 3}};
  });
  auto manifestVal = llvm::cantFail(llvm::json::parse(R"json({
    "levels": [{"name": "algorithm"}],
    "nodes": {
      "demo": {
        "level": "algorithm",
        "at": "entry",
        "boundaries": ["imported"],
        "path": ["demo@imported"],
        "unit": "levels/algorithm/demo"
      }
    },
    "exits": {
      "x86": {
        "at": "demo@imported",
        "boundaries": ["legal"],
        "path": ["demo@imported", "x86@legal"],
        "unit": "exits/x86"
      }
    },
    "units": {
      "frontend/python": {"owner": "frontend/python", "allowed": ["levels/algorithm/demo"]},
      "levels/algorithm/demo": {"owner": "levels/algorithm/demo", "allowed": []},
      "exits/x86": {"owner": "exits/x86", "allowed": ["levels/algorithm/demo"]}
    },
    "product": {"frontend": {"language": "python"}},
    "runtimes": {}
  })json"));
  llvm::json::Object emptyCfg;
  auto linked = llvm::cantFail(
      InstalledProduct::link(assembly, *manifestVal.getAsObject(), emptyCfg));
  const auto *x86Status = linked.describe().getObject("exits")->getObject("x86");
  if (!x86Status || x86Status->getBoolean("valid") != true ||
      x86Status->getString("terminal_mode") != "llvmir")
    std::abort();

  llvm::StringRef ir = R"mlir(
    module {
      llvm.func @vec_add(%a: i32, %b: i32) -> i32 {
        %sum = llvm.add %a, %b : i32
        llvm.return %sum : i32
      }
    }
  )mlir";
  auto compiled =
      llvm::cantFail(linked.compile("x86", llvm::MemoryBufferRef(ir, "test.mlir")));
  llvm::StringRef llOut(compiled.data(), compiled.size());
  if (!llOut.contains("define i32 @vec_add(i32"))
    std::abort();
}
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  testLocalPrinterAndTemplates(ctx);
  testLLVMIRTerminalPrinter(ctx);
  testLinkedLLVMIRCompiler();
  return 0;
}
