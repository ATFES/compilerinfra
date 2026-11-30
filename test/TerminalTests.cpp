#include "compilerinfra/Terminal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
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
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  testLocalPrinterAndTemplates(ctx);
  return 0;
}
