#include "compilerinfra/Terminal.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

namespace compilerinfra {

TerminalPrinter TerminalPrinter::llvmIR(PackageFn package) {
  TerminalPrinter printer;
  printer.mode = Mode::LLVMIR;
  printer.forbidCodeStringAttrs = true;
  printer.package = std::move(package);
  printer.llvmTranslate =
      [](mlir::ModuleOp mod) -> llvm::Expected<std::string> {
    mlir::DialectRegistry registry;
    mlir::registerBuiltinDialectTranslation(registry);
    mlir::registerLLVMDialectTranslation(registry);
    mod->getContext()->appendDialectRegistry(registry);

    llvm::LLVMContext llvmContext;
    std::unique_ptr<llvm::Module> llvmModule =
        mlir::translateModuleToLLVMIR(mod, llvmContext);
    if (!llvmModule)
      return llvm::createStringError(
          "failed to translate terminal MLIR module to LLVM IR");
    std::string verifyErr;
    llvm::raw_string_ostream verifyStream(verifyErr);
    if (llvm::verifyModule(*llvmModule, &verifyStream))
      return llvm::createStringError("invalid translated LLVM IR: " +
                                     verifyStream.str());

    std::string llvmText;
    llvm::raw_string_ostream llvmStream(llvmText);
    llvmModule->print(llvmStream, nullptr);
    llvmStream.flush();
    return llvmText;
  };
  return printer;
}

} // namespace compilerinfra
