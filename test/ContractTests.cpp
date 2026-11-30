#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "compilerinfra/Product.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include <cassert>

using namespace compilerinfra;
using namespace mlir;

namespace {
void testTypedContractsAndNumericalFlags(MLIRContext &ctx) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @strict_fn(%x: memref<16x64xbf16>, %y: memref<16x64xbf16>) {
        %0 = arith.constant 0.0 : f32
        %1 = arith.addf %0, %0 : f32
        memref.copy %x, %y : memref<16x64xbf16> to memref<16x64xbf16>
        return
      }
    }
  )mlir",
                                         &ctx);
  assert(mod && "failed to parse test IR");

  auto fn = *mod->getOps<func::FuncOp>().begin();
  Operation *addOp = nullptr;
  Operation *copyOp = nullptr;
  fn.walk([&](Operation *op) {
    if (llvm::isa<arith::AddFOp>(op))
      addOp = op;
    if (llvm::isa<memref::CopyOp>(op))
      copyOp = op;
  });
  assert(addOp && copyOp);
  setDenormalMode(fn, llvm::DenormalMode::getDynamic());
  assert(effectiveDenormalMode(addOp, llvm::DenormalMode::getPreserveSign()) ==
         llvm::DenormalMode::getDynamic());
  assert(!allowsSubnormalFlush(addOp));
  fn->removeAttr("denormal-fp-math");

  bool effectsKnown = true;
  EffectMask fnEff = observedMemoryEffects(fn.getOperation(), &effectsKnown);
  assert(!effectsKnown && fnEff == EffectMask::All);

  TargetProfile target;
  target.name = "demo";
  target.reuse = Reuse::Vendor;

  ImplementationContract ftzImpl;
  ftzImpl.name = "brgemm_bf16_ftz";
  ftzImpl.operation = "memref.copy";
  ftzImpl.symbol = "brgemm_bf16";
  ftzImpl.estimator = "exits/demo::est";
  ftzImpl.available = [](const TargetProfile &) {
    return llvm::Error::success();
  };
  TypedContract tc;
  tc.operandTypes = {ScalarTypeKind::BF16};
  tc.accumulatorTypes = {ScalarTypeKind::F32};
  tc.shape.minOperands = 2;
  tc.shape.maxOperands = 2;
  tc.shape.operandRanks = {2, 2};
  tc.layout.minAlignmentBytes = 64;
  tc.layout.requireContiguousMinorDim = true;
  tc.effects = EffectMask::Read | EffectMask::Write;
  tc.numerical.requireInputSubnormalFlush = true;
  tc.numerical.requireOutputSubnormalFlush = true;
  ftzImpl.typed = tc;
  populateTypedContractSummaries(ftzImpl);
  target.implementations["exits/demo::brgemm_bf16_ftz"] = ftzImpl;

  setDenormalMode(fn, llvm::DenormalMode::getPreserveSign());

  {
    auto err =
        target.checkImplementationForOp("exits/demo::brgemm_bf16_ftz", copyOp);
    assert(bool(err) && "missing accumulator_type must be rejected");
    llvm::consumeError(std::move(err));
  }
  copyOp->setAttr("accumulator_type", TypeAttr::get(Float32Type::get(&ctx)));
  {
    auto err =
        target.checkImplementationForOp("exits/demo::brgemm_bf16_ftz", copyOp);
    assert(bool(err) && "missing alignment attribute must be rejected");
    llvm::consumeError(std::move(err));
  }
  copyOp->setAttr("alignment",
                  IntegerAttr::get(IntegerType::get(&ctx, 64), 64));
  for (unsigned i = 0; i != 2; ++i) {
    auto err = target.checkImplementationForOp("exits/demo::brgemm_bf16_ftz", copyOp);
    assert(bool(err) && "a consumer hint cannot prove either operand aligned");
    llvm::consumeError(std::move(err));
    fn.setArgAttr(i, "llvm.align", IntegerAttr::get(IntegerType::get(&ctx, 64), 64));
  }
  llvm::cantFail(target.checkImplementationForOp("exits/demo::brgemm_bf16_ftz", copyOp));

  target.numerical.defaultFastMath = arith::FastMathFlags::fast;
  setFastMath(copyOp, arith::FastMathFlags::none);
  assert(!hasFastMath(copyOp, arith::FastMathFlags::reassoc, target.numerical));

  target.numerical.defaultDenormal = llvm::DenormalMode::getPreserveSign();
  setDenormalMode(fn, llvm::DenormalMode::getIEEE());
  assert(!allowsSubnormalFlush(copyOp, target.numerical));
}

void testNumericalOptionsParsing() {
  assert(spelling(ParityStatus::Implemented) == "implemented");
  assert(spelling(ParityStatus::Unsupported) == "unsupported");
  assert(spelling(ParityStatus::Todo) == "todo");

  auto parsed = llvm::cantFail(NumericalOptions::parse(llvm::json::Object{
      {"fastmath", "reassoc,contract"},
      {"denormal_mode", "preserve-sign"},
  }));
  assert(arith::bitEnumContainsAll(parsed.defaultFastMath,
                                   arith::FastMathFlags::reassoc |
                                       arith::FastMathFlags::contract));
  assert(parsed.defaultDenormal == llvm::DenormalMode::getPreserveSign());
}
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  testTypedContractsAndNumericalFlags(ctx);
  testNumericalOptionsParsing();
  return 0;
}
