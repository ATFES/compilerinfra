#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Parser/Parser.h"
#include <cassert>

using namespace compilerinfra;
using namespace mlir;

namespace {
OwningOpRef<ModuleOp> parseIR(MLIRContext &ctx, llvm::StringRef ir) {
  auto mod = parseSourceString<ModuleOp>(ir, &ctx);
  assert(mod && "failed to parse test IR");
  return mod;
}

class DemoTailDialect : public Dialect {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemoTailDialect)
  explicit DemoTailDialect(MLIRContext *context)
      : Dialect(getDialectNamespace(), context, TypeID::get<DemoTailDialect>()) {
    initialize();
  }
  static StringRef getDialectNamespace() { return "demo"; }
  void initialize();
};

class DemoOwnerSpaceOp
    : public Op<DemoOwnerSpaceOp, OpTrait::SingleBlock, OpTrait::NoTerminator> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemoOwnerSpaceOp)
  using Op::Op;
  static StringRef getOperationName() { return "demo.owner_space"; }
  static ArrayRef<StringRef> getAttributeNames() {
    static StringRef names[] = {"extent", "owner_tile"};
    return names;
  }
};

class DemoSliceReadOp
    : public Op<DemoSliceReadOp, OpTrait::ZeroRegions, OpTrait::OneResult> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemoSliceReadOp)
  using Op::Op;
  static StringRef getOperationName() { return "demo.slice_read"; }
  static ArrayRef<StringRef> getAttributeNames() {
    static StringRef names[] = {"owner_tile"};
    return names;
  }
};

struct DemoOwnerSpaceBounds
    : public IndexedRegionOpInterface::ExternalModel<DemoOwnerSpaceBounds,
                                                     DemoOwnerSpaceOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    if (arg.getArgNumber() != 0)
      return failure();
    auto ext = op->getAttrOfType<IntegerAttr>("extent");
    auto tile = op->getAttrOfType<IntegerAttr>("owner_tile");
    if (!ext || !tile || ext.getInt() <= 0 || tile.getInt() <= 0)
      return failure();
    int64_t t = tile.getInt();
    int64_t groups = (ext.getInt() + t - 1) / t;
    out.staticLower = 0;
    out.staticUpperExclusive = groups * t;
    out.staticStep = t;
    return success();
  }
};

struct DemoSliceReadAccess
    : public TiledAccessOpInterface::ExternalModel<DemoSliceReadAccess,
                                                   DemoSliceReadOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &axes) const {
    if (op->getNumOperands() != 2)
      return failure();
    auto tile = op->getAttrOfType<IntegerAttr>("owner_tile");
    if (!tile)
      return failure();
    AccessAxis ownerAx;
    ownerAx.container = op->getOperand(0);
    ownerAx.containerDim = 0;
    ownerAx.coord = op->getOperand(1);
    ownerAx.tileSize = tile.getInt();
    ownerAx.step = 1;
    axes.push_back(ownerAx);

    AccessAxis laneAx;
    laneAx.container = op->getOperand(0);
    laneAx.containerDim = 1;
    laneAx.entireAxisFromZero = true;
    laneAx.tileSize = 0;
    laneAx.step = 1;
    axes.push_back(laneAx);
    return success();
  }
};

void DemoTailDialect::initialize() {
  addOperations<DemoOwnerSpaceOp, DemoSliceReadOp>();
  auto *ctx = getContext();
  DemoOwnerSpaceOp::attachInterface<DemoOwnerSpaceBounds>(*ctx);
  DemoSliceReadOp::attachInterface<DemoSliceReadAccess>(*ctx);
}

void testTailDimensionProofs(MLIRContext &ctx) {
  auto mod = parseIR(ctx, R"mlir(
    module {
      func.func @tail(%unknown_off: index) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c8 = arith.constant 8 : index
        %c16 = arith.constant 16 : index
        %c120 = arith.constant 120 : index
        %ramp = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xindex>
        %lim120 = arith.constant dense<120> : vector<16xindex>
        %lim128 = arith.constant dense<128> : vector<16xindex>
        scf.for %blk = %c0 to %c8 step %c1 {
          %off_aligned = arith.muli %blk, %c16 : index
          %splat = "vector.broadcast"(%off_aligned) : (index) -> vector<16xindex>
          %coords = arith.addi %splat, %ramp : vector<16xindex>
          %good_mask = arith.cmpi slt, %coords, %lim120 : vector<16xindex>
          %bad_mask  = arith.cmpi slt, %coords, %lim128 : vector<16xindex>
        }
        scf.for %unaligned_iv = %c0 to %c120 step %c1 {
          "arith.addi"(%unaligned_iv, %c0) : (index, index) -> index
        }
        return
      }
    }
  )mlir");
  IntegerRangeContext ranges(mod->getOperation());
  auto fn = *mod->getOps<func::FuncOp>().begin();
  Value unknownOff = fn.getArgument(0);
  Value alignedOff, unalignedIv, goodMask, badMask;
  SmallVector<scf::ForOp, 2> loops;
  fn.walk([&](scf::ForOp l) { loops.push_back(l); });
  assert(loops.size() == 2);
  unalignedIv = loops[1].getInductionVar();
  loops[0].walk([&](arith::MulIOp mul) { alignedOff = mul.getResult(); });
  SmallVector<arith::CmpIOp, 2> cmps;
  loops[0].walk([&](arith::CmpIOp c) { cmps.push_back(c); });
  assert(alignedOff && cmps.size() == 2);
  goodMask = cmps[0].getResult();
  badMask = cmps[1].getResult();

  TailDimension exact;
  exact.staticExtent = 128;
  exact.dynamicOffset = alignedOff;
  exact.tileSize = 16;
  exact.step = 1;
  auto pExact = proveTailAccess({exact}, &ranges);
  assert(pExact.proven && pExact.kind == TailKind::ExactInBounds);

  TailDimension bogusAlign;
  bogusAlign.staticExtent = 128;
  bogusAlign.dynamicOffset = unalignedIv;
  bogusAlign.tileSize = 16;
  bogusAlign.step = 1;
  bogusAlign.tileAlignment = 16;
  assert(!proveTailAccess({bogusAlign}, &ranges).proven &&
         "unverified tileAlignment claim must be rejected");

  TailDimension unknownMasked;
  unknownMasked.staticExtent = 120;
  unknownMasked.dynamicOffset = unknownOff;
  unknownMasked.tileSize = 16;
  unknownMasked.hasExplicitMask = true;
  unknownMasked.maskPredicate = goodMask;
  assert(!proveTailAccess({unknownMasked}, &ranges).proven &&
         "unknown offset must not pass MaskedSafe");

  TailDimension unverifiedMask = exact;
  unverifiedMask.staticExtent = 120;
  unverifiedMask.hasExplicitMask = true;
  assert(!proveTailAccess({unverifiedMask}, &ranges).proven &&
         "hasExplicitMask=true without maskPredicate must be rejected");

  unverifiedMask.maskPredicate = badMask;
  assert(!proveTailAccess({unverifiedMask}, &ranges).proven &&
         "maskPredicate exceeding logical extent 120 must be rejected");

  unverifiedMask.maskPredicate = goodMask;
  auto pMasked = proveTailAccess({unverifiedMask}, &ranges);
  assert(pMasked.proven && pMasked.kind == TailKind::MaskedSafe);

  auto wrapMod = parseIR(ctx, R"mlir(
    module {
      func.func @narrow_wrap_tail() {
        %neg1_i8 = arith.constant -1 : i8
        %pos2_i8 = arith.constant 2 : i8
        %c3_i8 = arith.constant 3 : i8
        %neg3_i8 = arith.muli %neg1_i8, %c3_i8 : i8
        %pos6_i8 = arith.muli %pos2_i8, %c3_i8 : i8
        %zext_bad = arith.extui %neg3_i8 : i8 to i32
        %zext_ok  = arith.extui %pos6_i8 : i8 to i32
        %off_bad  = arith.index_cast %zext_bad : i32 to index
        %off_ok   = arith.index_cast %zext_ok  : i32 to index

        %off120_i8 = arith.constant 120 : i8
        %splat120 = "vector.broadcast"(%off120_i8) : (i8) -> vector<16xi8>
        %ramp_i8 = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xi8>
        %lim120_i8 = arith.constant dense<120> : vector<16xi8>
        %wrap_coords = arith.addi %splat120, %ramp_i8 : vector<16xi8>
        %wrap_mask = arith.cmpi slt, %wrap_coords, %lim120_i8 : vector<16xi8>
        return
      }
    }
  )mlir");
  IntegerRangeContext r2(wrapMod->getOperation());
  SmallVector<arith::IndexCastOp, 2> tailCasts;
  Value off120I8, wrapMask;
  wrapMod->walk([&](Operation *op) {
    if (auto ic = llvm::dyn_cast<arith::IndexCastOp>(op))
      tailCasts.push_back(ic);
    if (auto cst = llvm::dyn_cast<arith::ConstantOp>(op))
      if (auto ia = llvm::dyn_cast<IntegerAttr>(cst.getValue()))
        if (ia.getType().isInteger(8) && ia.getInt() == 120)
          off120I8 = cst.getResult();
    if (auto cmp = llvm::dyn_cast<arith::CmpIOp>(op))
      wrapMask = cmp.getResult();
  });
  assert(tailCasts.size() == 2 && off120I8 && wrapMask);

  TailDimension zextBadDim;
  zextBadDim.staticExtent = 255;
  zextBadDim.dynamicOffset = tailCasts[0].getResult();
  zextBadDim.tileSize = 3;
  zextBadDim.step = 1;
  zextBadDim.tileAlignment = 3;
  assert(!proveTailAccess({zextBadDim}, &r2).proven &&
         "extui of negative i8(-3) -> 253 must not be treated as multiple of 3");

  TailDimension zextOkDim = zextBadDim;
  zextOkDim.staticExtent = 9;
  zextOkDim.dynamicOffset = tailCasts[1].getResult();
  assert(proveTailAccess({zextOkDim}, &r2).proven);

  TailDimension wrapMaskDim;
  wrapMaskDim.staticExtent = 120;
  wrapMaskDim.dynamicOffset = off120I8;
  wrapMaskDim.tileSize = 16;
  wrapMaskDim.step = 1;
  wrapMaskDim.hasExplicitMask = true;
  wrapMaskDim.maskPredicate = wrapMask;
  assert(!proveTailAccess({wrapMaskDim}, &r2).proven &&
         "i8 mask coordinates wrapping 128 -> -128 must be rejected");
}

void testOpAndValueDerivedTailProofs(MLIRContext &ctx) {
  ctx.getOrLoadDialect<DemoTailDialect>();

  auto subviewMod = parseIR(ctx, R"mlir(
    module {
      func.func @panel_tail_4097(%panel: memref<4097x64xf32>) {
        %c0 = arith.constant 0 : index
        %c64 = arith.constant 64 : index
        %c4097 = arith.constant 4097 : index
        scf.for %p = %c0 to %c4097 step %c64 {
          %sub = memref.subview %panel[%p, 0] [64, 64] [1, 1]
              : memref<4097x64xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
        }
        return
      }
      func.func @panel_tail_4096(%panel: memref<4096x64xf32>) {
        %c0 = arith.constant 0 : index
        %c64 = arith.constant 64 : index
        %c4096 = arith.constant 4096 : index
        scf.for %p = %c0 to %c4096 step %c64 {
          %sub = memref.subview %panel[%p, 0] [64, 64] [1, 1]
              : memref<4096x64xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
        }
        return
      }
    }
  )mlir");
  SmallVector<memref::SubViewOp, 2> subviews;
  subviewMod->walk([&](memref::SubViewOp sv) { subviews.push_back(sv); });
  assert(subviews.size() == 2);
  auto p4097Op = proveTailAccess(subviews[0].getOperation());
  auto p4097Val = proveTailAccess(subviews[0].getResult());
  assert(!p4097Op.proven && !p4097Val.proven);
  auto p4096Op = proveTailAccess(subviews[1].getOperation());
  auto p4096Val = proveTailAccess(subviews[1].getResult());
  assert(p4096Op.proven && p4096Op.kind == TailKind::ExactInBounds);
  assert(p4096Val.proven && p4096Val.kind == TailKind::ExactInBounds);

  auto ownerMod = parseIR(ctx, R"mlir(
    module {
      func.func @owner_100(%v100: memref<100x64xf16>) {
        "demo.owner_space"() ({
        ^bb0(%owner: index):
          %s = "demo.slice_read"(%v100, %owner) {owner_tile = 64 : i64}
              : (memref<100x64xf16>, index) -> tensor<64x64xf16>
        }) {extent = 100 : i64, owner_tile = 64 : i64} : () -> ()
        return
      }
      func.func @owner_128(%v128: memref<128x64xf16>) {
        "demo.owner_space"() ({
        ^bb0(%owner: index):
          %s = "demo.slice_read"(%v128, %owner) {owner_tile = 64 : i64}
              : (memref<128x64xf16>, index) -> tensor<64x64xf16>
        }) {extent = 128 : i64, owner_tile = 64 : i64} : () -> ()
        return
      }
    }
  )mlir");
  SmallVector<DemoSliceReadOp, 2> sliceReads;
  ownerMod->walk([&](DemoSliceReadOp sr) { sliceReads.push_back(sr); });
  assert(sliceReads.size() == 2);
  assert(!proveTailAccess(sliceReads[0].getOperation()).proven);
  auto p128 = proveTailAccess(sliceReads[1].getOperation());
  assert(p128.proven && p128.kind == TailKind::ExactInBounds);

  auto vecMod = parseIR(ctx, R"mlir(
    module {
      func.func @masked_vec(%buf: memref<120xf32>) {
        %c0 = arith.constant 0 : index
        %c16 = arith.constant 16 : index
        %c128 = arith.constant 128 : index
        %pass = arith.constant dense<0.0> : vector<16xf32>
        %lim120 = arith.constant dense<120> : vector<16xindex>
        %lim128 = arith.constant dense<128> : vector<16xindex>
        %ramp = vector.step : vector<16xindex>
        scf.for %off = %c0 to %c128 step %c16 {
          %splat = vector.broadcast %off : index to vector<16xindex>
          %coords = arith.addi %splat, %ramp : vector<16xindex>
          %good_mask = arith.cmpi slt, %coords, %lim120 : vector<16xindex>
          %bad_mask  = arith.cmpi slt, %coords, %lim128 : vector<16xindex>
          %v_ok  = vector.maskedload %buf[%off], %good_mask, %pass
              : memref<120xf32>, vector<16xi1>, vector<16xf32> into vector<16xf32>
          %v_bad = vector.maskedload %buf[%off], %bad_mask, %pass
              : memref<120xf32>, vector<16xi1>, vector<16xf32> into vector<16xf32>
        }
        return
      }
    }
  )mlir");
  SmallVector<vector::MaskedLoadOp, 2> mloads;
  Value vecCoords, goodMaskVal, bufArg;
  vecMod->walk([&](func::FuncOp f) { bufArg = f.getArgument(0); });
  vecMod->walk([&](arith::AddIOp a) { vecCoords = a.getResult(); });
  vecMod->walk([&](vector::MaskedLoadOp ml) { mloads.push_back(ml); });
  assert(mloads.size() == 2 && vecCoords && bufArg);
  goodMaskVal = mloads[0].getMask();
  auto mlOk = proveTailAccess(mloads[0].getOperation());
  assert(mlOk.proven && mlOk.kind == TailKind::MaskedSafe);
  assert(!proveTailAccess(mloads[1].getOperation()).proven);
  auto coordApiOk = proveTailAccess(bufArg, {vecCoords}, goodMaskVal);
  assert(coordApiOk.proven && coordApiOk.kind == TailKind::MaskedSafe);
  assert(!proveTailAccess(bufArg, {vecCoords}).proven);
}
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect, tensor::TensorDialect,
                  vector::VectorDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  ctx.allowUnregisteredDialects();
  testTailDimensionProofs(ctx);
  testOpAndValueDerivedTailProofs(ctx);
  return 0;
}
