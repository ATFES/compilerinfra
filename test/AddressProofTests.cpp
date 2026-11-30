#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

class DemoAddressDialect : public Dialect {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemoAddressDialect)
  explicit DemoAddressDialect(MLIRContext *context)
      : Dialect(getDialectNamespace(), context,
                TypeID::get<DemoAddressDialect>()) {
    initialize();
  }
  static StringRef getDialectNamespace() { return "demo"; }
  void initialize();
};

class DemoAddressOp
    : public Op<DemoAddressOp, OpTrait::ZeroRegions, OpTrait::OneResult> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemoAddressOp)
  using Op::Op;
  static StringRef getOperationName() { return "demo.address"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }
};

struct DemoLinearAddress
    : public AddressOpInterface::ExternalModel<DemoLinearAddress,
                                               DemoAddressOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &desc) const {
    if (op->getNumOperands() != 3)
      return failure();
    desc.baseContainer = op->getOperand(0);
    desc.coordinates.push_back(op->getOperand(1));
    desc.dynamicStrides.push_back(op->getOperand(2));
    desc.constantOffset = 0;
    return success();
  }
};

void DemoAddressDialect::initialize() {
  addOperations<DemoAddressOp>();
  DemoAddressOp::attachInterface<DemoLinearAddress>(*getContext());
}

void testNarrowAddressProof(MLIRContext &ctx) {
  auto mod = parseIR(ctx, R"mlir(
    module {
      func.func @safe_kernel(%buf: memref<4096xf32>) {
        %c0 = arith.constant 0 : index
        %c64 = arith.constant 64 : index
        %c1 = arith.constant 1 : index
        %c16 = arith.constant 16 : index
        scf.for %iv = %c0 to %c64 step %c1 {
          %idx = arith.muli %iv, %c16 : index
          %v = memref.load %buf[%idx] : memref<4096xf32>
          memref.store %v, %buf[%idx] : memref<4096xf32>
        }
        return
      }
      func.func @overflow_second_region(%buf: memref<?xf32>) {
        %big = arith.constant 5000000000 : i64
        %narrow = arith.trunci %big : i64 to i32
        %idx = arith.index_cast %narrow : i32 to index
        %v = memref.load %buf[%idx] : memref<?xf32>
        return
      }
      func.func @empty_no_mem(%x: f32) -> f32 {
        %y = arith.addf %x, %x : f32
        return %y : f32
      }
      func.func @vec_and_shr(%buf: memref<4096xf32>) -> vector<4xi64> {
        %v_bad = arith.constant dense<[0, 1, 2, 5000000000]> : vector<4xi64>
        %v_ok  = arith.constant dense<[0, 1, 2, 3]> : vector<4xi64>
        %c100 = arith.constant 100 : i64
        %c32 = arith.constant 32 : i64
        %c4 = arith.constant 4 : i64
        %shr_bad = arith.shrsi %c100, %c32 : i64
        %shr_ok  = arith.shrsi %c100, %c4 : i64
        %sum_vec = arith.addi %v_bad, %v_ok : vector<4xi64>
        %idx_bad = arith.index_cast %shr_bad : i64 to index
        %idx_ok  = arith.index_cast %shr_ok : i64 to index
        %ld0 = memref.load %buf[%idx_bad] : memref<4096xf32>
        %ld1 = memref.load %buf[%idx_ok] : memref<4096xf32>
        return %sum_vec : vector<4xi64>
      }
    }
  )mlir");

  auto funcs = llvm::to_vector(mod->getOps<func::FuncOp>());
  assert(funcs.size() == 4);

  AddressProofOptions opts;
  opts.targetBitwidth = 32;
  opts.isSigned = true;
  opts.requireNonNegative = true;
  opts.elementByteScale = 4;

  auto safeProof = proveNarrowAddress(funcs[0], {}, opts);
  assert(safeProof.proven && safeProof.chosenBitwidth == 32);

  auto modProof = proveNarrowAddress(mod->getOperation(), {}, opts);
  assert(!modProof.proven && modProof.chosenBitwidth == 64);

  auto emptyProof = proveNarrowAddress(funcs[2], {}, opts);
  assert(!emptyProof.proven && emptyProof.chosenBitwidth == 64);

  Value vBad, vOk, idxBad, idxOk;
  funcs[3].walk([&](arith::ConstantOp cst) {
    if (auto d = llvm::dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
      if (llvm::any_of(d.getValues<APInt>(),
                       [](const APInt &x) { return x.sgt(100); }))
        vBad = cst.getResult();
      else
        vOk = cst.getResult();
    }
  });
  SmallVector<arith::IndexCastOp, 2> casts;
  funcs[3].walk([&](arith::IndexCastOp ic) { casts.push_back(ic); });
  assert(vBad && vOk && casts.size() == 2);
  idxBad = casts[0].getResult();
  idxOk = casts[1].getResult();

  assert(!proveNarrowAddress(funcs[3], {vBad}, opts).proven &&
         "vector<4xi64> exceeding i32 must not be skipped");
  auto vecOkProof = proveNarrowAddress(funcs[3], {vOk}, opts);
  assert(vecOkProof.proven && vecOkProof.chosenBitwidth == 32);

  assert(!proveNarrowAddress(funcs[3], {idxBad}, opts).proven &&
         "right shift by >= targetBitwidth must be rejected");
  auto shrOkProof = proveNarrowAddress(funcs[3], {idxOk}, opts);
  assert(shrOkProof.proven && shrOkProof.chosenBitwidth == 32);

  auto remuiMod = parseIR(ctx, R"mlir(
    module {
      func.func @remui_and_whitelist(%buf: memref<16xf32>) {
        %neg1 = arith.constant -1 : i64
        %pos100 = arith.constant 100 : i64
        %c7 = arith.constant 7 : i64
        %rem_bad = arith.remui %neg1, %c7 : i64
        %rem_ok  = arith.remui %pos100, %c7 : i64
        %idx_bad = arith.index_cast %rem_bad : i64 to index
        %idx_ok  = arith.index_cast %rem_ok : i64 to index
        %unk     = "custom.unmodeled_index"(%idx_ok) : (index) -> index
        %v0 = memref.load %buf[%idx_bad] : memref<16xf32>
        %v1 = memref.load %buf[%idx_ok] : memref<16xf32>
        return
      }
    }
  )mlir");
  auto remFn = *remuiMod->getOps<func::FuncOp>().begin();
  SmallVector<arith::IndexCastOp, 2> remCasts;
  Value unkVal;
  remFn.walk([&](Operation *op) {
    if (auto ic = llvm::dyn_cast<arith::IndexCastOp>(op))
      remCasts.push_back(ic);
    if (op->getName().getStringRef() == "custom.unmodeled_index")
      unkVal = op->getResult(0);
  });
  assert(remCasts.size() == 2 && unkVal);
  assert(!proveNarrowAddress(remFn, {remCasts[0].getResult()}, opts).proven &&
         "remui(-1, 7) must be rejected when narrowing i64 -> i32");
  assert(proveNarrowAddress(remFn, {remCasts[1].getResult()}, opts).proven &&
         "remui(100, 7) fits non-negative i32");
  assert(!proveNarrowAddress(remFn, {unkVal}, opts).proven &&
         "unwhitelisted operation must be rejected");
}

void testAddressInterfaceProof(MLIRContext &ctx) {
  ctx.getOrLoadDialect<DemoAddressDialect>();
  auto addrMod = parseIR(ctx, R"mlir(
    module {
      func.func @addr_test(%base: memref<?xf32>) {
        %c0 = arith.constant 0 : i64
        %c1 = arith.constant 1 : i64
        %c65537 = arith.constant 65537 : i64
        %s65536 = arith.constant 65536 : i64
        %c1024 = arith.constant 1024 : i64
        scf.for %i = %c0 to %c65537 step %c1 : i64 {
          %bad_ptr = "demo.address"(%base, %i, %s65536)
              : (memref<?xf32>, i64, i64) -> memref<?xf32>
        }
        scf.for %j = %c0 to %c1024 step %c1 : i64 {
          %ok_ptr = "demo.address"(%base, %j, %c1024)
              : (memref<?xf32>, i64, i64) -> memref<?xf32>
        }
        return
      }
    }
  )mlir");
  AddressProofOptions addrOpts;
  addrOpts.targetBitwidth = 32;
  addrOpts.isSigned = true;
  addrOpts.requireNonNegative = true;
  addrOpts.elementByteScale = 4;
  SmallVector<DemoAddressOp, 2> demoAddrs;
  addrMod->walk([&](DemoAddressOp a) { demoAddrs.push_back(a); });
  assert(demoAddrs.size() == 2);
  assert(!proveNarrowAddress(demoAddrs[0].getOperation(), addrOpts).proven &&
         "65536 * 65536 overflows i32 and must be rejected");
  assert(!proveNarrowAddress(demoAddrs[0]->getResult(0), addrOpts).proven);
  auto addrOk = proveNarrowAddress(demoAddrs[1].getOperation(), addrOpts);
  assert(addrOk.proven && addrOk.chosenBitwidth == 32);
  assert(proveNarrowAddress(demoAddrs[1]->getResult(0), addrOpts).proven);
}
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  ctx.allowUnregisteredDialects();
  testNarrowAddressProof(ctx);
  testAddressInterfaceProof(ctx);
  return 0;
}
