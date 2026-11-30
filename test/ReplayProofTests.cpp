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

void testValueReplayProof(MLIRContext &ctx) {
  auto cleanMod = parseIR(ctx, R"mlir(
    module {
      func.func @clean(%src: memref<64xf32>) -> f32 {
        %c0 = arith.constant 0 : index
        %tmp = memref.alloc() : memref<64xf32>
        %v1 = memref.load %src[%c0] : memref<64xf32>
        memref.store %v1, %tmp[%c0] : memref<64xf32>
        %v2 = memref.load %src[%c0] : memref<64xf32>
        %sum = arith.addf %v1, %v2 : f32
        return %sum : f32
      }
    }
  )mlir");
  SmallVector<memref::LoadOp, 2> loads;
  cleanMod->walk([&](memref::LoadOp l) { loads.push_back(l); });
  assert(loads.size() == 2);
  assert(proveValueReplay(loads[0], loads[1]).proven);

  auto arithFromLoadMod = parseIR(ctx, R"mlir(
    module {
      func.func @arith_from_load(%src: memref<64xf32>, %cst: f32) -> f32 {
        %c0 = arith.constant 0 : index
        %ld = memref.load %src[%c0] : memref<64xf32>
        %mul1 = arith.mulf %ld, %cst : f32
        memref.store %cst, %src[%c0] : memref<64xf32>
        %ld2 = memref.load %src[%c0] : memref<64xf32>
        %mul2 = arith.mulf %ld2, %cst : f32
        %res = arith.addf %mul1, %mul2 : f32
        return %res : f32
      }
    }
  )mlir");
  SmallVector<arith::MulFOp, 2> muls;
  arithFromLoadMod->walk([&](arith::MulFOp m) { muls.push_back(m); });
  assert(muls.size() == 2);
  assert(!proveValueReplay(muls[0], muls[1]).proven &&
         "arithmetic op fed by load must include transitive read locations");

  auto nestedElseClobberMod = parseIR(ctx, R"mlir(
    module {
      func.func @nested_else_clobber(%src: memref<64xf32>, %cst: f32) {
        %c0 = arith.constant 0 : index
        %c4 = arith.constant 4 : index
        %c1 = arith.constant 1 : index
        %v1 = memref.load %src[%c0] : memref<64xf32>
        scf.for %i = %c0 to %c4 step %c1 {
          %gt = arith.cmpi sgt, %i, %c0 : index
          scf.if %gt {
            %v2 = memref.load %src[%c0] : memref<64xf32>
          } else {
            memref.store %cst, %src[%i] : memref<64xf32>
          }
        }
        return
      }
    }
  )mlir");
  loads.clear();
  nestedElseClobberMod->walk([&](memref::LoadOp l) { loads.push_back(l); });
  assert(loads.size() == 2);
  assert(!proveValueReplay(loads[0], loads[1]).proven &&
         "sibling else-branch store in enclosing loop must invalidate replay");

  auto nonEntryCfgMod = parseIR(ctx, R"mlir(
    module {
      func.func @non_entry_cfg(%src: memref<64xf32>, %cst: f32) -> f32 {
        %c0 = arith.constant 0 : index
        %ld = memref.load %src[%c0] : memref<64xf32>
        "custom.br"(%ld)[^bb1] : (f32) -> ()
      ^bb1(%arg: f32):
        %mul1 = arith.mulf %arg, %cst : f32
        memref.store %cst, %src[%c0] : memref<64xf32>
        %ld2 = memref.load %src[%c0] : memref<64xf32>
        %mul2 = arith.mulf %ld2, %cst : f32
        %sum = arith.addf %mul1, %mul2 : f32
        return %sum : f32
      }
    }
  )mlir");
  SmallVector<arith::MulFOp, 2> cfgMuls;
  nonEntryCfgMod->walk([&](arith::MulFOp m) { cfgMuls.push_back(m); });
  assert(cfgMuls.size() == 2);
  assert(!proveValueReplay(cfgMuls[0], cfgMuls[1]).proven &&
         "non-entry CFG block argument must not pass as read-free");
}
} // namespace

int main() {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
                  scf::SCFDialect>();
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  ctx.allowUnregisteredDialects();
  testValueReplayProof(ctx);
  return 0;
}
