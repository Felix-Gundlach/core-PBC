/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/LayerOptimization.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <cassert>
#include <cstddef>

namespace mlir::pbc {
#define GEN_PASS_DEF_GROUPLAYERS
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

namespace {

/// The layer counts of one function.
struct LayerCounts {
  size_t numNaiveLayers = 0;
  size_t numLayers = 0;
};

} // namespace

/// Runs the steps of `pbc-group-layers` on @p func.
static LogicalResult group(func::FuncOp func, LayerCounts& counts) {
  if (failed(verifyNormalForm(func))) {
    return failure();
  }
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  counts.numNaiveLayers = layering->numNaiveLayers;
  counts.numLayers = layering->layers.size();
  IRRewriter rewriter(func.getContext());
  if (failed(regroupLayers(func, rewriter))) {
    return failure();
  }
  assert(succeeded(verifyLayeredNormalForm(func)) &&
         "the result is in layered normal form");
  return success();
}

namespace {

struct GroupLayers final : pbc::impl::GroupLayersBase<GroupLayers> {
  using GroupLayersBase::GroupLayersBase;

protected:
  void runOnOperation() override {
    auto groupFunction = [&](func::FuncOp func) -> LogicalResult {
      LayerCounts counts;
      if (failed(transformRotationsOnCopy(
              func, [&](func::FuncOp copy) -> FailureOr<bool> {
                if (failed(group(copy, counts))) {
                  return failure();
                }
                return true;
              }))) {
        return failure();
      }
      numNaiveLayers += counts.numNaiveLayers;
      numLayers += counts.numLayers;
      return success();
    };
    if (failed(transformEachFunction(getOperation(), groupFunction))) {
      signalPassFailure();
    }
  }
};

} // namespace
