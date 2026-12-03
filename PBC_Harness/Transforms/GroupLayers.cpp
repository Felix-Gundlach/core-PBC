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
#include "Transforms/Passes.h"
#include "Transforms/RotationMotion.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <cassert>
#include <cstddef>

namespace mlir::pbc {

#define GEN_PASS_DEF_GROUPLAYERS
#include "Transforms/Passes.h.inc"

namespace {

/// The layer counts of one function.
struct LayerCounts {
  size_t numNaiveLayers = 0;
  size_t numLayers = 0;
};

} // namespace

/// Runs the steps of `pbc-group-layers` on @p func, which may change even if
/// a step fails.
static LogicalResult group(func::FuncOp func, LayerCounts& counts) {
  IRRewriter rewriter(func.getContext());
  inlineLayers(func, rewriter);
  if (failed(verifyNormalForm(func))) {
    return failure();
  }
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  counts.numNaiveLayers = layering->numNaiveLayers;
  counts.numLayers = layering->layers.size();

  SmallVector<SmallVector<PPROp>> layers;
  SmallVector<PPROp> order;
  for (const auto& layer : layering->layers) {
    layers.push_back(llvm::map_to_vector(
        layer, [&](unsigned i) { return layering->rotations[i]; }));
    llvm::append_range(order, layers.back());
  }
  // The reordering checks the dependence condition before any change.
  if (failed(reorderRotations(func, order, rewriter))) {
    return failure();
  }
  // Each layer is now contiguous, and normal form allows only non-Clifford
  // rotations.
  for (const auto& members : layers) {
    if (failed(groupLayer(members, rewriter))) {
      return failure();
    }
  }
  assert(succeeded(verifyNormalForm(func)) && "the result is in normal form");
  assert(succeeded(verifyLayers(func)) && "the layers commute");
  return success();
}

namespace {

struct GroupLayers final : impl::GroupLayersBase<GroupLayers> {
  using GroupLayersBase::GroupLayersBase;

protected:
  void runOnOperation() override {
    SmallVector<func::FuncOp> functions;
    getOperation().walk([&](func::FuncOp func) { functions.push_back(func); });
    bool succeededAll = true;
    for (func::FuncOp func : functions) {
      LayerCounts counts;
      if (failed(transformRotationsOnCopy(
              func, [&](func::FuncOp copy) { return group(copy, counts); }))) {
        succeededAll = false;
        continue;
      }
      numNaiveLayers += counts.numNaiveLayers;
      numLayers += counts.numLayers;
    }
    if (!succeededAll) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
