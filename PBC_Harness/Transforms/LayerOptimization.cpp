/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/LayerOptimization.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>

using namespace mlir;
using namespace mlir::pbc;

FailureOr<RotationLayering>
mlir::pbc::beginLayerOptimization(func::FuncOp func, RewriterBase& rewriter,
                                  LayerOptimizationCounts& counts) {
  assert(!func.isDeclaration() && "the function has a body");
  if (func.getBody().front().getOps<LayerOp>().empty()) {
    auto layering = reorderIntoFixedPointLayers(func, rewriter);
    if (failed(layering)) {
      return failure();
    }
    counts.numRegroups = layering->rotations.empty() ? 0 : 1;
    counts.numRotationsBefore = layering->rotations.size();
    counts.numLayersBefore = layering->layers.size();
    return layering;
  }

  if (failed(verifyLayeredNormalForm(func))) {
    return failure();
  }
  auto layering = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(layering)) {
    return failure();
  }
  RotationLayering fixedPoint = *layering;
  computeFixedPointLayers(fixedPoint);
  counts.numRegroups = 0;
  counts.numRotationsBefore = fixedPoint.rotations.size();
  counts.numLayersBefore = fixedPoint.layers.size();
  return layering;
}

LogicalResult mlir::pbc::endLayerOptimization(func::FuncOp func,
                                              RotationLayering& layering,
                                              RewriterBase& rewriter,
                                              LayerOptimizationCounts& counts) {
  counts.numRotationsAfter = layering.rotations.size();
  counts.numLayersAfter = layering.layers.size();
  if (failed(writeLayers(layering, rewriter))) {
    return failure();
  }
  assert(succeeded(verifyLayeredNormalForm(func)) &&
         "the result is in layered normal form");
  return success();
}

LogicalResult mlir::pbc::transformEachFunction(
    Operation* root, function_ref<LogicalResult(func::FuncOp)> transform) {
  SmallVector<func::FuncOp> functions;
  root->walk([&](func::FuncOp func) { functions.push_back(func); });
  bool succeededAll = true;
  for (func::FuncOp func : functions) {
    if (failed(transform(func))) {
      succeededAll = false;
    }
  }
  return success(succeededAll);
}
