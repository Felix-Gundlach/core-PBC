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

LogicalResult
mlir::pbc::beginLayerOptimization(func::FuncOp func, RewriterBase& rewriter,
                                  LayerOptimizationCounts& counts) {
  assert(!func.isDeclaration() && "the function has a body");
  auto grouped = ensureLayeredNormalForm(func, rewriter);
  if (failed(grouped)) {
    return failure();
  }
  counts.numRegroups = *grouped ? 1 : 0;
  auto before = computeRotationLayering(func);
  if (failed(before)) {
    return failure();
  }
  counts.numRotationsBefore = before->rotations.size();
  counts.numLayersBefore = before->layers.size();
  return success();
}

LogicalResult mlir::pbc::endLayerOptimization(func::FuncOp func,
                                              LayerOptimizationCounts& counts) {
  auto after = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(after)) {
    return failure();
  }
  counts.numRotationsAfter = after->rotations.size();
  counts.numLayersAfter = after->layers.size();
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
