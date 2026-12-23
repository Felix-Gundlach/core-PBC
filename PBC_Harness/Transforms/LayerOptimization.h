/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file LayerOptimization.h
/// Declares the steps that every layer optimization takes before and after
/// its own work, and the loop of the passes over the functions of a module.
///
/// The layer optimizations `pbc-reduce-layers`, `pbc-mcr-merge`, and
/// `pbc-mcr-sweep` accept the same input, a function in layered normal form or
/// a flat function in PBC normal form whose rotations can be reordered, and
/// report the same counts of their input and output. In between, a
/// `RotationLayering` holds the layers and the rotations lie directly in the
/// function body. `beginLayerOptimization` reads the layers of the input, and
/// `endLayerOptimization` writes the fixed-point layers as `pbc.layer`
/// operations.

#pragma once

#include "Analysis/Layering.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>

namespace mlir::pbc {

/// The counts that every layer optimization reports for one function.
///
/// These are statistics of the passes for one function. Pass statistics sum
/// over all functions and count only in builds with `LLVM_ENABLE_STATS`, so
/// tests and tools read the counts here.
struct LayerOptimizationCounts {
  /// The number of rotations in the input.
  size_t numRotationsBefore = 0;
  /// The number of rotations in the output.
  size_t numRotationsAfter = 0;
  /// The number of fixed-point layers of the input.
  size_t numLayersBefore = 0;
  /// The number of `pbc.layer` operations of the output, which equals the
  /// number of its fixed-point layers.
  size_t numLayersAfter = 0;
  /// The number of regroupings to the fixed-point layering that changed the
  /// IR, including the grouping of flat input.
  size_t numRegroups = 0;
};

/// Checks the input of a layer optimization, reads its layers, and records its
/// counts.
///
/// A function with a `pbc.layer` directly in its body must be in layered normal
/// form (`verifyLayeredNormalForm`). Its layers need not be the fixed point.
/// The function reads them and does not change the IR, so an optimization that
/// finds nothing keeps its input. A flat function must be in PBC normal form
/// and pass `checkReorderable`. Its rotations move into their fixed-point
/// layers, which only the layering holds (`reorderIntoFixedPointLayers`).
///
/// Sets `numRegroups` to 1 for flat input with rotations and to 0 otherwise,
/// and sets `numRotationsBefore` and `numLayersBefore`, the number of
/// fixed-point layers. The other counts do not change.
///
/// \param func A function with a body.
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Receives the counts of the input.
/// \returns The layering of @p func: the explicit layering of layered input, or
///          the inlined fixed point of flat input (see `RotationLayering`).
///          Failure, with a diagnostic and without a change, for other input,
///          for example for layers with an operation between them.
[[nodiscard]] FailureOr<RotationLayering>
beginLayerOptimization(func::FuncOp func, RewriterBase& rewriter,
                       LayerOptimizationCounts& counts);

/// Writes the layers at the end of a layer optimization and records the counts
/// of its output.
///
/// Sets `numRotationsAfter` and `numLayersAfter` from @p layering and wraps its
/// layers in `pbc.layer` operations if they are inlined (`writeLayers`). In
/// builds with assertions, checks that @p func is in layered normal form. This
/// check does not compute the layering again.
///
/// \param func The function after the optimization.
/// \param layering The layering of @p func, with its fixed-point layers.
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Receives the counts of the output.
/// \returns Failure, with a diagnostic, if `writeLayers` fails, which means
/// that
///          @p layering does not describe @p func.
[[nodiscard]] LogicalResult
endLayerOptimization(func::FuncOp func, RotationLayering& layering,
                     RewriterBase& rewriter, LayerOptimizationCounts& counts);

/// Calls @p transform for each `func.func` under @p root.
///
/// The function collects the functions before the first call, so
/// @p transform may change or replace the body of its function. After a
/// failure, it continues with the next function. This is the loop of the
/// passes that work on one function at a time, such as the layer
/// optimizations and `pbc-group-layers`.
///
/// \returns Failure if @p transform failed for a function. @p transform
///          reports its own diagnostics.
[[nodiscard]] LogicalResult
transformEachFunction(Operation* root,
                      function_ref<LogicalResult(func::FuncOp)> transform);

} // namespace mlir::pbc
