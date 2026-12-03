/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LLVM.h"

#include <cstddef>

namespace mlir::pbc {

/// The counts of one `reduceLayers` call.
///
/// These are the statistics of `pbc-reduce-layers` for one function. Pass
/// statistics sum over all functions and count only in builds with
/// `LLVM_ENABLE_STATS`, so tests and tools read the counts here.
struct LayerReductionCounts {
  /// The number of rotations in the input.
  size_t numRotationsBefore = 0;
  /// The number of rotations in the output.
  size_t numRotationsAfter = 0;
  /// The number of fixed-point layers of the input.
  size_t numLayersBefore = 0;
  /// The number of fixed-point layers of the output.
  size_t numLayersAfter = 0;
  /// The number of merged groups of rotations with equal axes.
  size_t numMerges = 0;
  /// The number of groups in the output that the pass did not merge, because
  /// the Clifford rotation of their sum cannot be absorbed.
  size_t numSkippedMerges = 0;
};

/// Reduces the layers of @p func, as `pbc-reduce-layers` does.
///
/// The description of `pbc-reduce-layers` in `Transforms/Passes.td` defines
/// the transformation, its input, and its failures. A function without
/// rotations and layers does not change.
///
/// \returns The counts, or failure with a diagnostic and without a change.
[[nodiscard]] FailureOr<LayerReductionCounts> reduceLayers(func::FuncOp func);

} // namespace mlir::pbc
