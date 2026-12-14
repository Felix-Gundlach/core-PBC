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

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::pbc {

/// The sign and angle exponent of a rotation `P_{±π/2^k}`.
struct Angle {
  Sign sign;
  uint64_t exponent;
};

/// The sum of the angles of a group of rotations with one axis, written with
/// the fewest non-Clifford rotations.
struct AngleSum {
  /// The non-Clifford rotations (`k ≥ 3`), with decreasing exponents.
  SmallVector<Angle> nonClifford;
  /// The π/4 or π/2 rotation, if any.
  std::optional<Angle> clifford;
  /// True if the sum has the factor `P_π = −I`.
  bool negates = false;
};

/// Returns the sum of the angles of @p members, as `pbc-reduce-layers`
/// computes it.
///
/// The description of `pbc-reduce-layers` in `Transforms/Passes.td` defines
/// the sum. For example, two π/8 rotations with the same sign give a π/4
/// rotation, and two with opposite signs give nothing.
///
/// \param members Rotations with one axis. Only their signs and angle
///                exponents count.
[[nodiscard]] AngleSum sumAngles(ArrayRef<PPROp> members);

/// Replaces the rotations @p members with the rotations of @p sum.
///
/// The rotations of the sum act on the qubits and letters of the first
/// member, at its position: the non-Clifford rotations first, then the
/// Clifford rotation. The function removes the other members. The result
/// applies the same unitary, including global phase, if `sum.negates` is
/// false, and if every rotation between two members commutes with their axis,
/// which is the condition of `pbc::findMergeGroups`. The caller must absorb
/// the Clifford rotation.
///
/// \param members At least two rotations with one axis, directly in one block.
///                Usually they are in program order.
/// \param sum The value of `sumAngles(members)`.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The Clifford rotation of the sum, or null if there is none.
PPROp mergeRotationGroup(ArrayRef<PPROp> members, const AngleSum& sum,
                         RewriterBase& rewriter);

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

/// Merges the rotations of @p func in place until no merge applies, as
/// `pbc-reduce-layers` does after its input checks.
///
/// Each round computes the layering, merges each group of rotations with
/// equal axes in one layer whose sum has fewer non-Clifford rotations, and
/// absorbs the Clifford rotations of the sums. A group whose Clifford rotation
/// cannot reach the end of its qubits stays and counts as skipped.
///
/// Unlike `reduceLayers`, the function works without a copy and does not
/// check its input. A caller that changes @p func in other ways can use it
/// between its own steps.
///
/// \param func A function with one block, in PBC normal form
///             (`pbc::verifyNormalForm`), and without `pbc.layer`.
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Set to the counts of this call.
/// \returns Failure, after a partial rewrite, with a diagnostic if
///          `computeRotationLayering` fails or if the absorption of a merge
///          is blocked.
[[nodiscard]] LogicalResult reduceLayersInPlace(func::FuncOp func,
                                                RewriterBase& rewriter,
                                                LayerReductionCounts& counts);

} // namespace mlir::pbc
