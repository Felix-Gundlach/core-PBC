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
/// false, and if every rotation between two members in program order commutes
/// with their axis, which is the condition of `pbc::findMergeGroups`. The
/// caller must absorb the Clifford rotation.
///
/// The members can be in different blocks: each is directly in the body of a
/// function or of a `pbc.layer` there. If the first member is in a layer, the
/// rotations of the sum stay in that layer. They have the axis of a member, so
/// they commute with the other members, as the absorption of a Clifford
/// rotation in a layer requires (`pbc::advanceCliffordRotation`).
///
/// \param members At least two rotations with one axis. Usually they are in
///                program order.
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
  /// The number of `pbc.layer` operations of the output, which equals the
  /// number of its fixed-point layers.
  size_t numLayersAfter = 0;
  /// The number of merged groups of rotations with equal axes.
  size_t numMerges = 0;
  /// The number of groups in the output that the pass did not merge, because
  /// the Clifford rotation of their sum cannot be absorbed.
  size_t numSkippedMerges = 0;
  /// The number of regroupings to the fixed-point layering that changed the
  /// IR, including the grouping of flat input.
  size_t numRegroups = 0;
};

/// Reduces the layers of @p func, as `pbc-reduce-layers` does.
///
/// The description of `pbc-reduce-layers` in `Transforms/Passes.td` defines
/// the transformation, its input, and its failures. A function without
/// rotations and layers does not change.
///
/// \returns The counts, or failure with a diagnostic and without a change.
[[nodiscard]] FailureOr<LayerReductionCounts> reduceLayers(func::FuncOp func);

/// Merges the rotations with equal axes within each layer of @p func in
/// place, until no merge applies.
///
/// Each round reads the layers of the IR
/// (`computeRotationLayering(func, LayeringKind::Explicit)`), merges each
/// group of `findMergeGroups` whose sum has fewer non-Clifford rotations
/// (`mergeRotationGroup`), and absorbs the Clifford rotations of the sums
/// (`absorbCliffordRotations`). A group whose Clifford rotation cannot reach
/// the end of its qubits (`pbc::reachesQubitEnd`) stays and counts as skipped.
/// After the last merge, the function removes the empty layers and the wires
/// on which no member acts (`pruneLayers`), and an odd number of factors `−I`
/// becomes one `qco.gphase(π)` at the start of the body.
///
/// The result stays in layered normal form, but the layers need not be the
/// fixed point: a merge can empty a layer or let a later rotation commute with
/// a whole earlier layer, and absorption conjugates later rotations. The
/// function does not regroup; `pbc-reduce-layers` and `pbc-mcr-merge` call
/// `regroupLayers` when no merge applies. It does not check its input.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`).
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Gets the merges of this call added to `numMerges`, and the
///               groups that its last round skipped in `numSkippedMerges`.
///               The other counts do not change.
/// \returns Failure, after a partial rewrite, with a diagnostic if
///          `computeRotationLayering` fails or if the absorption of a merge
///          is blocked.
[[nodiscard]] LogicalResult mergeWithinLayers(func::FuncOp func,
                                              RewriterBase& rewriter,
                                              LayerReductionCounts& counts);

/// Merges the rotations with equal axes of @p func in place and regroups it,
/// until the layers are the fixed point and no merge applies.
///
/// This is the loop of `pbc-reduce-layers` without its input checks: it calls
/// `mergeWithinLayers`, then `regroupLayers`, and repeats while the regroup
/// changes the IR. The result holds one fixed-point layer in each `pbc.layer`,
/// and no group of `findMergeGroups` can merge, except the groups that
/// `mergeWithinLayers` skips. A second call changes nothing. `pbc-mcr-sweep`
/// runs this function after each sweep, as the step "MergeAndExtract" of the
/// MCR compiler (arXiv:2509.20052, Algorithm 2).
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`).
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Gets the merges of this call added to `numMerges` and the
///               regroupings that changed the IR added to `numRegroups`.
///               `numSkippedMerges` gets the groups that the last round of
///               merging skipped. The other counts do not change.
/// \returns Failure, after a partial rewrite, with a diagnostic if
///          `mergeWithinLayers` or `regroupLayers` fails.
[[nodiscard]] LogicalResult mergeToFixedPoint(func::FuncOp func,
                                              RewriterBase& rewriter,
                                              LayerReductionCounts& counts);

} // namespace mlir::pbc
