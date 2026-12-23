/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file MCRMerge.h
/// Declares the MCR merge step, which exchanges two pairs of π/8 rotations by
/// the multi-product commutation relation (MCR) when the exchange lets
/// rotations with equal axes merge, and the strategy of `pbc-mcr-merge`.
///
/// The rewrites StandardMCR and EndpointMCR (`MultiProductCommutation.h`)
/// keep the number of π/8 rotations. They pay off when they bring a rotation
/// next to another rotation with the same axis, so that the two merge into a
/// π/4 rotation or cancel. One MCR merge step applies one rewrite, merges each
/// pair of rotations that the rewrite brings together, and absorbs the
/// Clifford rotations that the rewrite and the merges create. A step applies
/// only if it enables at least one merge, so it removes at least two π/8
/// rotations. The functions that match and apply one step are public, so that
/// a caller can choose the steps in another way than `mergeWithMCR`.
///
/// The windows of the steps come from adjacent layers of a `RotationLayering`
/// (`MCRWindows.h`). A step works on rotations that lie directly in the
/// function body and updates the layering, whose layers stay valid.
///
/// A padded step (Section III.3 of the paper) creates a StandardMCR window
/// from three rotations with an inserted identity (`applyPaddedStandardMCR`).
/// The identity adds two π/8 rotations, so a padded step applies only if it
/// enables at least two merges. Then it also removes at least two π/8
/// rotations.

#pragma once

#include "Analysis/Layering.h"
#include "Transforms/LayerOptimization.h"
#include "Transforms/MCRWindows.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::pbc {

/// The rewrites that `findMCRMergeStep` and `mergeWithMCR` use.
struct MCRMergeOptions {
  /// Use StandardMCR.
  bool standard = true;
  /// Use EndpointMCR.
  bool endpoint = true;
  /// Use padded StandardMCR, as the last choice.
  bool padded = false;
};

/// The counts of one `mergeWithMCR` call: the statistics of `pbc-mcr-merge`
/// for one function.
struct MCRMergeCounts : LayerOptimizationCounts {
  /// The number of steps with StandardMCR.
  size_t numStandardSteps = 0;
  /// The number of steps with EndpointMCR.
  size_t numEndpointSteps = 0;
  /// The number of padded steps.
  size_t numPaddedSteps = 0;
  /// The number of steps that split a rotation.
  size_t numSplits = 0;
  /// The number of merges that the steps enabled.
  size_t numStepMerges = 0;
  /// The number of merged groups of the plain merging within layers
  /// (`mergeWithinLayers`) before the first step and after each step.
  size_t numPlainMerges = 0;
};

/// Checks whether the rotations @p window form an MCR merge step.
///
/// The window must be one of these, with every rotation a π/8 rotation
/// (angle exponent `k = 3`):
///
/// - StandardMCR: `A` and `B` are in layer ℓ, and `C` and `D` in layer ℓ+1.
/// - EndpointMCR: layer ℓ contains exactly `A` and `B`, `C` is in layer ℓ−1,
///   and `D` is in layer ℓ+1.
/// - Padded: `S` is in layer ℓ and `P`, `Q` are in layer ℓ+1 (the pad goes
///   before the window), or `P`, `Q` are in layer ℓ and `S` is in layer ℓ+1
///   (the pad goes after it). Position 3 is `NO_MCR_ROTATION`.
///
/// For StandardMCR and EndpointMCR, the relation must hold
/// (`getMultiProductSign`), and the signs select the direct case or the split
/// case of the rewrite. For a padded window, `P` and `Q` must have different
/// axes and `S` must anticommute with both (`getMultiProductAxis`). The pad
/// `X` and the compensation `Y` then have the axis of `SPQ`, and the rewrite
/// exchanges directly. The step executes this order of all rotations: the
/// layers in order, each in program order, except that the window is
/// contiguous. The window starts after the other rotations of the layer of its
/// first rotation, and the window rotations of the next layer leave their
/// places there: StandardMCR puts `A, B` at the end of layer ℓ and `C, D` at
/// the start of layer ℓ+1. EndpointMCR puts `C` at the end of layer ℓ−1 and
/// `D` at the start of layer ℓ+1. In this order, with the window replaced by
/// the result of the rewrite, the function scans in both directions from each
/// non-Clifford rotation `R` of the result, including `X` and `Y`. A scan
/// stops at the first rotation that anticommutes with `R`, which can be the
/// Clifford rotation of a split. The first rotation with the axis of `R`
/// before that point is a partner if it is a π/8 rotation outside the result.
/// A partner could not merge with `R` before the rewrite. A step must enable
/// at least one merge, and a padded step at least two.
///
/// The cost is at most `O(n·W/64)` for `n` rotations on `W` wires, because
/// each scan reads only the rotations up to the one that stops it. The IR does
/// not change.
///
/// Every valid layering supports this order, because the rotations of one
/// layer commute and the layers execute in order. With a layering that
/// `applyMCRMergeStep` accepts, it is the order of the IR after that function
/// makes the window contiguous.
///
/// \param layering A valid layering of a function in PBC normal form: the
///                 fixed point, or a layering in one of the two states of
///                 `RotationLayering`, which `applyMCRMergeStep` requires.
/// \param rewrite The rewrite.
/// \param window Indices into `layering.rotations`, in the parameter order of
///               the rewrite, as `MCRWindow::window` describes it.
/// \returns The step, or `std::nullopt` if the window does not match or
///          enables too few merges.
[[nodiscard]] std::optional<MCRWindow>
matchMCRMergeStep(const RotationLayering& layering, MCRRewrite rewrite,
                  std::array<unsigned, 4> window);

/// Returns the first MCR merge step of @p layering in a fixed search order.
///
/// For ℓ = 0, 1, …, the search tries the StandardMCR windows of layers ℓ and
/// ℓ+1, then the EndpointMCR windows with middle layer ℓ+1. For StandardMCR,
/// the pairs `A, B` of layer ℓ come in lexicographic order of their positions
/// in the layer, and `C` runs over layer ℓ+1 in order. `D` is the first π/8
/// rotation of layer ℓ+1 after `C` with the axis of `ABC`. For EndpointMCR,
/// `A` and `B` are the two rotations of the middle layer, `C` runs over layer
/// ℓ, and `D` is the first π/8 rotation of layer ℓ+2 with the axis of `ABC`.
/// The first window that `matchMCRMergeStep` accepts wins.
///
/// If @p options enables padded steps, the search tries padded windows only
/// if no StandardMCR or EndpointMCR window of any level enables a merge. For
/// ℓ = 0, 1, …, it tries the windows with `S` in layer ℓ and `P`, `Q` in
/// layer ℓ+1, then those with `P`, `Q` in layer ℓ and `S` in layer ℓ+1. `S`
/// runs over its layer in order, and the pairs `P, Q` come in lexicographic
/// order of their positions in their layer.
///
/// The cost is `O(Σ_ℓ m_ℓ²·m_{ℓ+1}·W/64)` for the relation tests, where `m_ℓ`
/// is the size of layer ℓ and `W` the number of wires, plus at most
/// `O(n·W/64)` for each window that satisfies the relation. The padded windows
/// add `O(Σ_ℓ (m_ℓ·m_{ℓ+1}² + m_ℓ²·m_{ℓ+1})·W/64)` and at most `O(n·W/64)` for
/// each window that satisfies the conditions.
///
/// \param layering A valid layering, as for `matchMCRMergeStep`.
/// \param options The rewrites to try. The search skips the windows of the
///                other rewrites.
/// \returns The step, or `std::nullopt` if no window enables a merge.
[[nodiscard]] std::optional<MCRWindow>
findMCRMergeStep(const RotationLayering& layering,
                 const MCRMergeOptions& options);

/// Applies the MCR merge step @p step to @p func and updates @p layering.
///
/// The step applies the window with `applyMCRWindow`, which merges each
/// rotation of `step.merges` with its partner and absorbs the Clifford
/// rotations of the split and of the merges. The result goes into layers
/// without a change of its order: the longest prefix of non-Clifford rotations
/// that commute with each other and with the previous layer joins that layer,
/// the longest such suffix for the next layer joins that layer, and each
/// maximal run of the others that commute in pairs becomes a new layer.
/// `MCRPlacement` defines the previous and the next layer. After a split,
/// nothing joins the previous layer, because the Clifford rotation lies
/// between.
///
/// Each merge removes two π/8 rotations, so a step removes at least two,
/// including the two of the pad of a padded step. The step keeps the
/// measurement outcomes and their probabilities, and it does not add a global
/// phase. The layers stay valid, but they need not be the fixed point: the
/// number of layers can grow by up to two, or by up to three for a padded step.
///
/// \param func A function as for `applyMCRWindow`.
/// \param layering The layering of @p func, as for `applyMCRWindow`. On
/// success,
///                 it is the inlined layering of the changed function.
/// \param step A step that `matchMCRMergeStep` or `findMCRMergeStep`
///             returned for @p layering.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure, with a diagnostic, if a Clifford rotation cannot be
///          absorbed. `applyMCRWindow` describes the state of the function and
///          the layering then.
[[nodiscard]] LogicalResult applyMCRMergeStep(func::FuncOp func,
                                              RotationLayering& layering,
                                              const MCRWindow& step,
                                              RewriterBase& rewriter);

/// Lowers the number of π/8 rotations of @p func with MCR merge steps, as
/// `pbc-mcr-merge` does.
///
/// The description of `pbc-mcr-merge` in `Transforms/Passes.td` defines the
/// strategy, its input, and its failures. A function without rotations does
/// not change.
///
/// \param func The function, which the call changes in place. On success, its
///             `pbc.layer` operations hold the fixed-point layers.
/// \param options The rewrites to use.
/// \returns The counts, or failure with a diagnostic. If an input check
///          fails, @p func does not change. If an absorption fails, @p func is
///          partially rewritten and has no `pbc.layer`.
[[nodiscard]] FailureOr<MCRMergeCounts>
mergeWithMCR(func::FuncOp func, const MCRMergeOptions& options = {});

} // namespace mlir::pbc
