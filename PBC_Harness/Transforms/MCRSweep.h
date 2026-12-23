/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file MCRSweep.h
/// Declares the sweep schedule of the MCR compiler of Mori, Hakoshima, and
/// Fujii (arXiv:2509.20052, Algorithm 2), which `pbc-mcr-sweep` runs.
///
/// A sweep applies one rewrite, StandardMCR or EndpointMCR, to the pairs or
/// triples of adjacent T layers, in layer order, whether or not a merge
/// follows (`applyMCRExchange`). The schedule alternates the
/// two rewrites, starting and ending with EndpointMCR, and merges the
/// rotations with equal axes after each sweep (`mergeToFixedPoint`).
/// `pbc-mcr-merge` uses the same rewrites with another strategy: it applies a
/// rewrite only together with the merges that it enables.
///
/// The sweep follows the authors' code (yforest-osaka/mcr, `mcr_swap` and
/// `three_layer_nontrivial_swap`), which changes the T layers in place during
/// a sweep and skips some windows after an exchange. The description of
/// `pbc-mcr-sweep` in `Transforms/Passes.td` defines these skips.
///
/// The rotations lie directly in the function body during the schedule, and one
/// `RotationLayering` holds the T layers from the first sweep to the last
/// merge.
///
/// An option adds the authors' identity padding between runs of the schedule
/// (`full_optimization` and `attempt_mcr_retry`): on a copy, it inserts
/// identities `M_{−π/8}·M_{π/8}` that can let StandardMCR exchange where it
/// could not before, runs a padded schedule, and keeps the copy if it has at
/// most as many rotations.

#pragma once

#include "Analysis/Layering.h"
#include "Transforms/LayerOptimization.h"
#include "Transforms/MCRWindows.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <cstddef>

namespace mlir::pbc {

/// The schedule of `sweepWithMCR`.
struct MCRSweepOptions {
  /// The number of rounds of a StandardMCR sweep and an EndpointMCR sweep
  /// after the first EndpointMCR sweep. The schedule has `2·rounds + 1`
  /// sweeps, which is `N_iter` of the paper. The default gives the seven
  /// sweeps of the authors' code.
  unsigned rounds = 3;
  /// The maximum number of padding attempts after the schedule. Each attempt
  /// pads the layers on a copy (`padMCRSweepLayers`) and runs the padded
  /// schedule. The default 0 does not pad; the authors use 3.
  unsigned paddingAttempts = 0;
};

/// The counts of one `sweepWithMCR` call, or the counts that `runMCRSweep`
/// adds: the statistics of `pbc-mcr-sweep` for one function.
///
/// The counts describe the result: they include the sweeps, exchanges, and
/// merges of the kept padding attempts, and a discarded attempt adds only to
/// `numPaddingAttempts`.
struct MCRSweepCounts : LayerOptimizationCounts {
  /// The number of sweeps that ran.
  size_t numSweeps = 0;
  /// The number of exchanges with StandardMCR.
  size_t numStandardExchanges = 0;
  /// The number of exchanges with EndpointMCR.
  size_t numEndpointExchanges = 0;
  /// The number of exchanges that split a rotation.
  size_t numSplits = 0;
  /// The number of pairs of T layers that StandardMCR sweeps skipped.
  size_t numSkippedPairs = 0;
  /// The number of triples of T layers that EndpointMCR sweeps skipped.
  size_t numSkippedTriples = 0;
  /// The number of merged groups of `mergeToFixedPoint` after the sweeps.
  size_t numMerges = 0;
  /// The number of padding attempts, kept or discarded.
  size_t numPaddingAttempts = 0;
  /// The number of padding attempts whose result replaced the function.
  size_t numKeptPaddingAttempts = 0;
  /// The number of identities that the kept attempts inserted, each of two
  /// π/8 rotations.
  size_t numPads = 0;
};

/// Where `applyMCRExchange` put the trailing rotations of an exchange.
///
/// The trailing rotations are the rotations that the exchange moves to the
/// end of the window: `A'` and `B'` for StandardMCR and `C'` for EndpointMCR.
/// The remainder is the layer of the other members of the last window layer.
struct MCRExchangePlacement {
  /// The index of the layer of the trailing rotations in the layering after the
  /// exchange.
  unsigned trailingLayer;
  /// True if the remainder has members and a trailing rotation anticommutes
  /// with one of them. The remainder is then the layer after the trailing
  /// layer. Otherwise the trailing layer holds the trailing rotations and
  /// the remainder.
  bool remainderSeparate;
};

/// Applies the MCR exchange @p step to @p func and updates @p layering.
///
/// The function applies the rewrite with `applyMCRWindow`, without merges,
/// and puts the result into layers without changing the order of the
/// rotations:
///
/// - StandardMCR, `C', D', A', B'`: `C'` and `D'` form a new layer. `A'` and
///   `B'` join the remainder at its start if both commute with each of its
///   members, and otherwise form a new layer before it.
/// - EndpointMCR, `D', A', B', C'`: `D'` forms a new layer, `A'` and `B'` form
///   a new layer, and `C'` joins the remainder under the same rule.
///
/// The other members of the first window layer stay a layer before the
/// window. No rotation of the result joins a layer outside the window, so
/// the layers before and after the window keep their members. An exchange
/// without a split permutes the rotations of the window layers and changes
/// signs, but no axis. After a split, the absorbed Clifford rotation also
/// conjugates the rotations after it.
///
/// The exchange keeps the number of π/8 rotations, the measurement outcomes,
/// and their probabilities. It keeps the unitary, including global phase,
/// unless it absorbs a Clifford rotation. The layers stay valid. Their number
/// grows by one if the first window layer has other members, and by one if the
/// remainder stays separate. Layers without members stay.
///
/// \param func A function as for `applyMCRWindow`.
/// \param layering The layering of @p func, as for `applyMCRWindow`. It is the
///                 inlined layering of the changed function on success.
/// \param step A window that `matchMCRExchange` or `findMCRExchange` returned
///             for @p layering.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The placement of the trailing rotations. Failure, with a
///          diagnostic and after a partial rewrite, if the Clifford rotation
///          of a split cannot be absorbed, as for `applyMCRWindow`. The
///          layering is then not valid.
[[nodiscard]] FailureOr<MCRExchangePlacement>
applyMCRExchange(func::FuncOp func, RotationLayering& layering,
                 const MCRWindow& step, RewriterBase& rewriter);

/// Runs one sweep of @p rewrite over the layers of @p func and updates
/// @p layering.
///
/// The description of `pbc-mcr-sweep` in `Transforms/Passes.td` defines the
/// sweep: the windows that it visits, the exchange that it takes at each, and
/// the windows that it skips after an exchange. The sweep first inlines the
/// layers and removes the empty ones, also if no exchange follows. It does not
/// merge; equal axes can share a layer afterwards.
///
/// The sweep works on the given layers. The schedule calls it on the
/// fixed-point layers, the T layers of the paper, except for the first sweep
/// after padding, which runs on the padded layers.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`), or its form with inlined
///             layers.
/// \param layering The layering of @p func in one of the two states of
///                 `RotationLayering`. On success, it is the inlined layering
///                 of the changed function.
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`.
/// \param rewriter The rewriter that makes and reports every change.
/// \param counts Gets the exchanges, splits, and skips of the sweep added.
///               The other counts do not change.
/// \returns Failure, with a diagnostic and after a partial rewrite, if the
///          Clifford rotation of a split cannot be absorbed
///          (`applyMCRExchange`). The layering is then not valid, and the
///          function has no `pbc.layer`.
[[nodiscard]] LogicalResult
runMCRSweep(func::FuncOp func, RotationLayering& layering, MCRRewrite rewrite,
            RewriterBase& rewriter, MCRSweepCounts& counts);

/// Inserts the identities of one padding attempt into the layers of
/// @p layering and updates the layering.
///
/// The description of `pbc-mcr-sweep` in `Transforms/Passes.td` defines the
/// positions and the pads. The function decides all pads on the given layers,
/// and then pads every position. For layer ℓ whose next layer has exactly two
/// members `b` and `c`, it inserts `X = M_{π/8}` and then `Y = M_{−π/8}`, where
/// `M` is the unsigned axis of `abc` and `a` is the first member of layer ℓ. It
/// skips a position where `M` is the identity or layer ℓ is empty. Layer ℓ
/// splits into its members that anticommute with `M` and a layer with its other
/// members, `X`, and `Y`. The result applies the same unitary, including global
/// phase, but its layers are not the fixed point. Empty layers stay.
///
/// \param layering A layering in one of the two states of `RotationLayering`,
///                 which is inlined afterwards. The schedule calls the function
///                 on the fixed-point layers.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The number of identities inserted.
size_t padMCRSweepLayers(RotationLayering& layering, RewriterBase& rewriter);

/// Lowers the number of π/8 rotations of @p func with the sweep schedule of
/// the MCR compiler, as `pbc-mcr-sweep` does.
///
/// The description of `pbc-mcr-sweep` in `Transforms/Passes.td` defines the
/// schedule, its input, and its failures. A function without rotations does
/// not change.
///
/// \param func The function, which the call changes in place. On success, its
///             `pbc.layer` operations hold the fixed-point layers.
/// \param options The schedule.
/// \returns The counts of the result, to which a discarded padding attempt
///          adds only `numPaddingAttempts`. Failure with a diagnostic if an
///          input check fails, and then @p func does not change, or if an
///          absorption fails. Then @p func is partially rewritten and has no
///          `pbc.layer`, except if the absorption fails in a padding attempt:
///          @p func then has the rotations from before the attempt in their
///          fixed-point layers.
[[nodiscard]] FailureOr<MCRSweepCounts>
sweepWithMCR(func::FuncOp func, const MCRSweepOptions& options = {});

} // namespace mlir::pbc
