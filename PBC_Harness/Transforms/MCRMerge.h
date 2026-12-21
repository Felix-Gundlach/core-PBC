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
/// The windows of the rewrites come from adjacent layers. The step works on
/// the layers of the IR: a function in layered normal form
/// (`pbc::verifyLayeredNormalForm`) and its explicit layering
/// (`pbc::computeRotationLayering` with `LayeringKind::Explicit`). The step
/// changes only the layers that it touches, and keeps layered normal form. At
/// the fixed point of `pbc::computeRotationLayering`, the layers equal the T
/// layers of Mori, Hakoshima, and Fujii (arXiv:2509.20052, Definition 1).
/// `MultiProductCommutation.h` describes the notation.
///
/// A padded step (Section III.3 of the paper) creates a StandardMCR window
/// from three rotations with an inserted identity (`applyPaddedStandardMCR`).
/// The identity adds two π/8 rotations, so a padded step applies only if it
/// enables at least two merges. Then it also removes at least two π/8
/// rotations.
///
/// An _MCR exchange_ applies StandardMCR or EndpointMCR without merges, as one
/// step of a sweep of the paper's MCR compiler (Algorithm 2). The exchange
/// functions share the windows, their search order, and the rewrite with the
/// merge step; `MCRSweep.h` schedules them.

#pragma once

#include "Analysis/Layering.h"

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

/// The rewrite of an MCR merge step.
enum class MCRRewrite : uint8_t {
  /// StandardMCR (`applyStandardMCR`) on two adjacent layers.
  Standard,
  /// EndpointMCR (`applyEndpointMCR`) around a layer with two rotations.
  Endpoint,
  /// StandardMCR with an inserted identity (`applyPaddedStandardMCR`) on two
  /// adjacent layers.
  Padded,
};

/// Marks the position of `MCRMergeStep::window` that a padded step does not
/// use.
inline constexpr unsigned NO_MCR_ROTATION =
    std::numeric_limits<unsigned>::max();

/// One MCR merge step that `matchMCRMergeStep` or `findMCRMergeStep` found.
///
/// The indices refer to the `RotationLayering` that the step was found in.
struct MCRMergeStep {
  /// The rewrite.
  MCRRewrite rewrite;
  /// The rotations, as indices into `RotationLayering::rotations`, in the
  /// parameter order of `applyStandardMCR` (`A, B, C, D`),
  /// `applyEndpointMCR` (`C, A, B, D`), or `applyPaddedStandardMCR`
  /// (`S, P, Q` or `P, Q, S`, in program order). A padded step has
  /// `NO_MCR_ROTATION` at position 3.
  std::array<unsigned, 4> window;
  /// True if the rewrite splits a rotation into a Clifford rotation and the
  /// rest, the π/8 rotation with the opposite sign.
  bool splits;
  /// For each merge that the step enables: the position in `window` of the
  /// rotation, which for a split rotation is its rest, and the index of its
  /// partner. In a padded step, position 3 is the pad `X` and position 4 the
  /// compensation `Y`. Each pair consists of two π/8 rotations with one axis.
  SmallVector<std::pair<unsigned, unsigned>, 4> merges;
};

/// The rewrites that `findMCRMergeStep` and `mergeWithMCR` use.
struct MCRMergeOptions {
  /// Use StandardMCR.
  bool standard = true;
  /// Use EndpointMCR.
  bool endpoint = true;
  /// Use padded StandardMCR, as the last choice.
  bool padded = false;
};

/// The counts of one `mergeWithMCR` call.
///
/// These are the statistics of `pbc-mcr-merge` for one function. Pass
/// statistics count only in builds with `LLVM_ENABLE_STATS`, so tests and
/// tools read the counts here.
struct MCRMergeCounts {
  /// The number of rotations in the input.
  size_t numRotationsBefore = 0;
  /// The number of rotations in the output.
  size_t numRotationsAfter = 0;
  /// The number of fixed-point layers of the input.
  size_t numLayersBefore = 0;
  /// The number of `pbc.layer` operations of the output, which equals the
  /// number of its fixed-point layers.
  size_t numLayersAfter = 0;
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
  /// The number of regroupings to the fixed-point layering that changed the
  /// IR, including the grouping of flat input.
  size_t numRegroups = 0;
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
/// The cost is `O(n·W/64)` for `n` rotations on `W` wires. The IR does not
/// change.
///
/// Every valid layering supports this order, because the rotations of one
/// layer commute and the layers execute in order. With the explicit layering
/// of a function in layered normal form, the order is the order of the IR
/// after `applyMCRMergeStep` makes the window contiguous.
///
/// \param layering A valid layering of a function in PBC normal form: the
///                 fixed point, or the explicit layering of a function in
///                 layered normal form. `applyMCRMergeStep` requires the
///                 explicit layering.
/// \param rewrite The rewrite.
/// \param window Indices into `layering.rotations`, in the parameter order of
///               the rewrite, as `MCRMergeStep::window` describes it.
/// \returns The step, or `std::nullopt` if the window does not match or
///          enables too few merges.
[[nodiscard]] std::optional<MCRMergeStep>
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
/// is the size of layer ℓ and `W` the number of wires, plus `O(n·W/64)` for
/// each window that satisfies the relation. The padded windows add
/// `O(Σ_ℓ (m_ℓ·m_{ℓ+1}² + m_ℓ²·m_{ℓ+1})·W/64)` and `O(n·W/64)` for each
/// window that satisfies the conditions.
///
/// \param layering A valid layering, as for `matchMCRMergeStep`.
/// \param options The rewrites to try. The search skips the windows of the
///                other rewrites.
/// \returns The step, or `std::nullopt` if no window enables a merge.
[[nodiscard]] std::optional<MCRMergeStep>
findMCRMergeStep(const RotationLayering& layering,
                 const MCRMergeOptions& options);

/// Applies the MCR merge step @p step to the layers of @p func.
///
/// The step:
///
/// 1. makes the window contiguous: it splits the layers of the window
///    (`splitLayer`) so that the window rotations of the first layer are at
///    its end and those of the later layers at their start, and inlines the
///    window rotations (`inlineLayer`). Because no operation lies between two
///    layers, the window is then contiguous and in the order of
///    `matchMCRMergeStep`;
/// 2. applies the rewrite to the window. A padded step inserts the pad and
///    the compensation here;
/// 3. puts the result into layers without changing its order: the longest
///    prefix of non-Clifford rotations that commute with each other and with
///    the layer before the result joins that layer, the longest such suffix
///    for the layer after it joins that layer, and each maximal run of the
///    other non-Clifford rotations that commute in pairs becomes a new layer.
///    The Clifford rotation of a split stays between the layers;
/// 4. merges each rotation of `step.merges` with its partner
///    (`mergeRotationGroup`), also across layers;
/// 5. absorbs the Clifford rotation of a split and the Clifford rotations of
///    the merges (`absorbCliffordRotations`);
/// 6. removes empty layers and the wires on which no member acts
///    (`pruneLayers`).
///
/// Each merge removes two π/8 rotations, so a step removes at least two,
/// including the two of the pad of a padded step. The step keeps the
/// measurement outcomes and their probabilities, and it does not add a global
/// phase. The result is in layered normal form, but its layers need not be
/// the fixed point: the number of layers can grow by up to two, or by up to
/// three for a padded step.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`).
/// \param layering The explicit layering of @p func
///                 (`computeRotationLayering(func, LayeringKind::Explicit)`),
///                 without a change to @p func since it was computed.
/// \param step A step that `matchMCRMergeStep` or `findMCRMergeStep`
///             returned for @p layering.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure, with a diagnostic, if a Clifford rotation cannot be
///          absorbed, for example because @p func returns its qubit. The
///          function is then changed and not in normal form, but it keeps the
///          outcome distribution. Failure under the conditions above
///          indicates a defect in the caller or in this function.
[[nodiscard]] LogicalResult applyMCRMergeStep(func::FuncOp func,
                                              const RotationLayering& layering,
                                              const MCRMergeStep& step,
                                              RewriterBase& rewriter);

/// Checks whether the rotations @p window form an MCR exchange: a window of
/// StandardMCR or EndpointMCR that satisfies the relation, whether or not it
/// enables a merge.
///
/// The window and the relation are those of `matchMCRMergeStep`: every
/// rotation is a π/8 rotation, the rotations are in the layers that the
/// rewrite requires, and `getMultiProductSign` holds, so `A` and `B` have
/// different axes. The signs select the direct case or the split case. The
/// cost is `O(W/64)` for `W` wires. The IR does not change.
///
/// \param layering A valid layering, as for `matchMCRMergeStep`.
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`. A padded
///                window is never an exchange.
/// \param window Indices into `layering.rotations`, in the parameter order of
///               the rewrite.
/// \returns The step with an empty `merges` list, or `std::nullopt` if the
///          window does not match.
[[nodiscard]] std::optional<MCRMergeStep>
matchMCRExchange(const RotationLayering& layering, MCRRewrite rewrite,
                 std::array<unsigned, 4> window);

/// Returns the first MCR exchange of @p rewrite at layer @p level of
/// @p layering.
///
/// The windows at a level are the StandardMCR windows with `A` and `B` in
/// layer @p level and `C` and `D` in the next layer, or the EndpointMCR
/// windows with `C` in layer @p level. They come in the order of
/// `findMCRMergeStep`, which is also the order of the authors' code
/// (yforest-osaka/mcr, `find_mcr` and `find_nontrivial_swap`). The first
/// window that `matchMCRExchange` accepts wins.
///
/// The cost is `O(m_ℓ²·m_{ℓ+1}·W/64)` for StandardMCR and
/// `O((m_ℓ + m_{ℓ+2})·W/64)` for EndpointMCR, where `m_ℓ` is the size of
/// layer ℓ and `W` the number of wires.
///
/// \param layering A valid layering, as for `matchMCRMergeStep`.
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`.
/// \param level The layer of `A` and `B` for StandardMCR, or of `C` for
///              EndpointMCR.
/// \returns The step with an empty `merges` list, or `std::nullopt` if no
///          window at @p level matches or the layers after @p level are too
///          few.
[[nodiscard]] std::optional<MCRMergeStep>
findMCRExchange(const RotationLayering& layering, MCRRewrite rewrite,
                size_t level);

/// Where `applyMCRExchange` put the trailing rotations of an exchange.
///
/// The trailing rotations are the rotations that the exchange moves to the
/// end of the window: `A'` and `B'` for StandardMCR and `C'` for EndpointMCR.
/// The remainder is the layer of the other members of the last window layer.
struct MCRExchangePlacement {
  /// The index of the layer of the trailing rotations in the explicit
  /// layering after the exchange.
  unsigned trailingLayer;
  /// True if the remainder has members and a trailing rotation anticommutes
  /// with one of them. The remainder is then the layer after the trailing
  /// layer. Otherwise the trailing layer holds the trailing rotations and
  /// the remainder.
  bool remainderSeparate;
};

/// Applies the MCR exchange @p step to the layers of @p func.
///
/// The function makes the window contiguous and applies the rewrite as
/// `applyMCRMergeStep` does. It then puts the result into layers without
/// changing the order of the rotations:
///
/// - StandardMCR, `C', D', A', B'`: `C'` and `D'` form a new layer. `A'` and
///   `B'` join the remainder at its start if both commute with each of its
///   members, and otherwise form a new layer before it.
/// - EndpointMCR, `D', A', B', C'`: `D'` forms a new layer, `A'` and `B'` form
///   a new layer, and `C'` joins the remainder under the same rule.
///
/// The other members of the first window layer stay a layer before the
/// window. No rotation of the result joins a layer outside the window, so
/// the layers before and after the window keep their members. The function
/// then absorbs the Clifford rotation of a split
/// (`absorbCliffordRotations`), which conjugates the rotations after it, and
/// removes the wires on which no member acts (`pruneLayers`).
///
/// The exchange keeps the number of π/8 rotations, the measurement outcomes,
/// and their probabilities. It keeps the unitary, including global phase,
/// unless it absorbs a Clifford rotation. The result is in layered normal
/// form. It has the layers of @p layering, plus one if the first window layer
/// has other members, and plus one if the remainder stays separate.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`).
/// \param layering The explicit layering of @p func, without a change to
///                 @p func since it was computed.
/// \param step A step that `matchMCRExchange` or `findMCRExchange` returned
///             for @p layering.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The placement of the trailing rotations. Failure, with a
///          diagnostic and after a partial rewrite, if the Clifford rotation
///          of a split cannot be absorbed, as for `applyMCRMergeStep`.
[[nodiscard]] FailureOr<MCRExchangePlacement>
applyMCRExchange(func::FuncOp func, const RotationLayering& layering,
                 const MCRMergeStep& step, RewriterBase& rewriter);

/// Lowers the number of π/8 rotations of @p func with MCR merge steps, as
/// `pbc-mcr-merge` does.
///
/// The description of `pbc-mcr-merge` in `Transforms/Passes.td` defines the
/// strategy, its input, and its failures. A function without rotations does
/// not change.
///
/// \param func The function, which the call changes in place. A flat
///             function is grouped first.
/// \param options The rewrites to use.
/// \returns The counts, or failure with a diagnostic. If an input check
///          fails, @p func does not change. If an absorption fails, @p func is
///          partially rewritten.
[[nodiscard]] FailureOr<MCRMergeCounts>
mergeWithMCR(func::FuncOp func, const MCRMergeOptions& options = {});

} // namespace mlir::pbc
