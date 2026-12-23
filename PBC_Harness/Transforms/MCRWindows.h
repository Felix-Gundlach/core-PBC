/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file MCRWindows.h
/// Declares the windows of the MCR rewrites in the layers of a function: how
/// they match, how they are found, and how a rewrite is applied to one.
///
/// The rewrites StandardMCR and EndpointMCR (`MultiProductCommutation.h`)
/// exchange two pairs of π/8 rotations by the multi-product commutation
/// relation (MCR) of Mori, Hakoshima, and Fujii (arXiv:2509.20052). Their
/// windows come from adjacent layers of a function, read through its
/// `pbc::RotationLayering`. At the fixed point of
/// `pbc::computeRotationLayering`, the layers equal the T layers of the paper
/// (Definition 1). `MultiProductCommutation.h` describes the notation.
///
/// Two strategies use the windows. The MCR merge step of `pbc-mcr-merge`
/// (`MCRMerge.h`) applies a rewrite only together with the merges that it
/// enables. An _MCR exchange_ of `pbc-mcr-sweep` (`MCRSweep.h`) applies
/// StandardMCR or EndpointMCR without merges, as one step of a sweep of the
/// paper's MCR compiler (Algorithm 2). Both share the windows, their search
/// order, and the rewrite (`applyMCRWindow`), and differ in how they put the
/// result of the rewrite into layers (`MCRPlacement`).

#pragma once

#include "Analysis/Layering.h"
#include "Analysis/PauliString.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::pbc {

/// The rewrite of an MCR window.
enum class MCRRewrite : uint8_t {
  /// StandardMCR (`applyStandardMCR`) on two adjacent layers.
  Standard,
  /// EndpointMCR (`applyEndpointMCR`) around a layer with two rotations.
  Endpoint,
  /// StandardMCR with an inserted identity (`applyPaddedStandardMCR`) on two
  /// adjacent layers.
  Padded,
};

/// The angle exponent of a π/8 rotation, the only rotations of an MCR window.
inline constexpr uint64_t MCR_PI_8_EXPONENT = 3;

/// Marks the position of `MCRWindow::window` that a padded window does not
/// use.
inline constexpr unsigned NO_MCR_ROTATION =
    std::numeric_limits<unsigned>::max();

/// An MCR window of a layering, as a match or a search returns it.
///
/// An MCR merge step (`matchMCRMergeStep`, `findMCRMergeStep`) also lists the
/// merges that it enables. An MCR exchange (`matchMCRExchange`,
/// `findMCRExchange`) has an empty `merges` list. The indices refer to the
/// `RotationLayering` that the window was found in.
struct MCRWindow {
  /// The rewrite.
  MCRRewrite rewrite;
  /// The rotations, as indices into `RotationLayering::rotations`, in the
  /// parameter order of `applyStandardMCR` (`A, B, C, D`),
  /// `applyEndpointMCR` (`C, A, B, D`), or `applyPaddedStandardMCR`
  /// (`S, P, Q` or `P, Q, S`, in program order). A padded window has
  /// `NO_MCR_ROTATION` at position 3.
  std::array<unsigned, 4> window;
  /// True if the rewrite splits a rotation into a Clifford rotation and the
  /// rest, the π/8 rotation with the opposite sign.
  bool splits;
  /// For each merge that a merge step enables: the position in `window` of
  /// the rotation, which for a split rotation is its rest, and the index of
  /// its partner. In a padded step, position 3 is the pad `X` and position 4
  /// the compensation `Y`. Each pair consists of two π/8 rotations with one
  /// axis. Empty for an exchange.
  SmallVector<std::pair<unsigned, unsigned>, 4> merges;
};

/// Returns true if rotation @p index of @p layering is a π/8 rotation.
[[nodiscard]] bool isMCRPi8(const RotationLayering& layering, unsigned index);

/// Returns the rotations of @p window, without the unused position of a
/// padded window.
[[nodiscard]] ArrayRef<unsigned>
getMCRWindowRotations(MCRRewrite rewrite,
                      const std::array<unsigned, 4>& window);

/// Returns true if the pad of the padded window @p window goes before the
/// window, that is, if `S` is in the layer before `P` and `Q`.
[[nodiscard]] bool padsMCRWindowBefore(const RotationLayering& layering,
                                       const std::array<unsigned, 4>& window);

/// Returns the window positions of the non-Clifford rotations of the result
/// of @p rewrite, in the order of `MultiProductRewrite::rotations` or
/// `PaddedMultiProductRewrite::rotations`.
///
/// In StandardMCR and EndpointMCR, the split rotation is at window position
/// 0, and the Clifford rotation of a split comes first. In a padded window,
/// position 3 is the pad `X` and position 4 the compensation `Y`.
///
/// \param padsBefore For a padded window, true if `S` is the first window
///                   rotation (`padsMCRWindowBefore`).
[[nodiscard]] ArrayRef<unsigned> getMCRResultOrder(MCRRewrite rewrite,
                                                   bool padsBefore);

/// Checks whether the rotations @p window form a padded window, and returns
/// the axis of its pad and compensation.
///
/// The window has distinct π/8 rotations, `NO_MCR_ROTATION` at position 3,
/// and one of two shapes: `S` in layer ℓ and `P`, `Q` in layer ℓ+1, or `P`,
/// `Q` in layer ℓ and `S` in layer ℓ+1. `P` and `Q` must commute and have
/// different axes, and `S` must anticommute with both
/// (`getMultiProductAxis`). The cost is `O(W/64)` for `W` wires.
///
/// \returns The axis of `SPQ` without its sign, or `std::nullopt` if the
///          window does not match.
[[nodiscard]] std::optional<PauliString>
matchMCRPaddedWindow(const RotationLayering& layering,
                     const std::array<unsigned, 4>& window);

/// Checks whether the rotations @p window form an MCR exchange: a window of
/// StandardMCR or EndpointMCR that satisfies the relation, whether or not it
/// enables a merge.
///
/// The window must be one of these, with every rotation a π/8 rotation
/// (angle exponent `k = 3`):
///
/// - StandardMCR: `A` and `B` are in layer ℓ, and `C` and `D` in layer ℓ+1.
/// - EndpointMCR: layer ℓ contains exactly `A` and `B`, `C` is in layer ℓ−1,
///   and `D` is in layer ℓ+1.
///
/// The relation must hold (`getMultiProductSign`), so `A` and `B` have
/// different axes. The signs select the direct case or the split case. The
/// cost is `O(W/64)` for `W` wires. The IR does not change.
///
/// \param layering A valid layering of a function in PBC normal form: the
///                 fixed point, or a layering in one of the two states of
///                 `RotationLayering`, which `applyMCRWindow` requires.
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`. A padded
///                window is never an exchange.
/// \param window Indices into `layering.rotations`, in the parameter order of
///               the rewrite.
/// \returns The window with an empty `merges` list, or `std::nullopt` if the
///          window does not match.
[[nodiscard]] std::optional<MCRWindow>
matchMCRExchange(const RotationLayering& layering, MCRRewrite rewrite,
                 std::array<unsigned, 4> window);

/// The function that `findMCRWindowAtLevel` calls for each window: it returns
/// the match of the window, or `std::nullopt` to continue the search.
using MCRWindowMatcher =
    function_ref<std::optional<MCRWindow>(const std::array<unsigned, 4>&)>;

/// Returns the first window of @p rewrite at @p level that @p match accepts.
///
/// The windows of StandardMCR have `A` and `B` in layer @p level and `C` and
/// `D` in the next layer. The pairs `A, B` come in lexicographic order of
/// their positions in the layer, and `C` runs over the next layer in order.
/// `D` is the first π/8 rotation of the next layer after `C` with the axis of
/// `ABC`. The windows of EndpointMCR have `C` in layer @p level, the two
/// members of the next layer as `A` and `B`, and `D` in the layer after it.
/// `C` runs over its layer in order, and `D` is the first π/8 rotation of its
/// layer with the axis of `ABC`. This is also the order of the authors' code
/// (yforest-osaka/mcr, `find_mcr` and `find_nontrivial_swap`).
///
/// The function calls @p match only for windows of π/8 rotations in which `C`
/// anticommutes with `A` and `B` and `D` has the axis of `ABC`. The cost is
/// `O(m_ℓ²·m_{ℓ+1}·W/64)` for StandardMCR and `O((m_ℓ + m_{ℓ+2})·W/64)` for
/// EndpointMCR, where `m_ℓ` is the size of layer ℓ and `W` the number of
/// wires, plus the cost of @p match.
///
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`.
/// \returns The first accepted window, or `std::nullopt` if there is none or
///          the layers after @p level are too few.
[[nodiscard]] std::optional<MCRWindow>
findMCRWindowAtLevel(const RotationLayering& layering, MCRRewrite rewrite,
                     size_t level, MCRWindowMatcher match);

/// Returns the first MCR exchange of @p rewrite at layer @p level of
/// @p layering.
///
/// The windows come in the order of `findMCRWindowAtLevel`. The first window
/// that `matchMCRExchange` accepts wins.
///
/// \param layering A valid layering, as for `matchMCRExchange`.
/// \param rewrite `MCRRewrite::Standard` or `MCRRewrite::Endpoint`.
/// \param level The layer of `A` and `B` for StandardMCR, or of `C` for
///              EndpointMCR.
/// \returns The window with an empty `merges` list, or `std::nullopt` if no
///          window at @p level matches or the layers after @p level are too
///          few.
[[nodiscard]] std::optional<MCRWindow>
findMCRExchange(const RotationLayering& layering, MCRRewrite rewrite,
                size_t level);

/// The layers of the result of a rewrite.
///
/// The non-Clifford rotations of the result keep their order
/// (`getMCRResultOrder`): a prefix joins the previous layer, then come new
/// layers, and a suffix joins the next layer. The numbers add up to the number
/// of these rotations, which is 4, or 5 for a padded window.
///
/// The _previous_ layer has the other members of the first window layer. If
/// there are none, it is the layer before the first window layer, even if that
/// has no members. The _next_ layer is defined in the same way at the last
/// window layer.
///
/// Each layer must commute in pairs. The Clifford rotation of a split lies
/// before the result and is in no layer, so no rotation can join the previous
/// layer after a split.
struct MCRPlacement {
  /// The number of rotations that join the previous layer, at its end.
  unsigned numJoinPrevious = 0;
  /// The number of rotations in each new layer.
  SmallVector<unsigned, 5> newLayers;
  /// The number of rotations that join the next layer, at its start.
  unsigned numJoinNext = 0;
};

/// Returns the members of layer @p layer that are not in @p window, in program
/// order.
[[nodiscard]] SmallVector<unsigned>
getMCRRemainder(const RotationLayering& layering, ArrayRef<unsigned> window,
                unsigned layer);

/// Applies the rewrite of the window @p step to @p func and updates
/// @p layering.
///
/// The function:
///
/// 1. inlines the layers if they are in the IR (`inlineLayers`);
/// 2. makes the window contiguous: it moves the window rotations of the first
///    layer after its other members, and those of the last layer before its
///    other members (`permuteRotations`);
/// 3. applies the rewrite to the window. A padded window gets its pad and
///    compensation here;
/// 4. merges each rotation of `step.merges` with its partner
///    (`mergeRotationGroup`), also across layers;
/// 5. puts the result into the layers of @p placement. If the step has merges,
///    it then removes all layers without members, also those of the input
///    (`dropEmptyLayers`);
/// 6. absorbs the Clifford rotation of a split and the Clifford rotations of
///    the merges (`absorbPendingCliffords`).
///
/// The rewrite and the merges change only the layers from the first to the last
/// one that holds a window rotation or a partner or that the result joins. The
/// cost of their update is linear in the size of these layers, plus cheap
/// updates of the later layer numbers and rotation indices. An absorbed
/// Clifford rotation conjugates later rotations, but moves none to another
/// layer.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`), or its inlined form.
/// \param layering The layering of @p func, with the layers in the IR or
///                 inlined (see `RotationLayering`). On success, it is the
///                 inlined layering of the changed function. A wire that loses
///                 its last rotation keeps its number.
/// \param step A window that a match or a search returned for @p layering.
/// \param placement The layers of the result.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure, with a diagnostic, if a Clifford rotation cannot be
///          absorbed, for example because @p func returns its qubit. The
///          function is then flat, partially rewritten, and not in normal form,
///          because the Clifford rotation remains in it, but it keeps the
///          outcome distribution. The layering is not valid.
[[nodiscard]] LogicalResult applyMCRWindow(func::FuncOp func,
                                           RotationLayering& layering,
                                           const MCRWindow& step,
                                           const MCRPlacement& placement,
                                           RewriterBase& rewriter);

/// Returns true if @p product commutes with each of @p others.
[[nodiscard]] bool commutesWithAll(const PauliString& product,
                                   ArrayRef<const PauliString*> others);

} // namespace mlir::pbc
