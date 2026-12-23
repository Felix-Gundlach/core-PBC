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
/// windows come from adjacent layers of a function in layered normal form
/// (`pbc::verifyLayeredNormalForm`), read through its explicit layering
/// (`pbc::computeRotationLayering` with `LayeringKind::Explicit`). At the
/// fixed point of `pbc::computeRotationLayering`, the layers equal the T layers
/// of the paper (Definition 1). `MultiProductCommutation.h` describes the
/// notation.
///
/// Two strategies use the windows. The MCR merge step of `pbc-mcr-merge`
/// (`MCRMerge.h`) applies a rewrite only together with the merges that it
/// enables. An _MCR exchange_ of `pbc-mcr-sweep` (`MCRSweep.h`) applies
/// StandardMCR or EndpointMCR without merges, as one step of a sweep of the
/// paper's MCR compiler (Algorithm 2). Both share the windows, their search
/// order, and the rewrite (`applyMCRWindow`), and differ in how they put the
/// result of the rewrite into layers.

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
///                 fixed point, or the explicit layering of a function in
///                 layered normal form. `applyMCRWindow` requires the
///                 explicit layering.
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

/// A rotation of the result of a rewrite, with its Pauli product.
struct MCRRunRotation {
  PPROp rotation;
  const PauliString* product;
};

/// Puts the rotations of the result of a rewrite into layers without changing
/// their order. The result lies flat where the window was: the Clifford
/// rotation of a split first, then the non-Clifford rotations in their new
/// order.
///
/// A placement can change only the layers of the window and, for a step with
/// merges, the layers directly before and after the window. The update of the
/// layering in `applyMCRWindow` depends on this.
using MCRPlacement = function_ref<void(ArrayRef<MCRRunRotation>)>;

/// Applies the rewrite of the window @p step to the layers of @p func and
/// updates @p layering.
///
/// The function:
///
/// 1. makes the window contiguous: it splits the layers of the window
///    (`splitLayer`) so that the window rotations of the first layer are at
///    its end and those of the later layers at their start, and inlines the
///    window rotations (`inlineLayer`). Because no operation lies between two
///    layers, the window is then contiguous, after the other rotations of the
///    layer of its first rotation;
/// 2. applies the rewrite to the window. A padded window gets its pad and
///    compensation here;
/// 3. calls @p place with the result;
/// 4. merges each rotation of `step.merges` with its partner
///    (`mergeRotationGroup`), also across layers;
/// 5. absorbs the Clifford rotation of a split and the Clifford rotations of
///    the merges (`absorbCliffordRotations`);
/// 6. removes empty layers and the wires on which no member acts
///    (`pruneLayers`): from all layers of @p func after an absorption, and from
///    the changed layers after merges without one. An exchange without a split
///    needs no pruning, because `groupLayer` builds its layers from the qubits
///    of their members;
/// 7. updates @p layering.
///
/// Without a Clifford rotation to absorb, the function changes only the layers
/// from the first to the last one that holds a window rotation or a partner
/// and, for a step with merges, one more layer on each side, which the
/// placement can extend. All other layers keep their operations and their
/// members, and the function reads only the changed layers again. The cost of
/// this update is linear in the size of these layers, plus cheap updates of the
/// later layer numbers and rotation indices. An absorbed Clifford rotation
/// conjugates later rotations, so the function then reads all layers again.
///
/// Wire numbers follow the first use of each wire, which a rewrite at the start
/// of the function can change. A merge can also remove the last rotation on a
/// wire. The updated layering keeps the old numbers and `numWires`, so both can
/// differ from those of a new `computeRotationLayering` call. The products
/// still agree on equality and commutation.
///
/// \param func A function in layered normal form
///             (`pbc::verifyLayeredNormalForm`).
/// \param layering The explicit layering of @p func
///                 (`computeRotationLayering(func, LayeringKind::Explicit)`),
///                 without a change to @p func since it was computed. On
///                 success, it is the explicit layering of the changed
///                 function, up to the wire numbers.
/// \param step A window that a match or a search returned for @p layering.
/// \param rewriter The rewriter that makes and reports every change.
/// \param place Puts the result into layers without changing its order.
/// \returns Failure, with a diagnostic, if a Clifford rotation cannot be
///          absorbed, for example because @p func returns its qubit. The
///          function is then changed and not in normal form, but it keeps the
///          outcome distribution. The layering is then not valid.
[[nodiscard]] LogicalResult applyMCRWindow(func::FuncOp func,
                                           RotationLayering& layering,
                                           const MCRWindow& step,
                                           RewriterBase& rewriter,
                                           MCRPlacement place);

/// Returns true if @p product commutes with each of @p others.
[[nodiscard]] bool commutesWithAll(const PauliString& product,
                                   ArrayRef<const PauliString*> others);

/// Returns the rotations of @p items.
[[nodiscard]] SmallVector<PPROp>
getMCRRunRotations(ArrayRef<MCRRunRotation> items);

/// Wraps @p members, contiguous non-Clifford rotations that commute in pairs,
/// in a layer (`groupLayer`), as a placement does.
void groupMCRLayer(ArrayRef<PPROp> members, RewriterBase& rewriter);

} // namespace mlir::pbc
