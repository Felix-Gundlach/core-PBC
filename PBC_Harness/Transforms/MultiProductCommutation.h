/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file MultiProductCommutation.h
/// Declares the rewrites StandardMCR and EndpointMCR, which exchange two pairs
/// of rotations by the multi-product commutation relation.
///
/// Mori, Hakoshima, and Fujii define the multi-product commutation relation
/// (MCR) in arXiv:2509.20052 (Definition 2 and Theorem 1). Two pairs of
/// rotations can exchange places as blocks, although each rotation of one
/// pair anticommutes with each rotation of the other. The rewrites
/// StandardMCR and EndpointMCR (Algorithm 1) use the relation to move
/// rotations. A later merge can then combine rotations with equal axes that
/// exchanges of commuting rotations cannot bring together. Neither rewrite
/// changes the number of non-Clifford rotations.
///
/// The paper writes `R_P(θ) = exp(−iθP/2)`, and `pbc.ppr` writes
/// `P_φ = exp(−iφP)`. The paper's T-type rotation `R_P(π/4)` is therefore
/// `pbc.ppr P pi_8`. Because `(−P)_φ = P_{−φ}`, the signed axis of
/// `pbc.ppr P s·pi_N` is `s·P`. Below, `A`, `B`, `C`, and `D` are signed
/// axes, and a list such as `A, B, C, D` is an order of execution, first
/// rotation left. `A_{π/4}` is the Clifford rotation about `A`, and
/// `A_{−π/8}` is the π/8 rotation about `−A`.
///
/// `applyPaddedStandardMCR` inserts an identity of two rotations next to
/// three rotations so that StandardMCR applies (Section III.3 of the paper).

#pragma once

#include "IR/PBCOps.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <array>

namespace mlir::pbc {

/// Returns the sign `σ` of the relation `D = σ·ABC` for the signed axes of
/// four rotations.
///
/// For the signs `s_A`, `s_B`, `s_C`, and `s_D` of the rotations, `σ` is
/// `s_D·s·s_A·s_B·s_C`, where `s` is the sign of `d = s·abc` for the unsigned
/// products.
///
/// \param productSign The sign `s`, as `getMultiProductSign` returns it.
/// \param rotations The rotations `A`, `B`, `C`, and `D`, in any order. Only
///                  their signs count.
[[nodiscard]] Sign getMultiProductRelationSign(Sign productSign,
                                               ArrayRef<PPROp> rotations);

/// The rotations that replace the window of an MCR rewrite.
///
/// The rotations are contiguous in block order: first the Clifford rotation,
/// if there is one, then the four other rotations.
struct MultiProductRewrite {
  /// The four non-Clifford rotations in their new order. For a split, the
  /// rotation in place of the split rotation is its rest, the rotation with
  /// the opposite sign.
  std::array<PPROp, 4> rotations;
  /// The Clifford rotation (`k = 2`) of a split, or null if the rewrite does
  /// not split a rotation.
  PPROp clifford;
};

/// Exchanges the pairs of the window `A, B, C, D` by StandardMCR.
///
/// The parameters have the names of the paper and are in program order. The
/// relation holds if `A` and `B` commute and have different axes, `C`
/// anticommutes with `A` and `B`, and `D = ±ABC` (`getMultiProductSign`).
/// The sign selects the result:
///
/// - `D = −ABC`: the result is `C, D, A, B` (Theorem 1).
/// - `D = +ABC`: the function splits `A` with `A_{π/8} = A_{π/4}·A_{−π/8}`.
///   Then Theorem 1 applies to `−A, B, C, D`, and the result is
///   `A_{π/4}, C, D, A_{−π/8}, B`.
///
/// Both results apply the same unitary as the window, including global
/// phase. The caller can absorb the Clifford rotation of a split, for example
/// with `absorbCliffordRotation`.
///
/// Supported rotations: every rotation has an angle exponent `k ≥ 3`, `A` and
/// `B` have the same exponent, and `C` and `D` have the same exponent. A split
/// also requires `k = 3` for `A`. The rotations must form a window: each
/// rotation directly follows the previous one in block order.
/// `reorderRotations` can make rotations contiguous. The IR must be linear
/// (`qco::verifyLinearity`).
///
/// The new rotations replace the window at its position. They take the qubit
/// values that enter the window, and the uses of the values that leave the
/// window go to their results. Each new rotation has the location of the
/// rotation that it replaces. The Clifford rotation and the rest of a split
/// have the location of `A`. The function computes the Pauli products over
/// the qubits of the window, so the cost does not depend on the function size.
///
/// \param a The first rotation of the first pair.
/// \param b The second rotation of the first pair.
/// \param c The first rotation of the second pair.
/// \param d The second rotation of the second pair.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The new rotations. The function erases @p a, @p b, @p c, and
///          @p d. Failure, with an error on the first rotation in program
///          order that breaks a condition and without a change, if the
///          rotations do not form a window, if a rotation has `k < 3`, if the
///          exponents of a pair differ, if the relation does not hold, or if
///          the function must split `A` and `A` does not have `k = 3`.
[[nodiscard]] FailureOr<MultiProductRewrite>
applyStandardMCR(PPROp a, PPROp b, PPROp c, PPROp d, RewriterBase& rewriter);

/// Exchanges the end rotations of the window `C, A, B, D` by EndpointMCR.
///
/// The parameters have the names of the paper and are in program order. The
/// relation and the conditions are those of `applyStandardMCR`, but the sign
/// rule is the reverse:
///
/// - `D = +ABC`: the result is `D, A, B, C`. Insert `D_φ·D_{−φ}` before `C`.
///   The pairs `−D, C` and `A, B` satisfy the relation and exchange places.
///   Then `D_{−φ}` cancels against the last rotation `D_φ`.
/// - `D = −ABC`: the function splits `C` with `C_{π/8} = C_{π/4}·C_{−π/8}`,
///   and the first case applies to `−C, A, B, D`. The result is
///   `C_{π/4}, D, A, B, C_{−π/8}`.
///
/// Supported rotations, the window, the results, and the failures are as for
/// `applyStandardMCR`, with `C` as the split rotation.
///
/// \param c The first rotation of the second pair.
/// \param a The first rotation of the first pair.
/// \param b The second rotation of the first pair.
/// \param d The second rotation of the second pair.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The new rotations. The function erases @p c, @p a, @p b, and
///          @p d. Failure, with an error on the first rotation in program
///          order that breaks a condition and without a change, if the
///          rotations do not form a window, if a rotation has `k < 3`, if the
///          exponents of a pair differ, if the relation does not hold, or if
///          the function must split `C` and `C` does not have `k = 3`.
[[nodiscard]] FailureOr<MultiProductRewrite>
applyEndpointMCR(PPROp c, PPROp a, PPROp b, PPROp d, RewriterBase& rewriter);

/// The rotations that replace the window of `applyPaddedStandardMCR`.
struct PaddedMultiProductRewrite {
  /// The five rotations in their new order, contiguous in block order. They
  /// are `Y, P, Q, X, S` if the pad goes before the window, and
  /// `S, X, P, Q, Y` if it goes after the window.
  std::array<PPROp, 5> rotations;
};

/// Inserts the identity `Y·X` next to the window `S, P, Q` or `P, Q, S` and
/// exchanges two pairs by StandardMCR, without a split.
///
/// Section III.3 of the paper pads a program with the identity
/// `(ABC)_φ·(ABC)_{−φ}` to create a StandardMCR window from three rotations.
/// Here, `S` is one rotation, and `P`, `Q` are a pair: `P` and `Q` commute and
/// have different axes, and `S` anticommutes with both. Then `M = SPQ` is a
/// Pauli product with sign ±1, `M` commutes with `S`, and `M` anticommutes
/// with `P` and `Q`. The pad `X` is the rotation about `σ·M` with the angle
/// of `S`, and the compensation `Y` is the rotation about `−σ·M`, so
/// `Y·X = I`. The function chooses `σ` such that StandardMCR exchanges the
/// pairs directly (`getMultiProductAxis`):
///
/// - `S` first: the window becomes `Y, X, S, P, Q`. StandardMCR on
///   `X, S, P, Q` gives `Y, P, Q, X, S`.
/// - `S` last: the window becomes `P, Q, S, X, Y`. StandardMCR on
///   `P, Q, S, X` gives `S, X, P, Q, Y`.
///
/// The function finds the position of `S` from the products: the first
/// rotation anticommutes with the two others, or the last one does. Both
/// cannot be true for a valid window, because `P` and `Q` commute. The result
/// applies the same unitary as the window, including global phase. It has two
/// non-Clifford rotations more than the window. A caller pays for them with
/// merges, see `MCRMerge.h`.
///
/// Supported rotations: every rotation has an angle exponent `k ≥ 3`, and `P`
/// and `Q` have the same exponent. The pad and the compensation get the
/// exponent of `S`. The rotations must form a window as for
/// `applyStandardMCR`, and the IR must be linear (`qco::verifyLinearity`).
///
/// The new rotations replace the window at its position, as for
/// `applyStandardMCR`. The pad and the compensation act on the qubits of the
/// window on which `M` has a letter other than I. Each new rotation has the
/// location of the rotation that it replaces, and the pad and the
/// compensation have the location of `S`.
///
/// \param first The first rotation of the window.
/// \param second The second rotation of the window.
/// \param third The third rotation of the window.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The new rotations. The function erases @p first, @p second, and
///          @p third. Failure, with an error on the first rotation in program
///          order that breaks a condition and without a change, if the
///          rotations do not form a window, if a rotation has `k < 3`, if
///          neither the first nor the last rotation anticommutes with the two
///          others, if the exponents of `P` and `Q` differ, or if `P` and `Q`
///          have the same axis or anticommute.
[[nodiscard]] FailureOr<PaddedMultiProductRewrite>
applyPaddedStandardMCR(PPROp first, PPROp second, PPROp third,
                       RewriterBase& rewriter);

} // namespace mlir::pbc
