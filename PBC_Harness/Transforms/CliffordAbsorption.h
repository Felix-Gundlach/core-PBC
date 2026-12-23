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

#include "IR/PBCOps.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::pbc {

/// Moves the Clifford rotation @p rotation one step toward the end of its
/// qubits, or removes it.
///
/// The description of `pbc-absorb-clifford-rotations` in
/// `Transforms/Passes.td` defines the rewrite, also through `pbc.layer`. One
/// step does the first of these actions that applies:
///
/// 1. It drops the qubits with the letter `I`, and removes the rotation if
///    all its letters are `I`.
/// 2. It removes the rotation if all its qubits end.
/// 3. It moves the rotation out of its layer if all its results go to
///    `pbc.yield`.
/// 4. It moves the rotation into the next `pbc.layer`, or past the next
///    Pauli product measurement or non-Clifford rotation, together with the
///    operations that depend on the rotation.
///
/// Every action replaces @p rotation, so its handle is not valid after a
/// successful step. A step replaces another operation only to add or remove
/// qubits: the operation that the rotation passes, if it gains a qubit, and
/// the layer that the rotation enters or leaves, if its wires change. The body
/// of the layer moves without a copy. All other operations keep their handles
/// and discardable attributes, also if their product changes. A Clifford
/// rotation never moves past another one: a later Clifford rotation on one of
/// its qubits blocks it.
///
/// The IR must be linear (`qco::verifyLinearity`). A rotation in a layer body
/// must commute with every later member of its layer, as the Clifford
/// rotation of a merge does. Otherwise the layer can stop commuting, which
/// `pbc::verifyLayers` reports.
///
/// \param rotation A Pauli or Clifford rotation (`k ≤ 2`).
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The rotation that continues, or null if the step removed the
///          rotation. Failure, without a change and without a diagnostic, if
///          @p rotation is not a Pauli or Clifford rotation directly in the
///          body of a `func.func` or of a `pbc.layer` there, or if an
///          operation blocks it.
[[nodiscard]] FailureOr<PPROp> advanceCliffordRotation(PPROp rotation,
                                                       RewriterBase& rewriter);

/// Moves the Clifford rotation @p rotation to the end of its qubits and
/// removes it.
///
/// The result is that of repeated `advanceCliffordRotation` steps, but the
/// function does not create the rotation again at each step. Each step moves
/// the rotation later in program order or removes it, so the function ends.
/// Absorb a later Clifford rotation on a shared qubit first, because it blocks
/// @p rotation.
///
/// Passing an operation costs time linear in the number of qubits of the
/// rotation and of the operation. The function creates a layer again only if
/// its wires change, or if the first step adds wires that later turn out to be
/// unused.
///
/// \param rotation A Pauli or Clifford rotation (`k ≤ 2`) directly in the
///                 body of a `func.func` or of a `pbc.layer` there.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure if @p rotation is not such a rotation, with an error on
///          it and no change. Failure if an operation blocks the rotation,
///          with an error on the rotation and a note at its first blocking
///          user if there is one. The rotation then stays where it is
///          blocked, and the earlier steps stay applied.
[[nodiscard]] LogicalResult absorbCliffordRotation(PPROp rotation,
                                                   RewriterBase& rewriter);

/// Moves the Clifford rotations @p seeds to the end of their qubits and
/// removes them, as `pbc-absorb-clifford-rotations` does.
///
/// Sorts the seeds of each function into program order: by the position in
/// the function body of the seed or of its layer, then by the position in
/// the layer body. Then calls `absorbCliffordRotation` from the last seed to
/// the first, so that a later seed never blocks an earlier one. The result
/// does not depend on the order of @p seeds. After a seed that cannot be
/// absorbed, the function continues with the next seed.
///
/// The conditions of `advanceCliffordRotation` apply to each seed.
///
/// \param seeds Pauli or Clifford rotations (`k ≤ 2`), each directly in the
///              body of a `func.func` or of a `pbc.layer` there.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure, after a partial rewrite, if a seed remains, with the
///          diagnostics of `absorbCliffordRotation` for each seed that
///          remains.
[[nodiscard]] LogicalResult absorbCliffordRotations(ArrayRef<PPROp> seeds,
                                                    RewriterBase& rewriter);

/// Adds the pattern that does one `advanceCliffordRotation` step to
/// @p patterns.
///
/// The pattern matches a `pbc.ppr` for which the step succeeds. Use it to
/// absorb Clifford rotations in a pass that applies its own patterns. The
/// greedy pattern driver adds new operations to its worklist only in its
/// scope. By default, `applyOpPatternsGreedily` sets the scope to the closest
/// region that contains all its operations. If that region is a layer body,
/// set the scope to the function body (`GreedyRewriteConfig::setScope`), or a
/// rotation that leaves the layer stops there.
void populateAbsorbCliffordRotationPatterns(RewritePatternSet& patterns);

/// Returns true if @p qubit reaches the end of its qubit through Pauli product
/// measurements, non-Clifford rotations, and layers only.
///
/// A Clifford rotation whose results all have this property moves past these
/// operations and is removed. The end is the rule of
/// `pbc-absorb-clifford-rotations`: `qco.sink`, `qco.reset`, or a
/// `qtensor.insert` into a register that the program deallocates without
/// extracting that slot again. A value in a layer body continues at the layer
/// result of the same index after `pbc.yield`, so a caller can ask before it
/// creates a Clifford rotation in a layer. Every other user must be in the
/// block of the value that it uses. Absorption can still be blocked when the
/// operations that must move with the rotation cannot be reordered.
[[nodiscard]] bool reachesQubitEnd(Value qubit);

} // namespace mlir::pbc
