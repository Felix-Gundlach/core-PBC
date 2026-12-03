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

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::pbc {

/// Moves the Clifford rotations @p seeds to the end of their qubits and
/// removes them, as `pbc-absorb-clifford-rotations` does.
///
/// The description of `pbc-absorb-clifford-rotations` in
/// `Transforms/Passes.td` defines the rewrite. Each seed must be a Pauli or
/// Clifford rotation (`k ≤ 2`) directly in the body of a `func.func`, and the
/// IR must be linear (`qco::verifyLinearity`).
///
/// \returns Failure, before any change, if a function that contains a seed
///          also contains a `pbc.layer`, with an error on the layer. Failure,
///          after a partial rewrite, if a Pauli or Clifford rotation remains
///          in a function that contained a seed, with an error on each such
///          rotation and a note at its first blocking user.
[[nodiscard]] LogicalResult absorbCliffordRotations(ArrayRef<PPROp> seeds);

/// Returns true if @p qubit reaches the end of its qubit through Pauli product
/// measurements and non-Clifford rotations only.
///
/// A Clifford rotation whose results all have this property moves past these
/// operations and is removed. The end is the rule of
/// `pbc-absorb-clifford-rotations`: `qco.sink`, `qco.reset`, or a
/// `qtensor.insert` into a register that the program deallocates without
/// extracting that slot again. Every user must be in the block that defines
/// @p qubit. Absorption can still be blocked when the operations that must
/// move with the rotation cannot be reordered.
[[nodiscard]] bool reachesQubitEnd(Value qubit);

} // namespace mlir::pbc
