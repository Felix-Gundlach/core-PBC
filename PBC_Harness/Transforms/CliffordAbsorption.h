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
/// `Transforms/Passes.td` defines the rewrite, also through `pbc.layer`. Each
/// seed must be a Pauli or Clifford rotation (`k ≤ 2`) directly in the body of
/// a `func.func` or of a `pbc.layer` there, and the IR must be linear
/// (`qco::verifyLinearity`). A seed in a layer body must commute with every
/// later member of its layer, as the Clifford rotation of a merge does.
/// Otherwise the layer can stop commuting, which `pbc::verifyLayers` reports.
///
/// \returns Failure, after a partial rewrite, if a Pauli or Clifford rotation
///          remains in a function that contained a seed, also in a layer
///          body, with an error on each such rotation and a note at its first
///          blocking user.
[[nodiscard]] LogicalResult absorbCliffordRotations(ArrayRef<PPROp> seeds);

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
