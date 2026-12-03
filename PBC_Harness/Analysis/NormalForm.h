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

#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::pbc {

/// Check that every function under @p root is in PBC normal form.
///
/// PBC normal form is the result of Litinski's Clifford elimination: a
/// sequence of non-Clifford rotations followed by measurements of pairwise
/// commuting Pauli products. Each function body must satisfy all of these
/// rules:
///
/// 1. It has one block. The block contains only `pbc.ppr`, `pbc.ppm`,
///    `qco.gphase`, qubit allocation (`qco.alloc`, `qco.static`), `qco.sink`,
///    `qtensor` operations, `func.return`, and classical operations without
///    quantum operands, quantum results, or regions. Calls, QCO gates,
///    `qco.measure`, `qco.reset`, and region operations such as `qco.ctrl`,
///    `qco.if`, and `scf.for` are not allowed.
/// 2. Every `pbc.ppr` has an angle exponent `k ≥ 3`. Pauli and Clifford
///    rotations (`k ≤ 2`) must be absorbed into the measurements.
/// 3. No `pbc.ppr` follows a `pbc.ppm` in block order.
/// 4. The measured products commute in pairs. Two products commute exactly
///    when the number of shared wires on which their letters differ and
///    neither letter is `I` is even.
///
/// A wire is a scalar qubit root (an allocation, a static qubit, or a block
/// argument), or a register root together with a constant slot index. A
/// `qtensor.extract` at a dynamic index fails, because the check cannot prove
/// that two slots are distinct.
///
/// Requires IR that passes MLIR verification. Runs `qco::verifyLinearity`
/// first. Reports the first violation as a diagnostic on the offending
/// operation and does not change the IR. The cost is linear in the number of
/// operations, plus the sum over wires of the squared number of measurements
/// on that wire.
///
/// \param root Operation whose nested functions are checked, usually a module.
/// \returns Success if every function is in normal form.
[[nodiscard]] LogicalResult verifyNormalForm(Operation* root);

} // namespace mlir::pbc
