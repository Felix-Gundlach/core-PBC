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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::pbc {

/// Check that every function under @p root is in PBC normal form.
///
/// PBC normal form is the result of Litinski's Clifford elimination: a
/// sequence of non-Clifford rotations followed by measurements of pairwise
/// commuting Pauli products. Each function body must satisfy all of these
/// rules:
///
/// 1. It has one block. The block contains only `pbc.ppr`, `pbc.layer`,
///    `pbc.ppm`, `qco.gphase`, qubit allocation (`qco.alloc`, `qco.static`),
///    `qco.sink`, `qtensor` operations, `func.return`, and classical
///    operations without quantum operands, quantum results, or regions. Calls,
///    QCO gates, `qco.measure`, `qco.reset`, and other region operations such
///    as `qco.ctrl`, `qco.if`, and `scf.for` are not allowed.
/// 2. Every `pbc.ppr`, also every member of a `pbc.layer`, has an angle
///    exponent `k ≥ 3`. Pauli and Clifford rotations (`k ≤ 2`) must be
///    absorbed into the measurements.
/// 3. No `pbc.ppr` or `pbc.layer` follows a `pbc.ppm` in block order.
/// 4. The measured products commute in pairs. Two products commute exactly
///    when the number of shared wires on which their letters differ and
///    neither letter is `I` is even.
///
/// `pbc::WireNumbering` in `Analysis/Wires.h` defines the wires: scalar qubit
/// roots and register slots at constant indices, continued through the
/// operations and through `pbc.layer`. A `qtensor.extract` at a dynamic index
/// fails, because the check cannot prove that two slots are distinct.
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

/// Check that every function under @p root is in layered normal form.
///
/// Layered normal form is the contract between the passes that work on the
/// layers of a function: `pbc-group-layers` produces it, and the layer
/// optimizations change the layers in place and keep it. A function body is in
/// layered normal form if:
///
/// 1. it is in PBC normal form (`verifyNormalForm`);
/// 2. every `pbc.ppr` is a member of a `pbc.layer` directly in the body;
/// 3. no operation lies between two `pbc.layer` operations in block order;
/// 4. the members of each layer are non-Clifford rotations that commute in
///    pairs (`pbc::verifyLayers`).
///
/// The layers need not be the fewest layers of the rotations, which
/// `pbc::computeRotationLayering` computes. Because no other operation lies
/// between two layers, inlining the layers makes all rotations contiguous,
/// and a pass can split a layer and move rotations between neighbouring
/// layers without moving other operations.
///
/// Reports the first violation as a diagnostic and does not change the IR:
/// the diagnostics of `verifyNormalForm`, an error on the first rotation
/// outside a layer or on the first operation between two layers, or the
/// diagnostics of `pbc::verifyLayers`. The cost is that of `verifyNormalForm`
/// plus `O(m² · w/64)` for each layer with `m` members on `w` qubits.
///
/// \param root Operation whose nested functions are checked, usually a module
///             or a function.
/// \returns Success if every function is in layered normal form.
[[nodiscard]] LogicalResult verifyLayeredNormalForm(Operation* root);

/// The `pbc.layer` operations directly in a function body, as
/// `scanBodyLayers` finds them.
struct BodyLayers {
  /// The layers in block order, up to the first violation.
  SmallVector<LayerOp> layers;
  /// The first operation that breaks rule 2 or 3 of layered normal form
  /// (`verifyLayeredNormalForm`): a `pbc.ppr` directly in the body, or an
  /// operation between two layers. Null if there is none.
  Operation* violation = nullptr;
  /// The layer after `violation` if it lies between two layers, else null.
  LayerOp nextLayer;
};

/// Scans the body of @p func in block order for its layers and for the first
/// violation of rules 2 and 3 of layered normal form.
///
/// The scan stops at the first `pbc.ppr` directly in the body, or at the
/// first layer that does not directly follow the previous layer. It does not
/// check the members of the layers or any other rule, and it does not report
/// a diagnostic. The cost is linear in the number of operations of the body.
///
/// \param func A function with one block, or a declaration, which has no
///             layers.
[[nodiscard]] BodyLayers scanBodyLayers(func::FuncOp func);

} // namespace mlir::pbc
