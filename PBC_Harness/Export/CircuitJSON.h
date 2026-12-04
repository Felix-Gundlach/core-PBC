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

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::pbc {

/// Writes the entry function of a PBC program as a circuit in JSON.
///
/// The output is version 1 of the harness format `pbc-harness-circuit`, which
/// `PBC_Harness/pbc_to_qiskit.py` reads into a Qiskit circuit. It is one JSON
/// object with these members:
///
/// - `format`: the string `"pbc-harness-circuit"`.
/// - `version`: the integer `1`.
/// - `stage`: the string @p stage.
/// - `qubit_registers`, `clbit_registers`: arrays of `{"name": <string>,
///   "size": <integer>}` in order of allocation.
/// - `global_phase`: the sum of the angles of all `qco.gphase` operations, in
///   radians. A global phase commutes with every operation, so the format does
///   not record its position.
/// - `operations`: the operations in program order. Each one is an object with
///   the member `kind`:
///   - `"ppr"`: a `pbc.ppr` with the members `paulis`, `qubits`, `sign`, and
///     `angle_exponent`. The rotation is `exp(-iPφ)` with
///     `φ = sign·π/2^angle_exponent`.
///   - `"ppm"`: a `pbc.ppm` with the members `paulis`, `qubits`, `sign`, and
///     `clbit`. It measures `sign·P` and writes the outcome to `clbit`; the
///     outcome 0 means the eigenvalue +1.
///   - `"layer"`: a `pbc.layer` with the member `operations`, which holds the
///     member rotations as `"ppr"` entries in body order.
///
/// `paulis` is a string of the letters `I`, `X`, `Y`, and `Z`, in the order of
/// the operation: letter `i` acts on `qubits[i]`. `sign` is `1` or `-1`. A
/// qubit or a classical bit is a pair `[<register name>, <index>]`.
///
/// Supported input: the function with the attribute `mqt.entry_point`. It has
/// no arguments, and its body contains only these operations:
///
/// - `pbc.ppr`, `pbc.layer`, and `pbc.ppm`. The outcome of a `pbc.ppm` has
///   exactly one use, a `cbit.store`, and the product has a letter other than
///   `I`.
/// - `qtensor.alloc` with a static size, `qco.alloc`, and `cbit.alloc`. Each
///   one gives a register. A register takes the name in its
///   `mqt.register_name` attribute; otherwise it gets the first name `q<i>`
///   or `c<i>`, for `i = 0, 1, ...`, that no register of that kind uses.
/// - `qtensor.extract` and `qtensor.insert` at constant indices,
///   `qtensor.dealloc`, `qco.sink`, `qco.gphase` with a constant angle,
///   `cbit.store` of a `pbc.ppm` outcome at a constant index,
///   `arith.constant`, and `func.return`.
///
/// Each qubit is the register slot at which its wire starts, as
/// `WireNumbering` finds it. The function does not change @p moduleOp.
///
/// \param moduleOp The module that contains the entry function.
/// \param stage The name of the harness stage, written to `stage`.
/// \param os The stream that receives the JSON text.
/// \returns Failure, with one diagnostic, at the first unsupported operation
///          or if the module has no entry function. Then the function writes
///          nothing to @p os.
[[nodiscard]] LogicalResult
exportCircuitJSON(ModuleOp moduleOp, StringRef stage, llvm::raw_ostream& os);

} // namespace mlir::pbc
