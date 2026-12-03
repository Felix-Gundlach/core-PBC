// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_TRANSFORMS_PASSES_TD
#define PBC_HARNESS_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def AbsorbCliffordRotations
    : Pass<"pbc-absorb-clifford-rotations", "mlir::ModuleOp"> {
  let summary = "Move Clifford rotations to the end of their qubits and "
                "remove them";
  let description = [{
    Moves every Pauli or Clifford rotation, that is every `pbc.ppr` with an
    angle exponent `k ≤ 2`, past the later Pauli product measurements and
    non-Clifford rotations on its qubits, and removes it where all its qubits
    end. This is the Clifford elimination of Litinski's "A Game of Surface
    Codes" (arXiv:1808.02892, Sec. 1). For a Clifford+T program the result
    contains only `pbc.ppr` with `k ≥ 3` and `pbc.ppm`, among the quantum
    operations of the input.

    The pass keeps the measurement outcomes and their joint probabilities. It
    does not keep the final state or the unitary: a removed rotation changes
    qubits that the program discards.

    Let `U = P_{sπ/2^k}` be the Clifford rotation and `Q = s'·P'` the signed
    product of the next operation. `U` followed by an operation on `Q` equals
    an operation on `U†QU` followed by `U`, where

    | `U`                 | `P`, `P'` commute | `P`, `P'` anticommute |
    | ------------------- | ----------------- | --------------------- |
    | `P_{sπ/4}`, `k = 2` | `Q`               | `i·s·P·Q`             |
    | `P_{sπ/2}`, `k = 1` | `Q`               | `−Q`                  |

    A measurement of `Q` becomes a measurement of `U†QU` with the same
    outcome, and a rotation `Q_θ` becomes `(U†QU)_θ`. Conjugation creates no
    global phase, so `qco.gphase` operations stay unchanged.

    The pass handles the Clifford rotations from the last to the first. The
    next operation of a rotation is the first operation in block order that
    uses one of its qubit results, is in the same block, and is a `pbc.ppm` or
    a `pbc.ppr` with `k ≥ 3`. The changed operation acts on its old qubits in
    operand order, also where its new letter is `I`. For `i·s·P·Q`, it also
    acts on the other qubits of the rotation, after its old qubits. The
    rotation then follows it. Operations between the rotation and the next
    operation that depend on the rotation move after the rotation, in their
    order. A Clifford rotation never moves past another one.

    Before a rotation moves, it drops its qubits with the letter `I`. A Pauli
    or Clifford rotation whose letters are all `I` is a global phase, and the
    pass removes it.

    A qubit ends where its value is used by `qco.sink`, by `qco.reset`, or by
    a `qtensor.insert` at a constant index whose register reaches
    `qtensor.dealloc` through inserts and extracts at other constant indices
    only. The user must be in the block of the rotation. Function results,
    calls, region operations, and dynamic indices do not end a qubit. The pass
    removes a rotation when all its qubits end.

    The pass requires verified IR, runs `qco::verifyLinearity` first, and
    fails if the check fails. It fails with a diagnostic and does not change
    the IR if a Pauli or Clifford rotation is not directly in the body of a
    `func.func`, for example in a `qco.if` branch or a `qco.ctrl` body.

    A rotation stays when an operation that the pass cannot move it past
    blocks it, for example a QCO gate, a call, a region operation, a function
    result, or a register slot that the program extracts again. A rotation
    also stays when moving it would reorder operations with memory effects,
    such as `qco.sink` and `cbit.store`. The pass then reports an error on
    each Pauli or Clifford rotation that remains, with a note at the first
    blocking user if there is one, and fails. In this case the IR is partially
    transformed.
  }];

  let dependentDialects = ["mlir::pbc::PBCDialect"];
}

#endif // PBC_HARNESS_TRANSFORMS_PASSES_TD
