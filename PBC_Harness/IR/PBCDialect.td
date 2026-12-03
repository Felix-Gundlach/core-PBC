// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_IR_PBCDIALECT_TD
#define PBC_HARNESS_IR_PBCDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/EnumAttr.td"

def PBCDialect : Dialect {
  let name = "pbc";
  let cppNamespace = "::mlir::pbc";
  let dependentDialects = ["::mlir::qco::QCODialect"];
  let useDefaultAttributePrinterParser = 1;

  let summary = "Pauli-based computation on QCO qubits";
  let description = [{
    The PBC dialect represents a quantum program as a sequence of Pauli product
    rotations and Pauli product measurements, in the form that Litinski uses in
    "A Game of Surface Codes" (arXiv:1808.02892, Quantum 3, 128, 2019).
    `pbc.layer` groups pairwise commuting non-Clifford rotations into one
    layer, which can execute at the same time.

    A Pauli product `P` is a tensor product of the single-qubit Pauli
    operators I, X, Y, and Z on distinct qubits, where I is the identity. The
    rotation `P_φ = exp(-iPφ)` uses Litinski's angle
    convention. On one qubit, `P_φ` is the standard rotation `R_P(2φ)`. The
    dialect supports the angles `φ = ±π/2^k` for integers `1 ≤ k ≤ 63`.
    The exponent `k` is also the level of `P_{π/2^k}` in the Clifford
    hierarchy: `k = 1` is a Pauli operator, `k = 2` is a Clifford operator, and
    `k ≥ 3` is a non-Clifford operator.

    The operations consume and produce `!qco.qubit` values with QCO's linear
    semantics: each qubit value has exactly one use, and result `i` continues
    operand `i`. QCO allocation, measurement, functions, and QTensor registers
    therefore apply to PBC programs, and one function can mix QCO and PBC
    operations.

    Rotations are exact, including global phase. For example, the T gate is
    `e^{iπ/8}·Z_{π/8}`. A PBC program records its global phase in `qco.gphase`
    operations, so the QCO simulator can compare it exactly with a QCO circuit.

    A rotation inside `qco.ctrl`, `qco.inv`, `qco.pow`, or a unitary function
    verifies and has a well-defined meaning, but PBC transformations do not
    support controlled operations.
  }];
}

def PBC_Pauli
    : I32EnumAttr<"Pauli", "Pauli operator on one qubit",
                  [I32EnumAttrCase<"I", 0>, I32EnumAttrCase<"X", 1>,
                   I32EnumAttrCase<"Y", 2>, I32EnumAttrCase<"Z", 3>]> {
  let cppNamespace = "::mlir::pbc";
  let genSpecializedAttr = 0;
}

def PBC_Sign : I32EnumAttr<"Sign", "Sign of a Pauli product",
                           [I32EnumAttrCase<"Plus", 0, "plus">,
                            I32EnumAttrCase<"Minus", 1, "minus">]> {
  let cppNamespace = "::mlir::pbc";
  let genSpecializedAttr = 0;
}

def PBC_PauliAttr : EnumAttr<PBCDialect, PBC_Pauli, "pauli"> {
  let summary = "Pauli operator I, X, Y, or Z on one qubit";
  let description = [{
    A letter of a Pauli product. `I` is the identity. An operation acts as the
    identity on a qubit with the letter `I`, but the qubit stays an operand:
    the operation still returns it and stays ordered with the other operations
    on that qubit. Removing such a qubit from an operation gives the same
    operator without this order.

    The identity lets a measurement keep its qubits when its product acts as
    the identity on some or all of them. A measurement of `+I` or `-I` has a
    fixed outcome, but later operations can still use that outcome.

    Example: `#pbc.pauli<I>`
  }];
  let assemblyFormat = "`<` $value `>`";
}

def PBC_SignAttr : EnumAttr<PBCDialect, PBC_Sign, "sign"> {
  let summary = "Sign +1 or -1 of a Pauli product";
  let description = [{
    The case value `v` encodes the factor `(-1)^v`, so the product of two signs
    is the exclusive or of their values.

    Example: `#pbc.sign<minus>`
  }];
  let assemblyFormat = "`<` $value `>`";
}

#endif // PBC_HARNESS_IR_PBCDIALECT_TD
