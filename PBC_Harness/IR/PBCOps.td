// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_IR_PBCOPS_TD
#define PBC_HARNESS_IR_PBCOPS_TD

include "IR/PBCDialect.td"

include "mqt/Dialect/QCO/IR/QCOInterfaces.td"
include "mqt/Dialect/QCO/IR/QCOTypes.td"

include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Attribute constraints
//===----------------------------------------------------------------------===//

def PBC_PauliProductAttr
    : ConfinedAttr<
          TypedArrayAttrBase<PBC_PauliAttr, "array of Pauli operators">,
          [ArrayMinCount<1>]>;

def PBC_AngleExponentAttr
    : ConfinedAttr<I64Attr, [IntMinValue<1>, IntMaxValue<63>]>;

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

class PBCOp<string mnemonic, list<Trait> traits = []>
    : Op<PBCDialect, mnemonic, traits>;

// Accessors for `WireOpInterface`. Operand `i` and result `i` are one wire.
defvar PBC_WireAccessors = [{
  Value getInputQubit(size_t i) { return getQubitsIn()[i]; }
  OperandRange getInputQubits() { return getQubitsIn(); }
  Value getOutputQubit(size_t i) { return getQubitsOut()[i]; }
  ResultRange getOutputQubits() { return getQubitsOut(); }
  Value getInputForOutput(Value output) {
    for (auto [in, out] : llvm::zip_equal(getQubitsIn(), getQubitsOut())) {
      if (out == output) {
        return in;
      }
    }
    llvm::reportFatalUsageError(
        "Given qubit is not an output of the operation");
  }
  Value getOutputForInput(Value input) {
    for (auto [in, out] : llvm::zip_equal(getQubitsIn(), getQubitsOut())) {
      if (in == input) {
        return out;
      }
    }
    llvm::reportFatalUsageError("Given qubit is not an input of the operation");
  }
}];

def PPROp
    : PBCOp<
          "ppr", [UnitaryOpInterface, Pure,
                  RangedTypesMatchWith<"input and output qubit types match",
                                       "qubits_in", "qubits_out", "$_self">]> {
  let summary = "Apply a Pauli product rotation";
  let description = [{
    Applies the rotation `P_φ = exp(−iPφ) = cos φ · I − i·sin φ · P` with the
    angle `φ = s·π/2^k`, as Litinski defines it in "A Game of Surface Codes"
    (arXiv:1808.02892, Sec. 1). Letter `i` of the Pauli product `P` acts on
    operand `i`, and result `i` continues operand `i`. The product needs at
    least one letter and has one letter for each operand.

    The custom syntax prints the product as a string of the letters I, X, Y,
    and Z, and the angle as `pi_N` with the denominator `N = 2^k`. A minus sign
    before the angle sets the sign `s = −1`. Because `(−P)_φ = P_{−φ}`, the
    sign can also be read as the sign of the product.

    The rotation is exact, including global phase. For example, the T gate is
    `e^{iπ/8}·Z_{π/8}`, and S is `e^{iπ/4}·Z_{π/4}`. For `k = 1`, the two
    signs differ only by a global phase, because `P_{−π/2} = −P_{π/2}`. A
    rotation whose letters are all `I` is the global phase `e^{−iφ}`.

    The unitary matrix has `4^n` entries for `n` operands. Use it only for
    rotations on few qubits.

    Example:
    ```mlir
    %a1, %b1 = pbc.ppr XZ -pi_8 %a0, %b0 : !qco.qubit, !qco.qubit
    %c1 = pbc.ppr Z pi_1024 %c0 : !qco.qubit
    ```
  }];

  let arguments = (ins Arg<Variadic<QubitType>, "the qubits">:$qubits_in,
      PBC_PauliProductAttr:$paulis, PBC_SignAttr:$sign,
      PBC_AngleExponentAttr:$angle_exponent);
  let results = (outs Variadic<QubitType>:$qubits_out);
  let assemblyFormat = [{
    custom<PauliProduct>($paulis) custom<Sign>($sign) ``
    custom<AngleExponent>($angle_exponent) $qubits_in attr-dict `:`
    type($qubits_in)
  }];

  let extraClassDeclaration = PBC_WireAccessors#[{
    size_t getNumQubits() { return getNumTargets(); }
    size_t getNumTargets() { return getQubitsIn().size(); }
    static size_t getNumControls() { return 0; }
    Value getInputTarget(size_t i) { return getQubitsIn()[i]; }
    OperandRange getInputTargets() { return getQubitsIn(); }
    Value getOutputTarget(size_t i) { return getQubitsOut()[i]; }
    ResultRange getOutputTargets() { return getQubitsOut(); }
    static Value getInputControl(size_t /*i*/) {
      llvm::reportFatalUsageError("PPROp cannot be controlled");
    }
    static OperandRange getInputControls() { return {nullptr, 0}; }
    static Value getOutputControl(size_t /*i*/) {
      llvm::reportFatalUsageError("PPROp cannot be controlled");
    }
    static ResultRange getOutputControls() { return {nullptr, 0}; }
    static size_t getNumParams() { return 0; }
    static Value getParameter(size_t /*i*/) {
      llvm::reportFatalUsageError("PPROp has no parameters");
    }
    static OperandRange getParameters() { return {nullptr, 0}; }
    [[nodiscard]] static StringRef getBaseSymbol() { return "ppr"; }
    [[nodiscard]] static bool hasCompileTimeKnownUnitaryMatrix() {
      return true;
    }

    /// Returns the signed angle `s·π/2^k` in radians.
    [[nodiscard]] double getAngle();
    /// Returns true if the rotation is a Pauli operator up to phase (`k = 1`).
    [[nodiscard]] bool isPauli() { return getAngleExponent() == 1; }
    /// Returns true if the rotation is a Clifford operator (`k ≤ 2`).
    [[nodiscard]] bool isClifford() { return getAngleExponent() <= 2; }
    /// Returns the matrix `cos φ · I − i·sin φ · P`.
    ///
    /// Operand 0 labels the most significant basis bit, as in QCO.
    [[nodiscard]] ::mlir::qco::DynamicMatrix getUnitaryMatrix();
  }];

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
      "ArrayRef<Pauli>":$paulis, "Sign":$sign, "uint64_t":$angleExponent)>];

  let hasVerifier = 1;
}

def PPMOp
    : PBCOp<"ppm",
            [WireOpInterface, Pure,
             DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
             RangedTypesMatchWith<"input and output qubit types match",
                                  "qubits_in", "qubits_out", "$_self">]> {
  let summary = "Measure a Pauli product";
  let description = [{
    Measures the eigenvalue +1 or −1 of the signed Pauli product `s·P`.
    Letter `i` of `P` acts on operand `i`, and result `i` continues operand
    `i`. The product needs at least one letter and has one letter for each
    operand. The last result is the outcome: 0 means eigenvalue +1, and 1
    means eigenvalue −1. If every letter is `I`, the outcome is fixed: 0 for
    `s = +1` and 1 for `s = −1`.

    The custom syntax prints the product as a string of the letters I, X, Y,
    and Z. A minus sign before the product sets `s = −1`.

    Example:
    ```mlir
    %a1, %b1, %m = pbc.ppm -ZZ %a0, %b0 : !qco.qubit, !qco.qubit
    %c1, %d1, %n = pbc.ppm XI %c0, %d0 : !qco.qubit, !qco.qubit
    ```
  }];

  let arguments = (ins Arg<Variadic<QubitType>, "the qubits">:$qubits_in,
      PBC_PauliProductAttr:$paulis, PBC_SignAttr:$sign);
  let results = (outs Variadic<QubitType>:$qubits_out, I1:$result);
  let assemblyFormat = [{
    custom<Sign>($sign) `` custom<PauliProduct>($paulis) $qubits_in attr-dict
    `:` type($qubits_in)
  }];

  let extraClassDeclaration = PBC_WireAccessors;

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
      "ArrayRef<Pauli>":$paulis, "Sign":$sign)>];

  let hasVerifier = 1;
}

#endif // PBC_HARNESS_IR_PBCOPS_TD
