// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_CONVERSION_PBCTOQCO_TD
#define PBC_HARNESS_CONVERSION_PBCTOQCO_TD

include "mlir/Pass/PassBase.td"

def PBCToQCO : Pass<"pbc-to-qco", "mlir::ModuleOp"> {
  let summary = "Lower Pauli product rotations and measurements to QCO gates";
  let description = [{
    Replaces each `pbc.ppr` and `pbc.ppm` with QCO gates and a `qco.measure`,
    so that a PBC program becomes an ordinary gate circuit. Together with
    `qco-to-qc` and the OpenQASM 3 export, this lets tools that share no code
    with the PBC passes, such as Qiskit, check each PBC stage. The pass is the
    reverse direction of `qco-to-pbc`.

    Let `S` be the operands whose letter is not `I`, and `t` the last operand
    in `S`. A Clifford `V` maps the product `P` to `Z` on `t`
    (`V P V† = Z_t`), so `P_φ = V† · (Z_t)_φ · V`. The rewrite of a rotation
    emits, in this order:

    1. a basis change on each operand in `S`, in operand order: nothing for
       `Z`, `qco.h` for `X`, and `qco.sdg` then `qco.h` for `Y`;
    2. a CNOT (`qco.ctrl` with one control and `qco.x` in its body) from each
       other operand in `S`, in operand order, onto `t`;
    3. the center gate on `t`;
    4. the CNOTs of step 2 in reverse order;
    5. the inverse basis changes in reverse operand order: `qco.h` for `X`,
       and `qco.h` then `qco.s` for `Y`.

    The center gate applies `(Z)_φ = e^{−iφ} · p(2φ)` with `φ = s·π/2^k`,
    where `p(θ) = diag(1, e^{iθ})`. For `k ≤ 3`, `p(2φ)` is a Clifford+T
    gate, so the rewrite emits that gate and `qco.gphase(−φ)`:

    | `k` | `s = +1`     | `s = −1`     | `qco.gphase` angle |
    | --- | ------------ | ------------ | ------------------ |
    | 1   | `qco.z`      | `qco.z`      | `−s·π/2`           |
    | 2   | `qco.s`      | `qco.sdg`    | `−s·π/4`           |
    | 3   | `qco.t`      | `qco.tdg`    | `−s·π/8`           |
    | ≥ 4 | `qco.rz(2φ)` | `qco.rz(2φ)` | none               |

    So the lowering of a Clifford+T program is a Clifford+T circuit, and its
    T count is the number of rotations with `k = 3`. A rotation whose letters
    are all `I` is the global phase `e^{−iφ}` and becomes only
    `qco.gphase(−φ)`. The output keeps the unitary, including global phase.
    Run `normalize-global-phases` afterwards to merge the phases into at most
    one `qco.gphase` per block.

    A `pbc.ppm` emits steps 1 and 2, `qco.measure` on `t`, and steps 4 and 5.
    For the sign `s = −1`, it also emits `qco.x` on `t` directly before and
    after the measurement, because `X Z X = −Z`. The outcome of
    `qco.measure` replaces the outcome of the `pbc.ppm`. Because `V` is undone
    after the measurement, the outcome distribution and the post-measurement
    state are those of the `pbc.ppm`. A measurement whose letters are all `I`
    has a fixed outcome; it becomes an `arith.constant` and leaves its qubits
    unchanged.

    Each rewrite is local and exact, so rotations and measurements in regions,
    for example in `qco.if` branches, are lowered like all others. Other
    operations stay unchanged. The pass does not lower `pbc.layer`: it reports
    each layer with a diagnostic and fails before it changes the IR. Run
    `pbc-inline-layers` first, which replaces each layer with its rotations.

    The output is not optimized. A rotation or measurement on `w` qubits uses
    `2(w − 1)` CNOTs and its own basis changes, even where neighboring
    operations could share them.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::qco::QCODialect"];
}

#endif // PBC_HARNESS_CONVERSION_PBCTOQCO_TD
