// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_CONVERSION_QCOTOPBC_TD
#define PBC_HARNESS_CONVERSION_QCOTOPBC_TD

include "mlir/Pass/PassBase.td"

def QCOToPBC : Pass<"qco-to-pbc", "mlir::ModuleOp"> {
  let summary = "Convert Clifford+T gates to Pauli product rotations";
  let description = [{
    Replaces each Clifford+T gate of a QCO program with the Pauli product
    rotations `P_φ = exp(−iPφ)` that Litinski gives for it in "A Game of
    Surface Codes" (arXiv:1808.02892, Sec. 1 and Fig. 5). Litinski omits global
    phases, so each rewrite also adds one `qco.gphase` that makes it exact:

    | Gate                      | `pbc.ppr` rotations, in order                                              | Phase |
    | ------------------------- | -------------------------------------------------------------------------- | ----- |
    | `qco.x`, `qco.y`, `qco.z` | `X pi_2`, `Y pi_2`, or `Z pi_2`                                            | π/2   |
    | `qco.h`                   | `Z pi_4`, `X pi_4`, `Z pi_4`                                               | π/2   |
    | `qco.s`                   | `Z pi_4`                                                                   | π/4   |
    | `qco.t`                   | `Z pi_8`                                                                   | π/8   |
    | CNOT                      | `ZX pi_4` on (control, target), `X -pi_4` on target, `Z -pi_4` on control | −π/4  |

    A CNOT is a `qco.ctrl` with one control, one target, and `qco.x` as the
    only gate in its body. `qco.measure` becomes `pbc.ppm Z` at the same
    position, and `qco.barrier` is removed.

    The pass rewrites each gate on its own. It does not commute, merge, or
    absorb rotations, so the result still contains Pauli and Clifford
    rotations and is not in PBC normal form. Run `normalize-global-phases`
    afterwards to merge the phases into at most one `qco.gphase` per block.

    Other operations stay unchanged, among them `qco.gphase`, qubit allocation
    and release, `qco.reset`, classical operations, and structured control
    flow. Gates in their regions are converted. Every other QCO unitary
    operation, for example `qco.sdg`, `qco.rx`, a Toffoli, `qco.inv`, or
    `qco.call`, makes the pass fail with a diagnostic before it changes the IR.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::pbc::PBCDialect"];
}

#endif // PBC_HARNESS_CONVERSION_QCOTOPBC_TD
