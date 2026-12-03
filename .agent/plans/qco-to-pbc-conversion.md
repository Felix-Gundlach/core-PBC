# QCO-to-PBC conversion of Clifford+T circuits

Status: complete. Validated locally; no hosted CI builds the harness (see
[Validation](#validation)).

## Outcome and scope

The pass `qco-to-pbc` rewrites a Clifford+T circuit in the QCO dialect into the
PBC dialect of the harness ([PBC dialect record](pbc-dialect.md)). It replaces
each gate with the Pauli product rotations that Litinski gives for it in
["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892) (Quantum 3, 128,
2019), plus one `qco.gphase` that makes the rewrite exact. Each gate is
rewritten on its own. The pass does not commute, merge, or absorb rotations;
Litinski's Clifford elimination is a later step
([absorption plan](pbc-clifford-absorption.md)).

Supported input:

| QCO operation                                                     | Result                                           |
| ----------------------------------------------------------------- | ------------------------------------------------ |
| `qco.x`, `qco.y`, `qco.z`, `qco.h`, `qco.s`, `qco.t`              | `pbc.ppr` rotations and one `qco.gphase` (below) |
| `qco.ctrl` with one control and a body whose only gate is `qco.x` | CNOT: `pbc.ppr` rotations and one `qco.gphase`   |
| `qco.measure`                                                     | `pbc.ppm Z` at the same position                 |
| `qco.barrier`                                                     | removed; its results become its operands         |

Every other QCO unitary operation makes the pass fail with a diagnostic before
it changes the IR. This includes `qco.sdg`, `qco.tdg`, `qco.id`, rotations with
angle parameters, `qco.ctrl` with more controls or another body (Toffoli, CZ),
`qco.inv`, `qco.pow`, `qco.call`, and `qco.unitary`.

`qco.gphase` already in the input stays. All operations that are not QCO
unitaries stay unchanged: qubit allocation and release, `qco.reset`, `qtensor`,
`cbit`, `arith`, `func`, `qco.if`, and `scf`. A supported gate inside a
structured control-flow region, such as a `qco.if` branch, is converted like any
other gate, because each rewrite is local and exact.

The output is valid mixed QCO/PBC IR. It is not in PBC normal form: it still
contains Pauli and Clifford rotations (`k ≤ 2`), and measurements stay where the
circuit had them, so `pbc::verifyNormalForm` rejects it.

| Path                                                         | Contents                                                       |
| ------------------------------------------------------------ | -------------------------------------------------------------- |
| `PBC_Harness/Conversion/QCOToPBC.td`                         | Pass definition; its description is the pass reference         |
| `PBC_Harness/Conversion/QCOToPBC.h`, `QCOToPBC.cpp`          | `pbc::createQCOToPBC()`, library `PBCHarnessQCOToPBC`          |
| `PBC_Harness/test/test_qco_to_pbc.cpp`                       | Tests in `pbc-harness-unittests`                               |
| `PBC_Harness/simple_setup.cpp`, `PBC_Harness/LOCAL_BUILD.md` | `pbc-simple-setup --lower-to-pbc` and its documentation        |

## Background: Litinski's gate identities

Litinski defines `P_φ = exp(−iPφ)` and writes (arXiv:1808.02892v3, Sec. 1 and
Fig. 5, p. 5):

- `S = Z_{π/4}`, `T = Z_{π/8}`, `H = Z_{π/4} · X_{π/4} · Z_{π/4}`;
- `CNOT = (Z⊗X)_{π/4} · (1⊗X)_{−π/4} · (Z⊗1)_{−π/4}`, the case `C(Z, X)` of the
  P1-controlled-P2 gate.

Sec. 2 (p. 7) adds that π/2 rotations are Pauli operators, `P_{π/2} = P`. The
caption of Fig. 4 reads circuit measurements as Z measurements, that is, Pauli
product measurements of `Z`.

Litinski ignores global phases. The PBC dialect does not
([dialect decision 3](pbc-dialect.md#decisions)): `pbc.ppr` applies exactly
`exp(−iPφ)`, and a program carries its phase in `qco.gphase`, which applies
`e^{iθ}`. The exact relations are:

| Gate | Exact identity                                             | Reason                                            |
| ---- | ---------------------------------------------------------- | ------------------------------------------------- |
| X    | `X = e^{iπ/2} · X_{π/2}`                                   | `P_{π/2} = cos(π/2)·I − i·sin(π/2)·P = −iP`       |
| Y, Z | as X                                                       | as X                                              |
| H    | `H = e^{iπ/2} · Z_{π/4} X_{π/4} Z_{π/4}`                   | `Z_{π/4} = e^{−iπ/4}·S` and `S · X_{π/4} · S = H` |
| S    | `S = e^{iπ/4} · Z_{π/4}`                                   | `Z_{π/4} = diag(e^{−iπ/4}, e^{iπ/4})`             |
| T    | `T = e^{iπ/8} · Z_{π/8}`                                   | `Z_{π/8} = diag(e^{−iπ/8}, e^{iπ/8})`             |
| CNOT | `CNOT = e^{−iπ/4} · (Z⊗X)_{π/4} (1⊗X)_{−π/4} (Z⊗1)_{−π/4}` | Litinski's product is `e^{iπ/4}·CNOT`             |

## Decisions

1. **Rewrite table.** In custom `pbc.ppr` syntax, with `c` and `t` the control
   and target of a CNOT:

   | Gate | Rotations, in emitted order                               | `qco.gphase` angle |
   | ---- | --------------------------------------------------------- | ------------------ |
   | X    | `X pi_2`                                                  | `π/2`              |
   | Y    | `Y pi_2`                                                  | `π/2`              |
   | Z    | `Z pi_2`                                                  | `π/2`              |
   | H    | `Z pi_4`, `X pi_4`, `Z pi_4`                              | `π/2`              |
   | S    | `Z pi_4`                                                  | `π/4`              |
   | T    | `Z pi_8`                                                  | `π/8`              |
   | CNOT | `ZX pi_4` on `(c, t)`, `X -pi_4` on `t`, `Z -pi_4` on `c` | `−π/4`             |

   The three CNOT rotations commute in pairs, so their order has no effect on
   the unitary; the emitted order follows Fig. 5c. The two-qubit rotation takes
   the operands `(c, t)` with the letters `ZX`: letter `i` acts on operand `i`
   ([dialect decision 6](pbc-dialect.md#decisions)), so swapping the operands
   would apply a different gate.

   In `QCOToPBC.cpp`, each row is a phase and a list of rotations in emitted
   order. A rotation lists its letters, the gate qubits they act on (counted in
   operand order, so the control of a CNOT is qubit 0), its sign, and `k`; for
   example, `{"X", {1}, Sign::Minus, 2}` is `X -pi_4` on the target. Each
   rotation names only the qubits it acts on, so Litinski's `(1⊗X)` is a
   single-qubit `X` rotation and no identity letters appear.

   Excluded gates can be added later with one row each:
   `S† = e^{−iπ/4} · Z_{−π/4}` and `T† = e^{−iπ/8} · Z_{−π/8}`.

2. **One `qco.gphase` per gate, normalized by a separate pass.** Each rewrite
   emits its phase right before its rotations, as other QCO rewrites emit one
   phase per local rewrite. `pbc-simple-setup --lower-to-pbc` then runs the
   existing `normalize-global-phases` pass (`mqt::createNormalizeGlobalPhases`,
   library `MLIRMQTTransforms`), which merges the phases into at most one
   `qco.gphase` per block and reduces constant angles modulo 2π. It leaves the
   `arith.constant` operands of the merged phases unused. A user who wants
   Litinski's phase-free form can run `drop-global-phases` on the final program,
   which preserves measurement probabilities but not the unitary.

   Rejected: dropping phases in the conversion. `pbc.ppr` implements
   `qco::UnitaryOpInterface` with an exact matrix, so a dropped phase would make
   the output unitary wrong and would turn into a relative phase if the program
   were later controlled.

3. **Measurements become `pbc.ppm Z` in place.** `qco.measure %q` becomes
   `pbc.ppm Z %q` with sign `plus`. Both operations return the qubit and then
   the outcome, and outcome 0 means `|0⟩`, the +1 eigenstate of `Z`, so all uses
   are replaced one to one. The measurement keeps its position, including in the
   middle of a circuit.

4. **CNOT recognition.** A `qco.ctrl` is a CNOT when it has exactly one control,
   one target, and `mqt::getSoleBodyUnitary<qco::UnitaryOpInterface>` of its
   body returns a `qco.x` (`isCNOT` in `QCOToPBC.cpp`). A body with a second
   unitary, including a `qco.gphase`, is not a CNOT: a phase under control is a
   relative phase. The rewrite replaces the whole `qco.ctrl`, so the `qco.x` in
   its body is erased with it and never converted on its own.

5. **One lookup owns the supported set.** `getGateRewrite` returns the row of
   decision 1 for an operation, or nothing. Three facts depend on it:

   - "must convert": `qco.measure`, or an operation of the QCO dialect that
     implements `qco::UnitaryOpInterface`, other than `qco.gphase`. The dialect
     test is necessary, because `pbc.ppr` implements the same interface.
   - "can convert": `qco.measure`, `qco.barrier`, or an operation for which
     `getGateRewrite` returns a row.
   - the pattern `GateToRotations`, an `OpInterfaceConversionPattern` on
     `qco::UnitaryOpInterface` that emits the row for all seven gates. The
     supported gates have no parameters, and their results continue their
     operands in order, so one pattern serves single-qubit gates and the CNOT.
     Two more patterns replace `qco.measure` and erase `qco.barrier`.

   The pass first walks the module in pre-order and reports every operation that
   it must but cannot convert. The diagnostic names the operation and the
   supported gates; for `qco.ctrl` it states that only CNOT is supported. The
   walk does not enter the regions of an operation it reports or replaces as a
   whole. If it reports anything, the pass fails before it changes the IR.
   Otherwise `applyPartialConversion` runs with a target in which "not must
   convert" is legal. No type conversion is needed, because PBC uses
   `!qco.qubit`. Dialect conversion legalizes operations in pre-order, so a
   CNOT's `qco.ctrl` is replaced before its body is visited.

   This replaces the proposed templated single-qubit pattern and separate CNOT
   pattern: with one lookup, the patterns and the pre-check cannot disagree
   about the supported set.

6. **A TableGen pass in the harness.** The pass is
   `Pass<"qco-to-pbc", "mlir::ModuleOp">` in `QCOToPBC.td`, declared in
   `mlir::pbc` with `-gen-pass-decls -name QCOToPBC` as in
   `mlir/include/mqt/Conversion/QCToQCO/`. Its dependent dialects are `pbc` and
   `arith` (for the phase constants). It has no pass registration, because no
   tool parses textual pipelines in the harness. The code stays in
   `PBC_Harness/`, separate from `mlir/`, as the dialect does
   ([dialect record, scope](pbc-dialect.md#outcome-and-scope)).

## Validation

Configure `build/release` with `-DMQT_BUILD_PBC_HARNESS=ON` (see
`PBC_Harness/LOCAL_BUILD.md`), then run from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
build/release/PBC_Harness/pbc-simple-setup --simplify --lower-to-pbc
```

The tests in `test_qco_to_pbc.cpp` check:

1. **Each gate** (X, Y, Z, H, S, T, CNOT, and a CNOT with its control on the
   second argument). The output verifies and passes `qco::verifyLinearity`. Its
   unitary equals the input's, including phase
   (`mqt::test::expectFullUnitaryEqual`). It also equals an expected PBC program
   under `areModulesEquivalentWithPermutations`, which compares letters, operand
   wires, sign, `k`, and phase constants exactly, and lets rotations on disjoint
   qubits appear in either order. Exact form is part of the contract: the pass
   exists to produce Litinski's form for each gate.
2. **A circuit through the harness pipeline.** Three qubits with every supported
   gate, CNOTs in both directions, a barrier, and an input phase, run through
   `qco-to-pbc` and `normalize-global-phases`. No QCO unitary other than
   `qco.gphase` remains, at most one `qco.gphase` remains, linearity holds, and
   the unitary equals the input's.
3. **A measurement.** `h`, `measure`, `s` on one qubit and a `qco.if` on the
   outcome that applies `x` to another. The output equals an expected program:
   one `pbc.ppm Z` between the rotations of `h` and `s`, its outcome as the
   branch condition and function result, and a converted gate in the branch. The
   DD simulator does not support `pbc.ppm`, so this check is structural.
4. **Rejection**: `qco.rx`, `qco.sdg`, `qco.tdg`, `qco.inv` around `qco.t`, a
   Toffoli, a CZ, and a controlled X with a phase in its body. The pass fails
   with exactly one diagnostic that names the operation, and the printed IR is
   unchanged.

For the default Bell-state program, `h` becomes `Z pi_4`, `X pi_4`, `Z pi_4`;
`cx` becomes `ZX pi_4`, `X -pi_4`, `Z -pi_4`; both measurements become
`pbc.ppm Z`; and one `qco.gphase` remains with the angle `π/2 − π/4 = π/4`.

Latest local result: both targets build without warnings, and all 67 harness
tests pass. Swapping the `ZX` letters, flipping the sign of the CNOT's `X`
rotation, moving that rotation to the control, or negating the T phase in the
table fails the expected per-gate and circuit tests. The pre-commit hooks pass
on all changed files. The four source gates that skip `PBC_Harness/` paths (see
the [dialect record's validation](pbc-dialect.md#validation)) pass when their
patterns are run on the harness sources. clang-tidy 23 with
`--config-file=mlir/.clang-tidy` reports no findings in `QCOToPBC.cpp`,
`test_qco_to_pbc.cpp`, and `simple_setup.cpp`. `uvx nox -s cpp-lint` was not
run, because its compile database has no harness sources.

## Limitations and follow-ups

- `qco.sdg`, `qco.tdg`, and other gates are rejected. Adding S† and T† needs one
  row each (decision 1) and one test case each.
- Pauli gates become `k = 1` rotations. Litinski treats them as Pauli
  corrections that are commuted to the end; that belongs to the
  Clifford-elimination step or to the canonicalization in the dialect record's
  follow-ups.
- The output is not in normal form. Moving Clifford rotations past π/8 rotations
  and absorbing them into the measurements is the next step
  ([absorption plan](pbc-clifford-absorption.md)).
- `normalize-global-phases` leaves the angle constants of merged phases unused,
  and `--simplify` cleans only the QC IR, so the harness output contains dead
  `arith.constant` operations.
- There is no PBC-to-QCO conversion.
