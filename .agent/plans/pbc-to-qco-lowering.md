# PBC-to-QCO lowering

Status: complete. The pass, its tests, and the harness export are implemented;
the follow-up in [Limitations and follow-ups](#limitations-and-follow-ups) is
open.

## Outcome and scope

The harness transforms a Clifford+T program through several PBC stages (`pbc`,
`absorbed`, `reduced`, `layers`; see `PBC_Harness/simple_setup.cpp`). To check
each stage with a tool that shares no code with the harness, such as Qiskit, the
stage must leave MLIR as an ordinary gate circuit. The repository already
translates QCO to QC (`qco-to-qc`, library `MLIRQCOToQC`) and QC to OpenQASM 3
(`qc::translateQCToOpenQASM3` in
`mlir/include/mqt/Target/OpenQASM/TranslateQCToOpenQASM.h`). The pass
`pbc-to-qco` supplies the missing step: it replaces every `pbc.ppr` and
`pbc.ppm` with QCO gates and measurements, the reverse direction of `qco-to-pbc`
([QCO-to-PBC record](qco-to-pbc-conversion.md)).

Supported input: modules whose PBC operations are `pbc.ppr` and `pbc.ppm` with
any product, sign, and angle exponent `1 ≤ k ≤ 63`, including all-`I` products.
All other operations stay unchanged. PBC operations inside regions, such as
`qco.if` branches, are lowered like all others, because each rewrite is local
and exact. `pbc.layer` is rejected (decision 5).

Output: valid QCO IR without PBC operations. Its unitary equals the input's,
including global phase, and every measurement has the outcome distribution and
post-measurement state of the `pbc.ppm` it replaces. Rotations with `k ≤ 3`
become Clifford+T gates, so the output of a Clifford+T program is a Clifford+T
circuit.

| Path                                                         | Contents                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| `PBC_Harness/Conversion/PBCToQCO.td`                         | Pass definition; its description is the pass reference       |
| `PBC_Harness/Conversion/PBCToQCO.h`, `PBCToQCO.cpp`          | `pbc::createPBCToQCO()`, library `PBCHarnessPBCToQCO`        |
| `PBC_Harness/test/test_pbc_to_qco.cpp`                       | Tests in `pbc-harness-unittests`                             |
| `PBC_Harness/test/OutcomeSimulator.{h,cpp}`                  | Also simulates single-qubit QCO gates, CNOT, `qco.measure`   |
| `PBC_Harness/simple_setup.cpp`, `PBC_Harness/LOCAL_BUILD.md` | `--emit=qasm` and its documentation                          |

## Background: lowering a Pauli product rotation

`pbc.ppr` applies `P_φ = exp(−iPφ)` with `φ = s·π/2^k`
([dialect record](pbc-dialect.md)). Let `S` be the operands whose letter is not
`I`, and let `t` be the last operand in `S`. For any Clifford `V` with
`V P V† = Z_t`, `P_φ = V† · (Z_t)_φ · V`, because
`exp(−iφ·V†Z_tV) = V†·exp(−iφZ_t)·V`. `V` is a basis change on each operand in
`S` (`h` maps `X` to `Z`; `sdg` then `h` maps `Y` to `Z`) followed by a CNOT
from each other operand in `S` onto `t`, which maps the product of the `Z`
letters to `Z_t`. The same `V` lowers a measurement: measuring `Z_t` after `V`
and applying `V†` afterwards projects onto the eigenspaces of `P`.

## Decisions

1. **Emitted gates.** Basis changes in operand order, then a star of CNOTs
   (`qco.ctrl` with `qco.x`) onto `t`, the center gate, the CNOTs in reverse,
   and the inverse basis changes in reverse operand order. A star and a chain
   use the same number of CNOTs; the star is simpler to emit and undo, and the
   harness does not route qubits. `I` letters emit nothing. An all-`I` rotation
   is the global phase `e^{−iφ}` and becomes only `qco.gphase(−φ)`.
   `ProductBasis` in `PBCToQCO.cpp` builds `V` and `V†` for both patterns.

2. **Center gates.** `(Z)_φ = e^{−iφ} · p(2φ)` with `p(θ) = diag(1, e^{iθ})`.
   For `k = 1, 2, 3`, `p(2φ)` is `z`, `s`/`sdg`, or `t`/`tdg`, emitted with
   `qco.gphase(−φ)`; for `k ≥ 4`, `qco.rz(2φ) = (Z)_φ` exactly. These rows
   invert the S and T rows of `qco-to-pbc`, and the T count of the output is the
   number of `k = 3` rotations, which Qiskit's `count_ops()` reads directly.
   Rejected: `rz(2φ)` for every `k`, because the output would contain no T gates
   and a reader would have to recognize `rz(π/4)` as T up to phase.

3. **Measurements are lowered in place.** `pbc.ppm` emits `V`, `qco.measure` on
   `t`, and `V†`. For `s = −1`, it emits `qco.x` on `t` before and after the
   measurement (`X Z X = −Z`), which avoids a classical negation that the
   OpenQASM export would have to support. Undoing `V` keeps the post-measurement
   state, so later rotations, measurements, and `qco.if` on the outcome stay
   correct. An all-`I` measurement has a fixed outcome and becomes an
   `arith.constant`. Whether the OpenQASM export accepts a `cbit.store` of a
   constant is untested; the harness passes do not produce all-`I` measurements.

4. **One global phase per rewrite, merged afterwards.** As in `qco-to-pbc`, each
   rewrite emits its own `qco.gphase`, and callers run `normalize-global-phases`
   afterwards.

5. **`pbc.layer` is rejected, not lowered.** `pbc-inline-layers` already
   replaces each layer with its members without changing the operator. The pass
   reports every layer with a diagnostic that names `pbc-inline-layers` and
   fails before any change.

6. **Pass structure mirrors `qco-to-pbc`.**
   `Pass<"pbc-to-qco", "mlir::ModuleOp">`, generated with
   `-gen-pass-decls -name PBCToQCO`, dependent dialects `qco` and `arith`, no
   pass registration. After the layer check, `applyPartialConversion` runs
   `PPRToGates` and `PPMToMeasurement` with only `pbc.ppr` and `pbc.ppm`
   illegal. No type conversion is needed, because PBC uses `!qco.qubit`.

7. **OpenQASM output in the harness.** `--emit=qasm` writes
   `PBC_Harness/outputs/<stage>-output.qasm` for every stage that ran. It works
   on a clone of the stage module, because the translation consumes its module.
   For PBC stages the clone runs `pbc-inline-layers`, `pbc-to-qco`, and
   `normalize-global-phases`; every stage after `qc` then runs `qco-to-qc`.
   `removeOutputs` also removes the `.qasm` files.

8. **Qiskit importer workarounds.** Qiskit 2.6.2 `qasm3.loads_experimental`
   rejects two statements that are valid OpenQASM 3 and that the exporter
   writes: the header `OPENQASM 3;` (it expects `OPENQASM 3.0;`) and the
   top-level `gphase(θ);` (`QASM3ImporterError:`
   `'this statement is not yet handled during OpenQASM 3 import: GPhaseCall(...)'`).
   Reproducer:
   `loads_experimental('OPENQASM 3; include "stdgates.inc"; qubit[1] q; gphase(0.5);')`.
   The alternative importer `qasm3.loads` needs `qiskit_qasm3_import`, which the
   environment does not install. The harness keeps the exact OpenQASM; a
   consumer replaces the header, removes the `gphase` statements, and adds their
   angles to `QuantumCircuit.global_phase` (documented in `LOCAL_BUILD.md`).
   Remove the workaround when `loads_experimental` accepts both statements.

## Validation

Build and run as for the other harness components
(`PBC_Harness/LOCAL_BUILD.md`):

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
build/release/PBC_Harness/pbc-simple-setup --program=clifford-t --stage=layers --emit=file,qasm
```

Running `pbc-simple-setup` deletes the previous contents of
`PBC_Harness/outputs`.

Tests in `test_pbc_to_qco.cpp`:

1. **Each rotation, exact unitary.** The products `Z`, `X`, `Y`, `ZX`, `XZ`,
   `YY`, `XIZ`, `IYI`, `XYZ`, and `III`, both signs, `k ∈ {1, 2, 3, 4}`: the
   output verifies, passes `qco::verifyLinearity`, contains no PBC operation,
   and has the unitary of the `pbc.ppr` including phase. For `k ≤ 3`, no
   `qco.rz` appears.
2. **Round trips.** The `clifford-t` program without measurements through
   `qco-to-pbc`, `pbc-to-qco`, and phase normalization keeps its unitary and has
   one T gate per π/8 rotation. `pbc-group-layers` requires PBC normal form,
   which the raw `clifford-t` program after `qco-to-pbc` is not, so the layers
   round trip uses Litinski's Fig. 6 (six π/8 rotations on four qubits) through
   `pbc-group-layers`, `pbc-inline-layers`, and the lowering.
3. **Measurements.** For `Z`, `X`, `Y`, `−Z`, `ZZ`, `−XY`, `XIZ`, `III`, and
   `−III`, on states prepared by rotations including one with `k = 4`, the
   program measures the product twice and then an anticommuting product. The
   lowered program has the PBC program's distribution of all three outcomes in
   `OutcomeSimulator`, and the repeated measurement repeats the first outcome.
   `OutcomeSimulator` applies QCO gates through their QCO matrices, which are
   independent of the PBC algebra and of the lowering.
4. **Absorbed stage.** The `clifford-t` program with measurements, after
   `qco-to-pbc` and `pbc-absorb-clifford-rotations`, has the QCO input's outcome
   distribution, before and after lowering.
5. **Rejection.** A module with a `pbc.layer` fails with exactly one diagnostic
   that names `pbc-inline-layers`, and the printed IR is unchanged.

Mutations of the pass (a wrong `Y` basis change, an ignored measurement sign, a
missing `V†` after a measurement) each make tests 1 or 3 fail.

Latest result: all `pbc-harness-unittests` pass. With the workarounds of
decision 8, every `.qasm` file of the `clifford-t` program through the `layers`
stage loads in Qiskit 2.6.2; the `qc`, `qco`, and `pbc` stages have the same
`Operator` including global phase, all stages have the input's exact outcome
distribution, and the T counts are 6, 6, 6, 4, 4 for `qco` through `layers`. The
`bell` program and `inputs/example-synthesized.qasm` export and compare the same
way.

## Limitations and follow-ups

- The lowered circuit is not optimized: each rotation or measurement of weight
  `w` uses `2(w − 1)` CNOTs and its own basis changes, even where neighboring
  operations could share them.
- Rotations with `k ≥ 4` become `qco.rz`, which is outside Clifford+T.
  Synthesizing them is the task of the synthesis script, not of the lowering.
- Follow-up: a verification script next to `synthesize_clifford_t.py` that
  compares each stage's OpenQASM with the input program. The `pbc` stage
  preserves the unitary, so `Operator` equality after removing final
  measurements applies. The `absorbed`, `reduced`, and `layers` stages measure
  mid-circuit after lowering (the `V†` after each measurement) and change the
  unitary by design, so the script must compare outcome distributions, with a
  simulation that branches at measurements, because `Statevector` rejects gates
  after a measurement.
