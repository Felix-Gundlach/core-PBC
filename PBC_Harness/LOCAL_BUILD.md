# Local build settings

`build/release` is configured with these non-default options. They live in
`build/release/CMakeCache.txt`, so rerun this after deleting that directory:

```bash
CC=clang-23 CXX=clang++-23 cmake --preset release \
  -DENABLE_IPO=OFF -DCMAKE_LINKER_TYPE=MOLD -DLLVM_PARALLEL_LINK_JOBS=2
```

| Option                          | Default   | Why                                          |
| ------------------------------- | --------- | -------------------------------------------- |
| `CC=clang-23`, `CXX=clang++-23` | GCC 16    | About half the memory per compile            |
| `ENABLE_IPO=OFF`                | `ON`      | Avoids slow LTO code generation at each link |
| `CMAKE_LINKER_TYPE=MOLD`        | GNU `ld`  | Faster linking                               |
| `LLVM_PARALLEL_LINK_JOBS=2`     | unlimited | Caps memory used by parallel links           |

Build with `CMAKE_BUILD_PARALLEL_LEVEL=5` (4 if other heavy programs are open).

## Running the harness

The harness builds only if CMake is configured with
`-DMQT_BUILD_PBC_HARNESS=ON`:

```bash
cmake --preset release -DMQT_BUILD_PBC_HARNESS=ON
cmake --build --preset release --target pbc-simple-setup
```

`pbc-simple-setup` translates a qasm program to the QC dialect and then runs the
stages up to the one that `--stage` selects. `--program` selects the program:
`bell` (default) prepares a Bell pair, and `clifford-t` is a three-qubit
Clifford+T program for the layer stages. `--program=file` reads the OpenQASM
file that `--input=<file>` names; a relative path is relative to
`PBC_Harness/inputs`. `--input` without `--program` also reads the file. With
`bell` or `clifford-t`, the harness ignores `--input` and prints a note to
stderr, so a launch config can always pass it. Each stage starts from the IR of
the stage before it:

| `--stage`      | Passes of the stage                     | Output stem |
| -------------- | --------------------------------------- | ----------- |
| `qc` (default) | none                                    | `qc`        |
| `qco`          | `qc-to-qco`                             | `qco`       |
| `pbc`          | `qco-to-pbc`, `normalize-global-phases` | `pbc`       |
| `absorbed`     | `pbc-absorb-clifford-rotations`         | `absorbed`  |
| `layers`       | `pbc-group-layers`                      | `layers`    |
| `reduced`      | `pbc-reduce-layers`                     | `reduced`   |
| `mcr-merge`    | `pbc-mcr-merge`                         | `mcr-merge` |

`--simplify` adds canonicalize and CSE after the passes of every stage, also
after the `qc` stage, which has no pass of its own. `--statistics` prints the
statistics of the passes of each stage to stderr after the stage. The counts are
nonzero only in builds with `LLVM_ENABLE_STATS`, which requires that `NDEBUG` is
undefined, as in the `release` preset, or that `LLVM_FORCE_ENABLE_STATS` is set.

`--emit` takes a comma-separated list of outputs:

| Value              | Output                                                                               |
| ------------------ | ------------------------------------------------------------------------------------ |
| `stdout` (default) | IR of the last stage on stdout                                                       |
| `file`             | IR of each stage that ran in `outputs/<stem>-output.<dialect>.mlir`                  |
| `dot`              | `view-op-graph` Graphviz graph of each stage that ran in `outputs/<stem>-output.dot` |
| `json`             | Circuit of each PBC stage that ran in `outputs/<stem>-output.pbc.json`               |
| `qasm`             | Each stage that ran as an OpenQASM 3 gate circuit in `outputs/<stem>-output.qasm`    |

`<dialect>` is `qc`, `qco`, or `pbc`; the `absorbed`, `layers`, `reduced`, and
`mcr-merge` stages write `<stem>-output.pbc.mlir`. The `layers`, `reduced`, and
`mcr-merge` stages also print the counts of `pbc::summarizeLayers` for each
function to stderr, so stdout keeps only the IR. `json` writes nothing for the
`qc` and `qco` stages; see [Qiskit circuits](#qiskit-circuits) and
[OpenQASM circuits](#openqasm-circuits). Before the first stage, the harness
deletes the `.mlir`, `.dot`, `.png`, `.pbc.json`, and `.qasm` files of all
stages, so `outputs` contains only the files of the current run. If a stage
fails, the files of the stages before it remain. Files always go to
`PBC_Harness/outputs`. It is excluded from Git locally through
`.git/info/exclude`.

`.vscode/launch.json` has two launch configs for the harness. Both build it, run
it under `gdb` with `--simplify --emit=stdout,file,dot`, and then run the task
`pbc: render op graphs`:

- `pbc-simple-setup (all stages)` runs all stages on the Bell program
  (`--program=bell --stage=mcr-merge`), so `outputs` then contains the `.mlir`
  file and the `.png` graph of each of the seven stages.
- `pbc-simple-setup (pick program)` asks for the program (Bell pair, Clifford+T,
  or an OpenQASM file), then for the name of a file in `inputs` without `.qasm`
  (default `example`), and then for the last stage. It passes them as
  `--program`, `--input=<name>-synthesized.qasm`, and `--stage`, so the harness
  reads the Clifford+T version of the file that `synthesize_clifford_t.py` wrote
  before the launch. VS Code cannot skip a prompt, so the file prompt also
  appears for the built-in programs, and the harness then ignores the file.

The task converts each `.dot` file in `outputs` to a `.png` with `dot` and then
deletes the `.dot` file. If `dot` fails, the `.dot` file remains.

The PBC stages accept only the gates X, Y, Z, H, S, T, and CNOT, and
measurements. `synthesize_clifford_t.py` transpiles other programs to this basis
with Qiskit (`transpile` with `basis_gates`, optimization level 0 by default).
It reads each file in `inputs`, or every `*.qasm` file there if no file is
given, and writes `inputs/<name>-synthesized.qasm` as OpenQASM 3. Qiskit
approximates rotations outside the basis with the Solovay-Kitaev algorithm, so
the output can contain many T gates. If the transpiler moves a SWAP into the
qubit order, the output uses physical qubits such as `$0`, which the harness
translates to `qco.static` qubits. Run the script with the Python of `.venv`:

```bash
.venv/bin/python PBC_Harness/synthesize_clifford_t.py [-O <level>] [<file>...]
```

Both launch configs run the task `pbc: prepare simple-setup` before the harness.
It builds the harness and then runs the script on all inputs. The files
`*-synthesized.qasm` are excluded from Git locally through `.git/info/exclude`.

## The PBC dialect

`IR/` defines the `pbc` dialect for Pauli-based computation in the form that
Litinski uses in ["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892).
A program is a sequence of Pauli product rotations and measurements on QCO
qubits:

```mlir
%a1, %b1 = pbc.ppr XZ -pi_8 %a0, %b0 : !qco.qubit, !qco.qubit
%a2, %b2, %m = pbc.ppm -ZZ %a1, %b1 : !qco.qubit, !qco.qubit
```

`pbc.ppr` applies `P_φ = exp(−iPφ)` with `φ = ±π/2^k` for `1 ≤ k ≤ 63`,
including global phase. `pbc.ppm` measures the signed product and returns the
qubits followed by an `i1` outcome. Letter `i` of the product acts on operand
`i`. The letters are `I`, `X`, `Y`, and `Z`. With `I`, an operation keeps a
qubit on which it acts as the identity; for example, `pbc.ppm -I` measures `−I`,
whose outcome is always 1. Both operations use QCO's linear qubit semantics, so
one function can mix QCO and PBC operations, and `qco::verifyLinearity` applies
unchanged. The TableGen descriptions in `IR/PBCDialect.td` and `IR/PBCOps.td`
are the reference for the syntax and semantics.

`pbc.ppr` implements QCO's `UnitaryOpInterface`, so the QCO DD simulator and
`mqt::test::expectFullUnitaryEqual` compare PBC programs with QCO circuits
exactly. Its matrix is dense, so keep such comparisons to a few qubits. The
simulator does not support `pbc.ppm`. A rotation inside `qco.ctrl` or another
modifier verifies, but no PBC transformation supports controlled operations. Do
not run QCO synthesis passes such as `FuseSingleQubitUnitaryRuns` on PBC
programs: they may replace rotations with QCO gates.

`pbc::verifyNormalForm` (`Analysis/NormalForm.h`) checks that every function is
in the form that Litinski's Clifford elimination produces: only rotations with
`k ≥ 3`, followed by measurements of pairwise commuting products. The header
lists the exact rules.

The pass `qco-to-pbc` (`Conversion/`, `pbc::createQCOToPBC()`) converts
Clifford+T circuits from QCO. It replaces each X, Y, Z, H, S, T, and CNOT gate
with the rotations from Litinski's Fig. 5 and one `qco.gphase` that makes the
rewrite exact, replaces `qco.measure` with `pbc.ppm Z`, and removes
`qco.barrier`. Any other QCO gate, such as `qco.sdg` or a Toffoli, makes the
pass fail with a diagnostic before it changes the IR. The pass rewrites each
gate on its own, so its output still contains Pauli and Clifford rotations and
is not in normal form. The pass description in `Conversion/QCOToPBC.td` is the
reference.

For the Bell-state program, `--stage=pbc` turns `h` into `Z pi_4`, `X pi_4`,
`Z pi_4` and `cx` into `ZX pi_4`, `X -pi_4`, `Z -pi_4`, and leaves one
`qco.gphase` with the angle π/4. `normalize-global-phases` does not remove the
angle constants of the phases it merges, so unused `arith.constant` operations
remain.

The pass `pbc-absorb-clifford-rotations` (`Transforms/`,
`pbc::createAbsorbCliffordRotations()`) performs Litinski's Clifford
elimination. It moves each Pauli and Clifford rotation (`k ≤ 2`) past the later
measurements and non-Clifford rotations on its qubits, changing their products
with Litinski's commutation rules, and removes the rotation where all its qubits
end at `qco.sink`, `qco.reset`, or a register that is deallocated without
extracting that slot again. The result keeps the measurement outcomes and their
probabilities, but not the final state, so `expectFullUnitaryEqual` cannot check
it; its tests compare outcome distributions with a small state-vector simulator
instead. A Clifford+T program from `--stage=pbc` whose measurements all follow
its last T gate ends in normal form. For the Bell-state program, only
`pbc.ppm X` on `q[0]` and `pbc.ppm ZX` on `q[1]`, `q[0]` remain. The pass does
not merge rotations or move measurements. It fails before any change if a Pauli
or Clifford rotation is inside a region other than a `pbc.layer`, such as a
`qco.if` branch, and it fails after a partial rewrite if an operation that it
cannot move past, such as a QCO gate or a function result, blocks a rotation.
The pass description in `Transforms/Passes.td` is the reference.

## Layers

After Clifford absorption, a program is a sequence of non-Clifford rotations
followed by measurements. Litinski groups these rotations into layers of
pairwise commuting rotations, which can execute at the same time, and reduces
the number of layers. The number of π/8 rotations is the T count, and the number
of layers is the T depth. `.agent/plans/pbc-rotation-layers.md` records the
design.

`pbc::computeRotationLayering` (`Analysis/Layering.h`) computes Litinski's naive
partition of the current order and the fixed point of his greedy algorithm. At
the fixed point, the layer of a rotation is the length of the longest chain of
anticommuting rotations that ends at it, so no layering of the same rotations
has fewer layers. `pbc::findMergeGroups` finds the rotations with equal axes in
one layer, and `pbc::summarizeLayers` returns the rotation count for each angle
exponent and the layer counts. The analysis numbers the wires with
`pbc::WireNumbering` (`Analysis/Wires.h`), which `pbc::verifyNormalForm` and the
circuit export also use.

`pbc.layer` groups the rotations of one layer for consumers such as schedulers
and resource estimates:

```mlir
%a1, %b1 = pbc.layer (%a = %a0, %b = %b0) {
  %a2, %b2 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
  pbc.yield %a2, %b2 : !qco.qubit, !qco.qubit
} : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
```

The body contains only rotations, and result `i` continues operand `i`. A valid
layering also has only members with `k ≥ 3` that commute in pairs;
`pbc::verifyLayers` checks this, because the commutation check is quadratic in
the member count. Clifford members exist only while Clifford absorption moves
them through the body. `Transforms/RotationMotion.h` reorders the rotations of a
function (`pbc::reorderRotations`). `Transforms/LayerEditing.h` wraps contiguous
rotations in a layer (`pbc::groupLayer`), inlines a layer, splits a layer into
consecutive layers, for example for a scheduler with hardware limits, and
regroups a function into its fixed-point layers (`pbc::regroupLayers`).

The `pbc.layer` operations carry the layers of a function from pass to pass. A
function is in _layered normal form_ (`pbc::verifyLayeredNormalForm` in
`Analysis/NormalForm.h`) if it is in normal form, every rotation is a member of
a layer, no other operation lies between two layers, and the layers are valid.
The layers need not be the fixed point. `pbc::computeRotationLayering` with
`LayeringKind::Explicit` reads these layers instead of computing the fixed
point. The passes:

- `pbc-group-layers` (`pbc::createGroupLayers()`) moves the rotations into the
  fixed-point layer order and wraps each layer in a `pbc.layer`. Its output is
  in layered normal form, and it keeps the unitary. If the layers already are
  the fixed point, it changes nothing.
- `pbc-reduce-layers` (`pbc::createReduceLayers()`) merges rotations with equal
  axes within each layer, for example two π/8 rotations into a π/4 rotation,
  absorbs the Clifford rotations of the sums into the measurements, and removes
  the layers that become empty. When no merge applies, it regroups the rotations
  into the fixed-point layers, which can enable new merges, and stops when the
  fixed point allows none. It skips a merge with a Clifford rotation if a qubit
  of the axis does not end after its measurements, for example a function
  result. `pbc::reduceLayers` (`Transforms/ReduceLayers.h`) runs it on one
  function and returns its counts.
- `pbc-mcr-merge` (`pbc::createMergeWithMCR()`) adds MCR merge steps to this
  loop: it exchanges two pairs of π/8 rotations in adjacent layers when that
  lets rotations with equal axes merge, and places the result into the
  neighbouring layers or new layers. It regroups only when neither a merge nor a
  step applies. `.agent/plans/pbc-mcr-merge.md` records the design.
- `pbc-mcr-sweep` (`pbc::createSweepWithMCR()`) runs the sweep schedule of the
  paper's MCR compiler on the same rewrites: a fixed number of sweeps
  (`rounds=3` gives seven), alternating EndpointMCR and StandardMCR, each of
  which exchanges in every pair or triple of adjacent layers whether or not a
  merge follows, and merges as `pbc-reduce-layers` does after each sweep. The
  option `padding-attempts` (default 0; the authors use 3) adds the authors'
  optional identity padding between runs of the schedule, on a copy that the
  pass keeps only if it has at most as many rotations. It is not a stage of
  `pbc-simple-setup`. `.agent/plans/pbc-mcr-sweep.md` records the design.
- `pbc-inline-layers` (`pbc::createInlineLayers()`) removes the layers again.

The _layer optimizations_ `pbc-reduce-layers`, `pbc-mcr-merge`, and
`pbc-mcr-sweep` accept a function in layered normal form or a flat function in
normal form whose rotations can be reordered (`pbc::checkReorderable`); they
group the flat function first. Their output is in layered normal form with one
fixed-point layer in each `pbc.layer`, so `pbc-group-layers` afterwards changes
nothing. While such a pass rewrites a function, the function has no `pbc.layer`.
The pass reads the layers of its input into a `pbc::RotationLayering`, inlines
them before its first change, and writes the fixed-point layers at its end
(`Transforms/LayerEditing.h`). Every rewrite in between keeps the layering up to
date. `.agent/plans/pbc-layered-optimization.md` records why the passes exchange
layers, and `.agent/plans/pbc-inlined-passes.md` why they work on inlined
rotations.

Other input, for example layers with an operation between them, fails without a
change. `pbc-reduce-layers` and `pbc-group-layers` change a copy of each
function and replace the function only if all steps succeed
(`pbc::transformRotationsOnCopy` in `Transforms/LayerEditing.h`), so a failure
leaves the function unchanged. `pbc-mcr-merge` and `pbc-mcr-sweep` work in
place. If a Clifford rotation cannot be absorbed, for example because the
function returns its qubit, they fail and leave the function flat, without a
`pbc.layer`. It is then valid and keeps its outcome distribution, but it is
partly rewritten and not in normal form. If this happens in a padding attempt of
`pbc-mcr-sweep`, the function keeps its state from before the attempt, with its
layers. The other functions of the module are still transformed.

`pbc-absorb-clifford-rotations` moves Clifford rotations through layers: a
rotation enters a layer, moves past its members, and leaves it. A member that
anticommutes with the rotation also acts on the rotation's other qubits, so the
layer can act on more qubits. The layering stays valid but need not be the fixed
point. The pass descriptions in `Transforms/Passes.td` are the reference.

In the `clifford-t` program, Clifford absorption leaves six π/8 rotations. The
naive partition of their order has three layers, and the `layers` stage groups
them into two `pbc.layer` operations with four and two rotations. The two
rotations on `q[0]` have equal axes and share the first layer, so the `reduced`
stage merges them and absorbs the π/4 sum into the measurements, which leaves
four rotations in two layers. The `mcr-merge` stage finds no MCR merge step in
these four rotations and keeps them. The Bell program has no T gate, so its
`layers`, `reduced`, and `mcr-merge` stages contain no rotation.

## Qiskit circuits

`--emit=json` and `pbc_to_qiskit.py` make each PBC stage available as a Qiskit
circuit that still consists of Pauli product rotations and measurements, so
Qiskit can draw, simulate, and compare the PBC program itself. Qiskit 2.6 has
instructions for both operations: `PauliProductRotationGate` and
`PauliProductMeasurement`.

The harness writes the entry function of each PBC stage to
`outputs/<stem>-output.pbc.json` with `pbc::exportCircuitJSON`
(`Export/CircuitJSON.h`). The file lists the registers, the global phase, and
the rotations, layers, and measurements in program order, with each qubit as a
register slot such as `["q", 1]`. The header of the function defines the format
and the supported input. The export changes nothing in the IR. If the function
contains another operation, for example a QCO gate or a `qco.static` qubit from
an input with physical qubits, the export writes nothing, and the harness
reports the stage and exits with status 1.

`pbc_to_qiskit.py` reads such a file. Run it with the Python of `.venv`:

```bash
.venv/bin/python PBC_Harness/pbc_to_qiskit.py PBC_Harness/outputs/layers-output.pbc.json \
  [--layers=inline] [--qpy <file>]
```

It prints the circuit and a summary: the number of rotations for each angle
exponent `k` (for `k = 3`, the T count), the number of measurements, and the
number of layers. `--qpy` also saves the circuit as QPY. In Python,
`load_circuit(<file>)` returns the circuit, with the stage in
`circuit.metadata`. Each layer is between barriers on all qubits, which
`Operator` ignores; `layers="inline"` adds the members without barriers.

The PBC rotation `P_φ = exp(−iPφ)` is `PauliProductRotationGate(P, 2φ)`. Qiskit
Pauli labels are little-endian, so the script reverses the product: `ZX` on
`q[1], q[0]` is the label `XZ` on the qubits `[q[1], q[0]]`, and the drawing
shows `R_XZ` with `q[1]` as argument 0. Qiskit reduces the global phase modulo
2π, so a small negative rounding residue such as `-4.4e-16` shows as `2π`.

For the `clifford-t` program, the circuit of the `pbc` stage without its
measurements has the same `Operator`, including global phase, as the input
program without its measurements. The summary of the `layers` stage reports six
π/8 rotations in two layers, and those of the `reduced` and `mcr-merge` stages
report four in two layers.

## OpenQASM circuits

`--emit=qasm` writes each stage as an ordinary gate circuit in OpenQASM 3, so
that tools that share no code with the harness can check it. Unlike the JSON
circuits, the file contains no Pauli product rotations, only standard gates and
measurements.

The pass `pbc-to-qco` (`Conversion/PBCToQCO.h`, `pbc::createPBCToQCO()`) is the
reverse direction of `qco-to-pbc`. It replaces each `pbc.ppr` and `pbc.ppm` with
QCO gates: a Clifford `V` that maps the product to `Z` on its last non-`I` qubit
(`h` for `X`, `sdg` and `h` for `Y`, then CNOTs onto that qubit), the rotation
or `qco.measure` there, and `V†`. A rotation with `k = 1`, `2`, or `3` becomes
`z`, `s` or `sdg`, or `t` or `tdg` with a `qco.gphase`, so the lowering of a
Clifford+T program is a Clifford+T circuit with one T gate for each π/8
rotation; `k ≥ 4` becomes `rz`. The output keeps the unitary, including global
phase, and each measurement keeps its outcome distribution and post-measurement
state. The pass does not lower `pbc.layer` and fails with a diagnostic before
any change; run `pbc-inline-layers` first. The pass description in
`Conversion/PBCToQCO.td` is the reference.

The harness exports a copy of each stage, because the translation consumes its
module. For a PBC stage, the copy runs `pbc-inline-layers`, `pbc-to-qco`, and
`normalize-global-phases`; every stage after `qc` then runs `qco-to-qc`, and
`qc::translateQCToOpenQASM3` writes `outputs/<stem>-output.qasm`. If a step
fails, the harness reports the stage and exits with status 1. The lowered
circuits are not optimized: in the `absorbed`, `layers`, `reduced`, and
`mcr-merge` stages, a measurement of `X` becomes `h`, `measure`, `h`, for
example.

Qiskit 2.6.2 cannot load the files unchanged with `qasm3.loads_experimental`,
and the alternative importer `qasm3.loads` needs `qiskit_qasm3_import`, which
`.venv` does not install. Two statements are valid OpenQASM 3 but rejected:

- The header `OPENQASM 3;`: the importer expects `OPENQASM 3.0;`
  (`QASM3ImporterError: 'errors during parsing'`, "expected FLOAT_NUMBER").
- The global phase as a top-level `gphase(θ);` statement (`QASM3ImporterError:`
  `'this statement is not yet handled during OpenQASM 3 import: GPhaseCall(...)'`).

Reproducer:
`qasm3.loads_experimental('OPENQASM 3; include "stdgates.inc"; qubit[1] q; gphase(0.5);')`
fails, and succeeds after both changes. Before loading, replace the header and
remove the `gphase` statements, and add their angles to
`QuantumCircuit.global_phase`. Remove these steps when `loads_experimental`
accepts both statements. `load_lowered_qasm` in
`Verification/circuit_creation.py` does this.

For the `clifford-t` program, the circuits of all stages load this way. The
`pbc` stage without its measurements has the `Operator` of the `qc` stage,
including global phase. The `absorbed`, `layers`, `reduced`, and `mcr-merge`
stages measure in the middle of the circuit and change the unitary by design,
but have the outcome distribution of the `qc` stage. Their T counts are 6, 6, 4,
and 4.

## Verification

`Verification/circuit_creation.py` checks the `pbc` stage of the harness against
Qiskit on chosen OpenQASM programs. For each program, it runs
`synthesize_clifford_t.py`, runs the harness stages up to `pbc` on
`inputs/<name>-synthesized.qasm` in its own process, and compares three circuits
pairwise:

| Circuit     | Source                                                                                   |
| ----------- | ---------------------------------------------------------------------------------------- |
| `reference` | The synthesized program, as Qiskit reads it                                              |
| `json`      | The circuit JSON export, read with `pbc_to_qiskit.py`                                    |
| `qasm`      | The OpenQASM export, read with the workaround of [OpenQASM circuits](#openqasm-circuits) |

The script runs the harness through the Python module `_pbc_harness`
(`Python/module.cpp`, built with nanobind). Its function
`export_stage(qasm, stage="pbc")` runs the same code as `pbc-simple-setup`
(`Runtime/pipeline.h` and `Runtime/stage_export.h`), but reads the program from
a string and writes nothing to `outputs`. It raises `ValueError` for a stage
that is not a PBC stage and `RuntimeError` with the MLIR diagnostics if a step
fails. The module links the static MLIR libraries of the build into a shared
library, so the build needs position-independent code, and it must match the ABI
of the Python that imports it. Configure `build/release` with these options in
addition to the ones above, as the task `pbc: configure` does; changing the
first one rebuilds the tree once:

```bash
cmake --preset release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DMQT_BUILD_PBC_HARNESS_PYTHON=ON -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset release --target pbc-harness-python
```

The module stays in `build/release/PBC_Harness/Python`; `--module-dir` selects
another directory. Run the script as a module from the repository root, so that
`PBC_Harness` is importable:

```bash
.venv/bin/python -m PBC_Harness.Verification.circuit_creation \
  [-O <level>] [--seed <n>] [--save <dir>] [<file>...]
```

Without files, it checks every program in `inputs`, as the synthesis does.
`--save` also writes the two exports of each program to `<dir>`. The script
prints the verdict of each pair and exits with status 1 if a pair differs or the
harness fails, and with 2 if it cannot import `_pbc_harness`. The launch config
`pbc verification (all inputs)` in `.vscode/launch.json` builds the module with
the task `pbc: build python module` and then runs the script on all inputs under
the Python debugger.

`Verification/circuit_comparison.py` compares two circuits in two steps. First,
the registers and the final measurements must be equal: which qubit each final
`measure` reads and which classical bit it writes. A Qiskit
`PauliProductMeasurement` is decomposed for this; a `+Z` measurement on one
qubit becomes a `measure`, and any other product changes the basis back after
its `measure`, so that `measure` is not final. Second, the unitaries of the
gates before the final measurements must be equal up to global phase, both in
MQT QCEC and with Qiskit's `Operator`. The verdict also says whether Qiskit
finds the global phases equal. QCEC runs in its own environment
(`Verification/qcec_circuit_comparison.py`, `uv run --script`), because the
released `mqt.qcec` needs the released `mqt-core`, which conflicts with the
development build in `.venv`. Thus the check needs `uv` on `PATH`, and its first
run downloads the packages. If QCEC cannot run, because `uv` is missing or
cannot install the packages, the verdict says `QCEC: not run` with the reason,
and the Qiskit check decides alone. If QCEC runs and fails, the pair fails with
the QCEC error.

The pattern of failing pairs shows where a defect is, and the script prints it:

| Failing pairs                         | Defect                                                                                        |
| ------------------------------------- | --------------------------------------------------------------------------------------------- |
| `reference/json` and `reference/qasm` | Before both exports: OpenQASM import, `qc-to-qco`, `qco-to-pbc`, or `normalize-global-phases` |
| `reference/json` and `json/qasm`      | Circuit JSON export or `pbc_to_qiskit.py`                                                     |
| `reference/qasm` and `json/qasm`      | OpenQASM export: `pbc-to-qco`, `qco-to-qc`, or the translation to OpenQASM 3                  |

Only the `pbc` stage keeps the unitary of the program. The `absorbed`, `layers`,
`reduced`, and `mcr-merge` stages measure in the middle of the circuit and keep
only the outcome distribution, so `compare_circuits` raises `ValueError` for
them. Programs with resets, classical control, or physical qubits such as `$0`
fail in the harness, and the script reports its diagnostic. `Operator` needs
memory that grows as `4^n` for `n` qubits, so keep the programs to about 12
qubits.

## Rotation pipelines

Benchmarks of the layer optimizations start from a list of π/8 rotations, such
as the circuits of the MCR compiler (Mori, Hakoshima, and Fujii,
arXiv:2509.20052), not from an OpenQASM program. The function
`run_rotation_pipeline` of `_pbc_harness` (`Runtime/rotation_pipeline.h`) builds
a PBC program from such a list, runs an MLIR pass pipeline on it, and returns
the result. It needs no OpenQASM translation, `qco-to-pbc`, or Clifford
absorption, and it writes no file:

```python
result = _pbc_harness.run_rotation_pipeline(
    ["+ZZ", "-XY", "+YX"], pipeline="pbc-mcr-sweep{rounds=3 padding-attempts=2}"
)
result.rotations_per_exponent  # {3: 3}: the number of rotations for each k of π/2^k
result.circuit_json  # the result in the format of pbc_to_qiskit.py
result.seconds  # the time of the pass run alone
```

Each rotation is a string `+P` or `-P`. `P` has one letter `I`, `X`, `Y`, or `Z`
for each qubit, at least one of them not `I`, and letter `i` acts on qubit `i`.
All products have the same length, which is the number of qubits. `+P` is the
rotation `exp(−iπ/8·P)`, that is `pbc.ppr P pi_8`, and `-P` is `exp(iπ/8·P)`.
Other angles and measurements are not supported. The authors' files write `_`
for `I`; the caller converts it.

The program is the entry function `@main` without arguments or results. It
allocates each qubit with `qco.alloc`, applies the rotations in list order, each
on the qubits whose letter is not `I`, and ends each qubit at `qco.sink`. The
program is flat and in PBC normal form, so the layer optimizations accept it
without `pbc-group-layers`, and because the qubits end without a measurement,
the passes may absorb the Clifford rotations of their merges and splits. The
absorbed Clifford rotations then disappear at the sinks: the result equals the
input only up to a Clifford operation after the rotations. To check a result,
test that the operator of the input times the inverse of the operator of the
result is a Clifford operator, for example with Qiskit's
`Clifford.from_operator`. In the circuit JSON, qubit `i` is the register `q<i>`
of size one.

`pipeline` is an MLIR textual pass pipeline on `builtin.module`, such as
`pbc-reduce-layers` or `pbc-group-layers,pbc-mcr-merge{rewrites=standard}`. It
can use the passes of `Transforms/Passes.td`, `Conversion/QCOToPBC.td`, and
`Conversion/PBCToQCO.td`, `canonicalize`, and `cse`. The empty string runs no
pass. The pipeline must leave a PBC program in normal form, flat or in layers.

`seconds` is the wall-clock time of the pass run alone, on one thread and
without the verifier of the pass manager, as the authors' compiler is
single-threaded. It does not include building, checking, or exporting the
program. After the run, the function checks the result with the MLIR verifier,
`pbc::verifyNormalForm`, which runs `qco::verifyLinearity`, and
`pbc::verifyLayers`. The result also has `num_layers` and `num_layer_ops` from
`pbc::summarizeLayers`, `statistics` with the statistics of the top-level passes
as `{"<pass>.<statistic>": value}`, and, with `emit_ir=True`, the IR as text in
`ir`. The statistics are nonzero only in builds with `LLVM_ENABLE_STATS`, as for
`--statistics` of `pbc-simple-setup`.

The function raises `ValueError` for an invalid rotation list or pipeline text,
with the reason. For an invalid option value, such as `rounds=x`, the message
names only the pass and its options: the MLIR option parser prints the reason to
stderr. A pass that checks its options when it runs, such as `pbc-mcr-merge` for
`rewrites`, raises `RuntimeError` instead. The function raises `RuntimeError`
with the MLIR diagnostics if a pass fails, if the result fails a check, or if
the export fails. A diagnostic at rotation `i` (counted from 1) has the location
`<rotations>:<i>:1` and shows the rotation. Each call uses its own MLIR context
and releases the GIL while it runs.

## MCR benchmark

`Benchmark/mcr_comparison.py` compares the MCR passes of the harness with the
MCR compiler of Mori, Hakoshima, and Fujii (arXiv:2509.20052) on the circuits of
the authors' _circuit unoptimization_. Such a circuit is the rotation `+Z⋯Z`
with inserted identities, so its optimal π/8 count (T count) is 1. The benchmark
reports the T count, the T depth, and the compile time of each compiler, and it
checks each result exactly. `.agent/plans/pbc-mcr-benchmark.md` records the
design and the results.

The authors' code is not part of this repository; their repository has no
license. It needs Python 3.11, numpy 1.26, and Qiskit < 2, so it runs in its own
environment. Clone [yforest-osaka/mcr](https://github.com/yforest-osaka/mcr)
next to the repository root (the default of `--mcr-root` is `../mcr`) and make
its environment with `uv sync` there. The Rust build of FastTODD in their
repository is not needed. The benchmark also needs the module `_pbc_harness`
(see [Verification](#verification)):

```bash
git clone https://github.com/yforest-osaka/mcr ../mcr
(cd ../mcr && uv sync)
.venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison --mcr-root ../mcr \
  --dataset published --swap with --qubits 2-4 --samples 10
```

The script runs these variants on each circuit; `--variants` selects a subset:

| Variant            | Runs                                                       |
| ------------------ | ---------------------------------------------------------- |
| `authors-loop`     | `optimize_data_loop`: seven sweeps, no identity padding    |
| `authors-full`     | `full_optimization(max_iter=n)`, as their `benchmark.py`   |
| `pbc-sweep`        | `pbc-mcr-sweep{rounds=3}`: the same seven sweeps           |
| `pbc-sweep-padded` | `pbc-mcr-sweep{rounds=3 padding-attempts=n}`               |
| `pbc-merge`        | `pbc-mcr-merge`                                            |
| `pbc-merge-padded` | `pbc-mcr-merge{rewrites=standard,endpoint,padded}`         |
| `pbc-merge-sweep`  | `pbc-mcr-merge`, then the pass of `pbc-sweep-padded`       |
| `pbc-reduce`       | `pbc-reduce-layers`: merging without MCR                   |

`n` is the number of qubits. The paper states no setting; the authors'
`benchmark.py` uses `max_iter = n`, and the script has no option to change it,
so both sides use the same settings. The harness variants run in the process of
the script through `run_rotation_pipeline`. The authors' variants run in their
environment through the adapter `Benchmark/mcr_authors.py`, which the script
starts once for each variant, dataset, and number of qubits with
`<mcr-root>/.venv/bin/python -I` (`--mcr-python` selects another interpreter).
Both compilers get the same rotation list: the script reads each file with its
own parser, which converts `_` to `I`, the adapter with the authors' loader, and
a row fails if the two input counts differ.

`--dataset published` (the default) reads the authors' published dataset,
`<mcr-root>/mcr_compiler/circuit_data/{with_swap,without_swap}/<n>/<i>.txt` for
`n = 2, …, 9`, 100 circuits each; `with_swap` is the data of Table 1 of the
paper and `without_swap` that of Table 2. `--swap` selects one of them (default:
both), `--qubits` the numbers of qubits, such as `2-4,7`, and `--samples` the
first circuits of each `n`. The adapter also makes fresh circuits with the
authors' generator, in the same layout:

```bash
../mcr/.venv/bin/python -I PBC_Harness/Benchmark/mcr_authors.py generate \
  --qubits 5 --samples 100 --seed 0 [--iterations 25] [--swap with] --output-dir <dir>
.venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison --dataset <dir>
```

Sample `i` seeds Python's `random` and `numpy.random` with `seed + i`, so the
same seed gives the same files. `--iterations` defaults to `n²`, as in the
authors' `main.py`. `<dir>/manifest.json` records the parameters, the seeds, the
start program, the authors' revision, and the samples for which the generator
found no identity to insert; it has one entry for each `n` generated into the
directory.

Each run writes three files to its output directory, by default
`PBC_Harness/benchmark_runs/<UTC time>`, which is excluded from Git locally
through `.git/info/exclude`:

- `results.csv`: one row for each circuit and variant, with `t_before` and
  `t_after` (the π/8 counts of input and result), `depth_after` (the number of
  fixed-point layers of the result; the authors' result is grouped with
  `pbc-group-layers`), `seconds`, `verified`, `input_verified`, the pass
  statistics of the harness as JSON, and `status`, which is `ok` or the reasons
  of a failure.
- `summary.md`: for each dataset, `n`, and variant, the mean, minimum, and
  maximum of `t_after`, the mean reduction rate
  `100·(t_before − t_after)/(t_before − 1)` (computed for each circuit and then
  averaged, as `benchmark.py` does), the circuits at the optimum, the mean T
  depth, the median and maximum time, and the build of the times. For each
  compared pair, it counts the circuits where the first variant leaves fewer,
  equally many, or more π/8 rotations.
- `manifest.json`: the command line, the revisions of both repositories, the
  build type and C++ flags of the harness build, the versions of both
  environments, and the CPU model.

`--dump-mismatches` also writes, for each circuit where a compared pair differs,
the input, the outputs of both variants, and the IR of the harness results to
`<output dir>/mismatches/<dataset>/<n>/<circuit>/`. It skips the pairs with
`pbc-reduce`, which differ on almost every circuit because that pass applies no
MCR.

The check is exact. The harness moves the Clifford rotations of its merges
behind the π/8 rotations and removes them at the end, so its result `R` must
satisfy `R0·R⁻¹ ∈ Clifford`, where `R0` is the program before unoptimization
(`+Z⋯Z`, or the start program of the manifest). The authors move them to the
front, so their result must satisfy `R⁻¹·R0 ∈ Clifford`. `equal_up_to_clifford`
in `Verification/circuit_comparison.py` builds both operators by multiplying
sparse Pauli matrices and checks the remainder with Qiskit's
`Clifford.from_operator`. It needs dense matrices, whose cost grows as `4^n`:
for `n = 8`, one check takes about 0.2 s for a result with one rotation and 1.2
s for one with 767 rotations, and for `n = 9` about five times as long, so
`--verify-max-qubits` defaults to 8. Separately, up to
`--verify-input-max-qubits` (default 6), the script checks that each input
equals `R0` up to global phase, which validates the reading of the dataset and
the rotation convention. A failed check marks the row; the script continues and
exits with status 1. It exits with status 2 if it cannot start, for example
without `_pbc_harness` or the authors' Python.

`--repeat r` runs each variant `r` times on each circuit, reports the median
time, and fails a row whose counts differ between the runs. The time is that of
the optimizer alone: the timed pass run of `run_rotation_pipeline`, and
`time.perf_counter()` around the authors' `optimize_data_loop` or
`full_optimization`, without reading, converting, or the PyZX compilation of the
Clifford part that the times of their `benchmark.py` include. The harness times
come from the `release` build, which keeps assertions (`-UNDEBUG` from LLVM's
CMake) and LLVM statistics on; the authors' times from CPython. Compare them
only with these limits in mind.

## Performance

The times of `Benchmark/mcr_comparison.py` vary by several percent or more on a
desktop machine, and they do not say which function costs the time.
`Benchmark/mcr_profile.py` counts the instructions of a pass instead, which
repeat to about 1 in 10⁵, and runs single circuits for a profiler. It needs
Linux, `perf`, and the module `_pbc_harness` (see
[Verification](#verification)); callgrind and DHAT come with Valgrind. The
target `pbc-harness-python` keeps the symbols of the module, so profilers can
name its functions.

To evaluate a change to a pass:

1. **Record a baseline** before the change:

   ```bash
   .venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --output-dir <before>
   ```

2. **Find the cost,** if the change aims at performance. Look at the growth with
   the input in `<before>/summary.md`, then
   [profile single circuits](#profiling-one-circuit).
3. **Change one thing,** build `pbc-harness-python`, and run the
   [tests](#tests).
4. **Compare:**

   ```bash
   .venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --baseline <before>
   ```

   The results must be identical unless the change is meant to alter them, and
   the instruction count of a performance change must fall.
5. **Confirm the time** of a performance change on an idle machine with the E5
   command of `.agent/plans/pbc-mcr-benchmark.md`. Fewer instructions do not
   prove less time: a change can add cache misses.
6. **Record** the outcome of a performance change in
   `.agent/plans/pbc-mcr-performance.md`: workload, revision, both numbers, and
   limits.

### Counting instructions

`count` runs the first five published circuits with MCR-SWAP for `n = 6` to 9
with `pbc-sweep`, `pbc-merge`, and `pbc-reduce`, which takes about 15 seconds.
`--dataset`, `--qubits`, `--samples`, and `--variants` select other circuits and
variants, as for `mcr_comparison.py`, but only the variants of the harness can
run, and `published` means the circuits with MCR-SWAP. Give the same selection
to the baseline and to the comparison. Generated circuits for `n = 10` to 12
show the growth better; use them for performance work:

```bash
../mcr/.venv/bin/python -I PBC_Harness/Benchmark/mcr_authors.py generate \
  --qubits <n> --samples 20 --seed 0 --swap with --output-dir <dataset>
.venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --dataset <dataset>
```

Each run is a process of its own under `perf stat`, and several run at the same
time. The count covers the call of `run_rotation_pipeline`, that is building the
program, the passes, the checks, and the export, but not the start of Python.
The output directory, by default `PBC_Harness/benchmark_runs/<UTC time>`, gets:

- `counts.csv`: one row for each circuit and variant, with the number of input
  rotations, the instructions, the T count, the T depth, the pass statistics, a
  hash of the circuit JSON, and `status`, which is `ok` or the reason of a
  failure.
- `summary.md`: the means for each `n` and variant, and for each variant and
  dataset the exponent `b` of the fit `instructions ≈ a·N^b`, where `N` is the
  number of input rotations. With `--baseline`, also the comparison.
- `manifest.json`: the command line, the revision and build settings of the
  module, the versions of Python and `perf`, and the CPU model.

The comparison lists each circuit whose T count, T depth, statistics, or circuit
differs. A different circuit makes the exit status 1 unless
`--allow-result-changes` is given. A higher cost does not, because it can be
intended. The exit status is also 1 if a run fails, and 2 if `count` cannot
start.

A cost counts as changed from 1 %. The passes use hash tables with pointer keys,
and a new build moves the addresses, so counts change a little without a real
cause: moving the heap alone changed single circuits by up to 1.3 %. Trust the
rows of the table, which add up several circuits, more than a single circuit,
and treat a change of 1 to 2 % as uncertain. An edit of `mcr_profile.py` also
moves the heap, so record a new baseline after it. Compare only runs from the
same machine and toolchain; the comparison names differences in the CPU, Python,
and the build settings.

On WSL2, `/usr/bin/perf` is a wrapper that fails if no package matches the
kernel. `count` takes the first program that works of `--perf`, or else of
`perf` on `PATH` and the newest `/usr/lib/linux-tools/*/perf`. The manifest
records the one it used; that is `<perf>` below.

### Profiling one circuit

`run` runs one variant on one circuit file `<circuit>`, such as
`../mcr/mcr_compiler/circuit_data/with_swap/9/1.txt`, and prints the results as
JSON. `--repeat` repeats the run for more samples. Choose the tool by the
question:

```bash
# Own cost of each function, for large circuits
<perf> record -F 999 -o perf.data .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
<perf> report -i perf.data --no-children

# Callers, call counts, and inclusive cost, for n up to about 10
PYTHONMALLOC=malloc valgrind --tool=callgrind --callgrind-out-file=callgrind.out \
  --toggle-collect='mlir::PassManager::run(*' .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
kcachegrind callgrind.out

# Allocations; open the file in Valgrind's dh_view.html
PYTHONMALLOC=malloc valgrind --tool=dhat --dhat-out-file=dhat.json .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
```

`perf` cannot follow the calls in this module, so use it only for the own cost.
Its report and that of DHAT include the start of Python, with libraries such as
OpenBLAS that Qiskit loads; callgrind collects only the pass run. For `n = 6`,
callgrind takes about half a minute and DHAT about one minute.

To read a profile:

- A high share alone is not a defect. Look for work that repeats without need: a
  call count that grows with the number of steps although its input barely
  changes, or a computed field that no caller reads.
- Check whether an expensive call sits inside an `assert`. The release build has
  assertions on, so their cost is part of every number.
- Before writing the full change, estimate its gain with a prototype that skips
  the suspected work.

## Tests

`pbc-simple-setup` registers the dialect and runs the passes in its `absorbed`,
`layers`, `reduced`, and `mcr-merge` stages. The unit tests need
`BUILD_MQT_CORE_TESTS`, which is on by default when MQT Core is the top-level
project. Build and run them from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
```

To run a subset, call the test binary directly with a GoogleTest filter:

```bash
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*Layer*'
```

The tests of `pbc_to_qiskit.py`, of the module `_pbc_harness`, of the
verification helpers, of the MCR benchmark driver, and of the instruction counts
use pytest:

```bash
.venv/bin/python -m pytest PBC_Harness/test
```

`test_pbc_harness_python.py` imports the module from
`build/release/PBC_Harness/Python` and is skipped if it is not built there. A
module that exists but cannot be loaded, for example one built for another
Python, fails the tests instead. These tests compare circuits with Qiskit only,
because QCEC needs `uv` and can download packages. `test_mcr_benchmark.py` skips
its pipeline tests in the same way; it does not need the authors' environment.
`test_mcr_profile.py` skips its test of `count` also without a `perf` that can
count instructions.

## Editor and lint setup

The harness libraries and tests are unity builds, so
`build/release/compile_commands.json` has one entry for each
`Unity/unity_*_cxx.cxx` file and none for the harness sources. clangd then finds
no compile flags for a harness file. Keep a `PBC_Harness/.clangd` with the
include directories of the build; it holds paths of one machine, so Git ignores
it:

```yaml
CompileFlags:
  Add:
    - -std=c++20
    - -I<repository>/mlir/include
    - -I<repository>/build/release/mlir/include
    - -I<repository>/PBC_Harness
    - -I<repository>/build/release/PBC_Harness
    - -isystem<LLVM prefix>/include
    - -DPBC_HARNESS_INPUT_DIR="<repository>/PBC_Harness/inputs"
    - -DPBC_HARNESS_OUTPUT_DIR="<repository>/PBC_Harness/outputs"
```

`uvx nox -s cpp-lint` does not build the harness and does not check its files.
For clang-tidy, derive a compile database with one entry for each harness source
from the unity entries, and run clang-tidy with the configuration of `mlir/`.
The root `.clang-tidy` asks for `const Value`, which the
[C++ rules](../AGENTS.md#c-and-mlir) forbid. Run from the repository root after
a build:

```bash
python3 - <<'PY'
import json, pathlib, re

build = pathlib.Path("build/release")
entries = []
for entry in json.loads((build / "compile_commands.json").read_text()):
    unity = entry["file"]
    if "/PBC_Harness/" not in unity:
        continue
    text = pathlib.Path(unity).read_text()
    for source in re.findall(r'#include "(.+/PBC_Harness/.+\.cpp)"', text):
        command = entry["command"].replace(unity, source)
        entries.append({**entry, "file": source, "command": command})
out = pathlib.Path("build/pbc-clang-tidy")
out.mkdir(exist_ok=True)
(out / "compile_commands.json").write_text(json.dumps(entries, indent=1))
PY
clang-tidy-23 -p build/pbc-clang-tidy --config-file=mlir/.clang-tidy \
  PBC_Harness/Transforms/MCRMerge.cpp
```
