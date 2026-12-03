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

To build the harness with `-DMQT_BUILD_PBC_HARNESS=ON`, `pbc: configure` task is
run.

`pbc-simple-setup` translates a qasm program to the QC dialect and then runs the
stages up to the one that `--stage` selects. Each stage starts from the IR of
the stage before it:

| `--stage`      | Passes of the stage                          | Output stem |
| -------------- | -------------------------------------------- | ----------- |
| `qc` (default) | canonicalize and CSE, only with `--simplify` | `qc`        |
| `qco`          | `qc-to-qco`                                  | `qco`       |
| `pbc`          | `qco-to-pbc`, `normalize-global-phases`      | `pbc`       |
| `absorbed`     | `pbc-absorb-clifford-rotations`              | `absorbed`  |

`--emit` takes a comma-separated list of outputs:

| Value              | Output                                                                               |
| ------------------ | ------------------------------------------------------------------------------------ |
| `stdout` (default) | IR of the last stage on stdout                                                       |
| `file`             | IR of each stage that ran in `outputs/<stem>-output.<dialect>.mlir`                  |
| `dot`              | `view-op-graph` Graphviz graph of each stage that ran in `outputs/<stem>-output.dot` |

`<dialect>` is `qc`, `qco`, or `pbc`; the `absorbed` stage writes
`absorbed-output.pbc.mlir`. Before the first stage, the harness deletes the
`.mlir`, `.dot`, and `.png` files of all stages, so `outputs` contains only the
files of the current run. If a stage fails, the files of the stages before it
remain. Files always go to `PBC_Harness/outputs`. It is excluded from Git
locally through `.git/info/exclude`.

`.vscode/launch.json` has one launch config for each stage: QC, QCO, PBC, and
PBC absorbed. Each one builds the harness, runs it under `gdb` with
`--simplify --stage=<stage> --emit=stdout,file,dot`, and then runs the task
`pbc: render op graphs`. That task converts each `.dot` file in `outputs` to a
`.png` with `dot` and then deletes the `.dot` file. If `dot` fails, the `.dot`
file remains.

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
or Clifford rotation is inside a region, such as a `qco.if` branch, and it fails
after a partial rewrite if an operation that it cannot move past, such as a QCO
gate or a function result, blocks a rotation. The pass description in
`Transforms/Passes.td` is the reference.

`pbc-simple-setup` registers the dialect and runs the pass in its `absorbed`
stage. The unit tests need `BUILD_MQT_CORE_TESTS`, which is on by default when
MQT Core is the top-level project. Build and run them from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
```

To run a subset, call the test binary directly with a GoogleTest filter:

```bash
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*NormalForm*'
```
