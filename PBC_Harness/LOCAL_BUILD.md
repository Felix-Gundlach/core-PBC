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

`pbc-simple-setup` translates a qasm program to the QC dialect. `--emit` selects
what it writes:

| Argument                  | Output                                                    |
| ------------------------- | --------------------------------------------------------- |
| `--emit=stdout` (default) | IR on stdout                                              |
| `--emit=file`             | IR in `outputs/qc-output.qc.mlir`                         |
| `--emit=dot`              | `view-op-graph` Graphviz graph in `outputs/qc-output.dot` |

Files always go to `PBC_Harness/outputs`. It is excluded from Git locally
through `.git/info/exclude`.

Two flags change the IR before it is written:

| Argument         | Effect                                                         |
| ---------------- | -------------------------------------------------------------- |
| `--simplify`     | Runs canonicalize and CSE on the QC IR                         |
| `--lower-to-qco` | Runs `qc-to-qco` after `--simplify`                            |

All launch configs in `.vscode/launch.json` build the harness first, then run it
under `gdb`.

`pbc: render qc op graph` and `pbc: render qco op graph` convert the `.dot` file
of their stage to a `.png` in `outputs` with `dot` and open the image in VS
Code. `pbc: render op graph` asks which of the two to render.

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
`i`. Both operations use QCO's linear qubit semantics, so one function can mix
QCO and PBC operations, and `qco::verifyLinearity` applies unchanged. The
TableGen descriptions in `IR/PBCDialect.td` and `IR/PBCOps.td` are the reference
for the syntax and semantics.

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

`pbc-simple-setup` registers the dialect. The unit tests need
`BUILD_MQT_CORE_TESTS`, which is on by default when MQT Core is the top-level
project. Build and run them from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
```

To run a subset, call the test binary directly with a GoogleTest filter:

```bash
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*NormalForm*'
```
