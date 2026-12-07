# PBC harness verification script

Status: complete on 2026-12-07 (uncommitted at handoff). Covers the `pbc` stage
only; later stages are a follow-up.

## Goal and scope

`PBC_Harness/Verification/circuit_creation.py` checks the harness on chosen
OpenQASM programs. For each program it transpiles to Clifford+T with
`synthesize_to_clifford_t()`, runs the harness stages up to `pbc` in-process
through the nanobind module `_pbc_harness`, and compares three circuits pairwise
with `circuit_comparison.compare_circuits`: the synthesized program as Qiskit
reads it (`reference`), the circuit JSON export read with
`pbc_to_qiskit.load_circuit` (`json`), and the OpenQASM export lowered by
`pbc-to-qco` (`qasm`). It exits with 1 if a pair differs or the harness fails,
and with 2 if the module cannot be imported.

All three pairs are compared, because the pattern of failures locates a defect:
both reference pairs failing with `json/qasm` passing points before both
exports; failures of only the pairs with one export point to that export. The
script prints this location.

Only `pbc` keeps the unitary of the program. `absorbed`, `reduced`, and `layers`
keep only the outcome distribution (see `pbc-clifford-absorption.md`), so
`compare_circuits` raises `ValueError` for them. Inputs with resets, classical
control, or physical qubits (`$0`) fail in the harness, and the script reports
its diagnostic. `pbc-simple-setup` keeps its behavior; the module writes nothing
to `PBC_Harness/outputs`. `PBC_Harness/LOCAL_BUILD.md`, section "Verification",
is the user guide.

## Decisions

1. **nanobind.** The repository already uses it (`bindings/`), it is installed
   in `.venv` (3.1.0), and it is the successor of pybind11, which follows the
   Boost.Python design. Boost.Python would add a dependency that neither the
   repository nor the machine has. Upstream MLIR Python bindings are off in the
   installed LLVM and would need a rebuild of LLVM and bindings for each harness
   dialect, only to drive a fixed pipeline.

2. **One coarse function, text in, text out.**
   `export_stage(qasm, *, stage="pbc", simplify=False) -> StageExport` with the
   read-only members `circuit_json` and `qasm`, the contents of
   `<stage>-output.pbc.json` and `<stage>-output.qasm`. Each call creates its
   own `MLIRContext`, so no MLIR object crosses into Python. A
   `SourceMgrDiagnosticHandler` collects the diagnostics with their source
   lines; a failure raises `RuntimeError` with them. A stage that is not a PBC
   stage raises `ValueError`, because only PBC stages have a JSON export. The
   call releases the GIL.

3. **One pipeline for the CLI and the module.** The static library
   `PBCHarnessRuntime` (`Runtime/*.cpp`) holds the code that both run:
   `Runtime/pipeline.h` (`registerHarnessDialects`, `addStagePasses`,
   `runStages` with a per-stage callback), the text exports
   `exportCircuitJSONText` and `exportQasmText` in `Runtime/write_outputs.h`,
   and `exportStage` in `Runtime/stage_export.h`. `simple_setup.cpp` passes a
   callback that prints layer summaries and writes the files. The text exports
   report a failure as an MLIR diagnostic that names the stage; before, the CLI
   printed the same text as a plain line on stderr.

4. **RTTI boundary.** `stage_export.h` uses only `StringRef` and standard types.
   The module source (`Python/module.cpp`) includes nothing else from the
   harness, because nanobind needs RTTI and exceptions and the MLIR targets
   build without them.

5. **Opt-in build with position-independent code.**
   `-DMQT_BUILD_PBC_HARNESS_PYTHON=ON` adds `PBC_Harness/Python`, which finds
   Python and nanobind as `cmake/ExternalDependencies.cmake` does (unless the
   MQT Core bindings already did) and links with `--exclude-libs,ALL`, as
   `bindings/CMakeLists.txt` does. The module links the static MLIR libraries
   into a shared library, so it needs `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`;
   configuration fails with a message without it. `Python_EXECUTABLE` selects
   the `.venv` interpreter, so the ABI matches. The module stays in
   `build/release/PBC_Harness/Python`; the script takes `--module-dir`.

6. **Comparison semantics.** `compare_circuits` decomposes
   `PauliProductMeasurement`, splits off the final measurements as
   `(qubit, clbit)` pairs with a backward scan, and raises `ValueError` if a
   `measure` remains. It then requires equal register layouts and equal
   measurement maps (otherwise stripping the measurements would hide a wrong
   `cbit.store` index), and finally QCEC and Qiskit's `Operator` must both
   accept the unitary parts up to global phase. It runs both checks and reports
   both verdicts. Only if QCEC is unavailable (`QCECUnavailableError`: `uv`
   missing or unable to make the script environment) does the verdict say
   `QCEC: not run` and Qiskit decide alone; a QCEC check that runs and fails
   fails the pair. The script prints a JSON object whenever it runs, so missing
   JSON output tells the two apart. Qiskit also reports whether the global
   phases are equal, because QCEC reported `equivalent_up_to_global_phase` for
   operators that Qiskit found exactly equal. QCEC 3.12 cannot replace the
   stripping: its measurement deferral refuses every PPM other than single-qubit
   `+Z`, because Qiskit's PPM definition acts on the qubit after the `measure`.

7. **Script structure.** Run with `python -m` from the repository root, so
   `PBC_Harness` imports as an implicit namespace package; the new files carry
   the `implicit-namespace-package` file exception. `load_lowered_qasm` holds
   the Qiskit 2.6.2 workaround for `OPENQASM 3;` and top-level `gphase`, with
   the reproducer and removal condition in its docstring.

The old `circuit_comparison.py` crashed on every measured circuit (`Operator`
raises on `measure`), hid a fidelity check behind `except Exception: pass`, and
ran each check twice; the QCEC helper lacked its PEP 723 block, so QCEC never
ran. The rewrite replaces it. `synthesize_to_clifford_t()` now returns the
written paths.

### Departures from the accepted plan

- There is no `CMakeUserPresets.json`, and a user preset cannot reuse the name
  `release`. The PIC and Python options go into the configure command, as
  documented in `LOCAL_BUILD.md`.
- "A hand-edited reference file makes the script exit with 1" cannot happen: the
  script re-synthesizes the file, and the reference and the harness read the
  same text. The exit status was checked instead with a stand-in module that
  injects a defect (see Validation).

## Validation

Local, on 2026-12-07, clang 23, Qiskit 2.6.2, QCEC 3.12 through `uv`:

```bash
cmake --build --preset release --target pbc-simple-setup pbc-harness-python pbc-harness-unittests
ctest --preset release -L pbc-harness           # 1/1 passed
.venv/bin/python -m pytest PBC_Harness/test     # 46 passed
.venv/bin/python -m PBC_Harness.Verification.circuit_creation example.qasm
```

- `pbc-simple-setup --input=example-synthesized.qasm --emit=json,qasm,file` with
  `--stage=layers` and `--stage=pbc`, and
  `--program=clifford-t --stage=layers --simplify --emit=json,qasm,file,stdout`:
  output files, stdout, and stderr byte-identical before and after the refactor,
  also after the switch to PIC.
- `export_stage` on the synthesized example equals the CLI files for `pbc` and
  `layers`; an `rx` gate raises `RuntimeError` with the `qco-to-pbc` diagnostic
  and its source line; `stage="qco"` raises `ValueError`.
- Example: all three pairs pass, equal including global phase. Negative control
  (sign of the π/8 rotation in the JSON flipped): QCEC `not_equivalent`, Qiskit
  not equal. The `absorbed` JSON raises the mid-circuit `ValueError`.
- With a stand-in module (`--module-dir`) that changes the program before the
  harness, the script reports the defect before both exports and exits with 1;
  with one that flips a sign in the JSON only, it reports the JSON export and
  exits with 1. A missing module exits with 2. A reset fails in the harness with
  its diagnostic.
- `PBC_Harness/test/test_pbc_harness_python.py` (pytest) covers the module and
  the Qiskit side of the comparison without QCEC: both exports keep the
  measurement map and the unitary, including global phase; `absorbed` raises the
  mid-circuit `ValueError`; `ValueError` and `RuntimeError` of `export_stage`.
  It finds the module with `pytest.importorskip` in
  `circuit_creation.DEFAULT_MODULE_DIR`, so it is skipped if the module is not
  built; pytest 9 skips only `ModuleNotFoundError`, so a module that exists but
  cannot be loaded fails the tests. Checked: 46 passed with the module, the five
  new tests skipped without it, and an `ImportError` for a corrupt file.
- The launch config `pbc verification (all inputs)` (`.vscode/launch.json`,
  local) builds the module (task `pbc: build python module`) and runs the script
  under debugpy; the task `pbc: configure` passes the module options.
- `ruff check`, `ruff format`, the pinned `ty` hook, `clang-format`, `rumdl`,
  `cmakefmt`, and the repository's C++ style hooks pass on the changed files.
  clang-tidy (`mlir/.clang-tidy` for the runtime, the root configuration for the
  module) reports nothing new, apart from warnings inside nanobind's `NB_MODULE`
  macro; the pre-existing anonymous-namespace and loop warnings in
  `write_outputs.cpp` remain.

## Follow-ups

- **Later stages.** Compare outcome distributions instead of unitaries: after
  decomposition, replace each `measure q → c` with a CNOT from `q` onto a fresh
  ancilla for `c` (deferred measurement; valid because the harness has no
  classical feed-forward), compute the exact ancilla probabilities with
  `Statevector`, and compare them with a tolerance near `1e-9`. This works for
  every stage, including `pbc`, and is the Python counterpart of the C++
  `OutcomeSimulator` oracle. QCEC 3.12 cannot do it (decision 6).
- **Size limit.** `Operator` and `Statevector` grow as `4^n` and `2^n`. Above
  about 12 qubits, rely on QCEC alone.
