# Pass pipelines on Pauli rotation lists from Python

Status: complete. Validated locally; no hosted CI builds the harness. Required
by [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md). The items under
[Limitations and follow-ups](#limitations-and-follow-ups) are open.

## Outcome and scope

Benchmarks of the layer optimizations start from a list of non-Clifford
rotations, not from a gate circuit. The dataset of the MCR compiler (Mori,
Hakoshima, and Fujii, arXiv:2509.20052) stores each program as one signed Pauli
product per line, and each line is one π/8 rotation. Before this change, the
harness read only OpenQASM, so such a list had to become a gate circuit and pass
`qco-to-pbc` and Clifford absorption before it reached the pass under test.
These steps added cost to every run and recovered the same list.

The Python module `_pbc_harness` now has a second function:

```python
result = _pbc_harness.run_rotation_pipeline(
    ["+ZZ", "-XY", "+YX"], pipeline="pbc-mcr-sweep{rounds=3 padding-attempts=2}"
)
result.rotations_per_exponent  # {3: 3}
result.circuit_json  # the result in the pbc-harness-circuit format
result.seconds  # time of the pass run alone
```

It builds a PBC program from the list, runs an MLIR pass pipeline on it, checks
the result, and returns the result as circuit JSON with its counts, the pass
statistics, and the time of the pass run. A benchmark driver calls it once for
each circuit without starting a process or writing files. The signature is
`run_rotation_pipeline(rotations, *, pipeline, emit_ir=False)`; `pipeline` has
no default, so that a call without it does not silently run no pass.

Supported input:

- `rotations`: a nonempty list of strings `+P` or `-P`. `P` is a nonempty string
  of the letters `I`, `X`, `Y`, and `Z` with at least one letter other than `I`,
  and letter `i` acts on qubit `i`. All products have the same length, which is
  the number of qubits. `±P` is the rotation `exp(∓iπ/8·P)`, that is
  `pbc.ppr P ±pi_8` (`+P` gives `exp(−iπ/8·P)`).
- `pipeline`: an MLIR textual pass pipeline on `builtin.module`, such as
  `pbc-reduce-layers` or `pbc-group-layers,pbc-mcr-merge{rewrites=standard}`.
  The registered passes are the harness transforms (`Transforms/Passes.td`), the
  harness conversions (`Conversion/QCOToPBC.td`, `Conversion/PBCToQCO.td`),
  `canonicalize`, and `cse`. The empty string runs no pass. The pipeline must
  leave a PBC program in normal form, flat or in layers.

Not supported: angles other than ±π/8, measurements, OpenQASM output (use
`export_stage` for that), and a rotation-list frontend in `pbc-simple-setup`. A
dataset with other angles or a need to debug single lists on the command line
would justify these later.

| Path                                            | Contents                                                                        |
| ----------------------------------------------- | ------------------------------------------------------------------------------- |
| `PBC_Harness/Runtime/rotation_pipeline.{h,cpp}` | `runRotationPipeline`, `RotationPipelineResult`, `PassStatistic`                |
| `PBC_Harness/Python/module.cpp`                 | `run_rotation_pipeline` and the class `RotationPipelineResult`                  |
| `PBC_Harness/Transforms/Passes.h`               | `GEN_PASS_REGISTRATION`: `registerPBCTransformsPasses()`                        |
| `PBC_Harness/Conversion/{QCOToPBC,PBCToQCO}.h`  | `GEN_PASS_REGISTRATION`: `registerQCOToPBCPasses()`, `registerPBCToQCOPasses()` |
| `PBC_Harness/CMakeLists.txt`                    | `rotation_pipeline.cpp` in `PBCHarnessRuntime`                                  |
| `PBC_Harness/test/test_pbc_harness_python.py`   | Convention, MCR identity, and failure tests                                     |
| `PBC_Harness/LOCAL_BUILD.md`                    | Section "Rotation pipelines": input, program form, timing, checks, failures     |

## Decisions

1. **Program form.** The function builds `@main` with the attribute
   `mqt.entry_point`, no arguments, and no results. It allocates each qubit with
   `qco.alloc`, applies the rotations in list order, and ends each qubit at
   `qco.sink`. This is a flat program in PBC normal form that passes
   `pbc::checkReorderable`, so the layer optimizations accept it without
   `pbc-group-layers`. Each qubit ends at `qco.sink`, so the passes may absorb
   the Clifford rotations of their merges and splits. `pbc::exportCircuitJSON`
   supports the form: each `qco.alloc` becomes a register `q0`, `q1`, … of size
   one, in qubit order, so `pbc_to_qiskit.parse_program` and `to_circuit` read
   the result without changes. The program has no measurements, so the absorbed
   Clifford rotations disappear at the sinks, and the result equals the input up
   to a Clifford operation after the rotations: input · result⁻¹ is Clifford.
   The benchmark checks exactly this property. Final measurements, as the Table
   1 procedure in
   [pbc-mcr-merge.md](pbc-mcr-merge.md#limitations-and-follow-ups) proposed,
   would give the same counts, but the check would then have to remove them.

2. **Operands without `I` letters.** Each `pbc.ppr` acts only on the qubits
   whose letter is not `I`. Clifford absorption leaves rotations in this form
   (`dropIdentityQubits` in `Transforms/CliffordAbsorption.cpp`), so the passes
   see the same IR as on the route through OpenQASM, `qco-to-pbc`, and
   absorption. A rotation needs at least one operand, so a product of only `I`
   letters, a global phase, is a `ValueError`. The dataset has no such line.

3. **Letters.** The function parses letters with the generated
   `pbc::symbolizePauli`, as the `pbc.ppr` parser does. The authors' files write
   `_` for `I`. That is a property of their file format, so the benchmark driver
   converts it, and this function accepts only `I`, `X`, `Y`, and `Z`.

4. **Pass selection by textual pipeline.** `mlir::parsePassPipeline` fills a
   `PassManager` on `builtin.module` from the text. The pass options already
   have textual forms in the TableGen files, and the parser reuses their
   validation of option syntax and types. A new pass or a sequence of passes
   then needs no change to the binding. Typed options for each pass would copy
   that contract into the binding. Parsing needs registered passes, so the three
   pass headers define `GEN_PASS_REGISTRATION`. MLIR's pass registry is global,
   so the function registers the harness passes, `canonicalize`, and `cse` once,
   in a function-local static initialization, and nothing else in the harness
   registers these passes.

5. **Timing.** `seconds` is the wall-clock time of `PassManager::run` alone,
   measured with a steady clock. The context has multithreading disabled, and
   the pass manager runs without its verifier. The authors' compiler is
   single-threaded Python, and the time must not include building, verifying, or
   exporting the program. After the timed run, the function checks the result
   with `mlir::verify`, `pbc::verifyNormalForm` (which runs
   `qco::verifyLinearity` first), and `pbc::verifyLayers`, and fails if a check
   fails, so a successful result is still a valid program.

6. **Result.** The C++ result holds the status, the diagnostics, the circuit
   JSON (stage name `rotation-pipeline`), `rotationsPerExponent`, `numLayers`,
   and `numLayerOps` from `pbc::summarizeLayers` on the result, the time, the
   statistics of the top-level passes as (pass argument, statistic name, value)
   from `Pass::getStatistics()`, and, if requested, the IR text for the triage
   of single circuits. A nested pipeline such as `func.func(cse)` has no pass
   argument and is listed by its pass name. Statistic values are nonzero only in
   builds with `LLVM_ENABLE_STATS` (see `harness::StageOptions`). The Python
   class `RotationPipelineResult` has read-only attributes `circuit_json`,
   `rotations_per_exponent` (`dict[int, int]`), `num_layers`, `num_layer_ops`,
   `seconds`, `statistics` (`dict[str, int]` with keys `"<pass>.<statistic>"`;
   the values of a pass that occurs more than once add up), and `ir` (empty
   unless `emit_ir=True`).

7. **Failure behavior.** As for `export_stage`: `ValueError` for an invalid
   rotation list or pipeline text, with the reason; `RuntimeError` with the MLIR
   diagnostics if a pass fails, the result fails a check, or the export fails.
   Rotation messages count from 1. The rotations also form the source buffer
   `<rotations>`, one on each line, and rotation `i` has the location
   `<rotations>:<i>:1`, so a diagnostic at a rotation shows its line, as
   `export_stage` shows the OpenQASM line. Each call uses its own `MLIRContext`
   and releases the GIL while it runs.

8. **Boundary header without MLIR types.** `module.cpp` builds with RTTI and
   exceptions for nanobind, and the MLIR libraries build without them, so
   `rotation_pipeline.h` uses only `llvm::ArrayRef`, `llvm::StringRef`, and
   standard types, as `Runtime/stage_export.h` does.

9. **No shared builder with the tests.** The builders of `test/PBCTestSupport.h`
   serve explicit qubit subsets, location names, and measurements, and they
   belong to the GoogleTest target. This function needs one `pbc::PPROp::create`
   call for each rotation, so it builds the program itself.

### Departures from the accepted plan

- **Option values.** The plan expected the parser's message for every invalid
  pipeline text. For an invalid option value, such as `rounds=x`, the MLIR
  option parser prints the reason (`'x' value invalid for uint argument!`)
  through `llvm::cl` to stderr, and the error stream of `parsePassPipeline`
  receives only "failed to add `pbc-mcr-sweep` with options `rounds=x`". The
  `ValueError` carries that text. Capturing the reason would need a redirect of
  the process's stderr.
- **`rewrites` values.** The plan named the `rewrites` values of `pbc-mcr-merge`
  as an example of parser validation. The pass checks them in `runOnOperation`,
  so `rewrites=bogus` raises `RuntimeError` with the pass's diagnostic, as
  decision 7 prescribes for a failing pass.
- **Example count.** The plan's example claimed `{3: 1}` for
  `["+ZZ", "-XY", "+YX"]`; the actual result is `{3: 3}`. The example above and
  `LOCAL_BUILD.md` show the measured value.
- **All-`I` products** were not addressed by the plan; decision 2 rejects them.

## Validation

Historical result of the completed change, with clang 23 and Qiskit 2.6.2:

```bash
cmake --build --preset release --target pbc-harness-python pbc-harness-unittests pbc-simple-setup
.venv/bin/python -m pytest PBC_Harness/test     # 53 passed
ctest --preset release -L pbc-harness           # 1/1 passed
```

- Acceptance: on the rotations of Fig. 6 of the paper (two qubits, all `+`:
  `XX, YY, XY, YX, XX, YY, XY, YX`), `pbc-mcr-sweep` returns no π/8 rotation, as
  `RemovesAllRotationsOfFig6` in `test/test_pbc_mcr_sweep.cpp` expects for the
  measured program, and `pbc_to_qiskit.parse_program` reads the circuit JSON.
- `test_pbc_harness_python.py`, skipped like the existing tests if the module is
  not built:
  - With the empty pipeline, the operator of the circuit JSON equals the
    operator of the list built with Qiskit's `PauliProductRotationGate` (label
    reversed, angle `±π/4`), including global phase. Negative control: with the
    sign of `-P` mapped to plus in the C++ builder, this test and the MCR test
    fail.
  - `pbc-mcr-sweep` on the rotations of `makeMCRIdentityAfterRotation`
    (`test/PBCTestSupport.h`) leaves one rotation, as
    `RemovesMCRIdentityAfterRotation` expects, with
    `num_layer_ops == num_layers`, and input · output⁻¹ passes
    `Clifford.from_operator`. Fig. 6 does not serve here: with no rotation left,
    the check would only show that the input is Clifford.
  - A bad letter, products of different lengths, and an empty list raise
    `ValueError`; an unknown pass name raises `ValueError` that names it;
    `pbc-group-layers,pbc-to-qco` raises `RuntimeError` with the
    `<rotations>:1:1` diagnostic of `pbc-to-qco`, which rejects `pbc.layer`.
- Checked by hand, not in tests: `+II` and `+` raise `ValueError`; `rounds=x`
  raises `ValueError` (reason on stderr); `rewrites=bogus` and `pbc-to-qco`
  alone (QCO gates fail `verifyNormalForm`) raise `RuntimeError`; a `str` in
  place of the list raises `TypeError`; `func.func(cse)` runs.
- clang-tidy with `mlir/.clang-tidy` and the per-file compile database of
  `LOCAL_BUILD.md` ("Editor and lint setup") reports nothing on the changed C++
  files apart from the warnings inside nanobind's `NB_MODULE` macro, which the
  module had before. The pre-commit hooks pass on the changed files
  (`prek run --files …`; `uvx nox -s lint` always runs on all files).

## Limitations and follow-ups

- **Option-value reasons on stderr** (departure 1). A benchmark driver sees only
  the pass and the option text in the `ValueError`.
- **Large diagnostics.** MLIR attaches the operation to each diagnostic; for an
  error on the module, such as a bad `rewrites` value, the note prints the whole
  program. On a dataset circuit with about 1000 rotations the message is long.
  `MLIRContext::printOpOnDiagnostic(false)` would shorten it, but `export_stage`
  keeps the default too.
- **Statistics of nested passes.** Only top-level passes report statistics. The
  harness passes all run on `builtin.module`, so the benchmark is not affected.
