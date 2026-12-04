# PBC circuits in Qiskit through a JSON export

Status: complete. Open follow-ups are listed under
[Limitations and follow-ups](#limitations-and-follow-ups).

## Goal and scope

The harness stages `pbc`, `absorbed`, `reduced`, and `layers` produce Pauli
product rotations and measurements (`PBC_Harness/simple_setup.cpp`). Each of
these stages is now available as a Qiskit `QuantumCircuit` that still consists
of Pauli product rotations and measurements, so that Qiskit can inspect and
simulate the PBC program itself. The route complements the
[PBC-to-QCO lowering](pbc-to-qco-lowering.md), which produces Clifford+T
circuits instead; the two routes share no code and can check each other.

Qiskit 2.6 has native instructions for both PBC operations, both based on
Litinski's "A Game of Surface Codes" (arXiv:1808.02892):
`PauliProductRotationGate(pauli, angle)` applies `R_P(θ) = exp(−iθ/2·P)`, and
`PauliProductMeasurement(pauli)` measures `P`, where a Pauli with phase `−1`
flips the outcome.

The route has two parts:

1. **Export** (C++): `pbc::exportCircuitJSON`
   (`PBC_Harness/Export/CircuitJSON.h`, library `PBCHarnessExport`) writes the
   entry function of a module as JSON. `pbc-simple-setup --emit=json` writes
   `PBC_Harness/outputs/<stage>-output.pbc.json` for every PBC stage that ran.
2. **Import** (Python): `PBC_Harness/pbc_to_qiskit.py` reads such a file and
   returns a `QuantumCircuit`. As a command, it prints the circuit and a
   resource summary.

The header of `exportCircuitJSON` is the reference for the file format and the
supported input: the `mqt.entry_point` function without arguments, containing
only `pbc.ppr`, `pbc.layer`, `pbc.ppm` (outcome used once, by a `cbit.store`;
not all `I`), register allocations, constant-index `qtensor` routing,
`qco.sink`, constant `qco.gphase`, `cbit.store` of a measurement outcome,
`arith.constant`, and `func.return`. Everything else fails with one diagnostic
and writes nothing. `PBC_Harness/LOCAL_BUILD.md` ("Qiskit circuits") is the user
guide.

| Path                                         | Contents                                                               |
| -------------------------------------------- | ---------------------------------------------------------------------- |
| `PBC_Harness/Export/CircuitJSON.{h,cpp}`     | `pbc::exportCircuitJSON` and the format definition                     |
| `PBC_Harness/Analysis/Wires.{h,cpp}`         | `WireNumbering::getOrigin`: the register slot or scalar root of a wire |
| `PBC_Harness/simple_setup.cpp`               | `--emit=json`                                                          |
| `PBC_Harness/pbc_to_qiskit.py`               | `load_circuit`, `parse_program`, `to_circuit`, `summarize`, command    |
| `PBC_Harness/test/test_pbc_circuit_json.cpp` | Export tests in `pbc-harness-unittests`                                |
| `PBC_Harness/test/test_pbc_to_qiskit.py`     | Import tests (pytest); `conftest.py` puts `PBC_Harness` on the path    |

## Conventions

These relations connect the dialect
([PBCOps.td](../../PBC_Harness/IR/PBCOps.td)) to Qiskit 2.6.2. Each was checked
against the installed Qiskit, and the import tests assert them.

| PBC                                           | Qiskit                                                                    |
| --------------------------------------------- | ------------------------------------------------------------------------- |
| `P_φ = exp(−iPφ)`, `φ = s·π/2^k`              | `PauliProductRotationGate(Pauli(label), 2·s·π/2^k)`                       |
| letter `i` of the product acts on operand `i` | `label` is the product reversed; the qubits are appended in operand order |
| `pbc.ppm` with sign `s`                       | `PauliProductMeasurement(Pauli(("-" if s < 0 else "") + label))`          |
| outcome 0 means eigenvalue +1 of `s·P`        | the same: measuring `−Z` on `|0⟩` gives 1                                 |
| `qco.gphase(θ)` applies `e^{iθ}`              | `QuantumCircuit.global_phase += θ`                                        |
| all-`I` rotation, the phase `e^{−iφ}`         | accepted by `PauliProductRotationGate`                                    |
| all-`I` measurement                           | rejected by `PauliProductMeasurement`                                     |

Qiskit Pauli labels are little-endian: in `Pauli("XZ")` appended on qubits
`[a, b]`, `Z` acts on `a` and `X` on `b`. The PBC product `XZ` on operands
`(a, b)` is therefore `Pauli("ZX")` on `[a, b]`. Getting this wrong goes
unnoticed for symmetric products such as `ZZ`, so the tests use asymmetric ones.

A file of the `layers` stage of `clifford-t` looks like this (shortened). Keys
inside an entry are sorted, because `llvm::json` writes objects in key order:

```json
{
  "format": "pbc-harness-circuit",
  "version": 1,
  "stage": "layers",
  "qubit_registers": [{"name":"q","size":3}],
  "clbit_registers": [{"name":"c","size":3}],
  "global_phase": -4.4408920985006262e-16,
  "operations": [
    {"kind": "layer", "operations": [
      {"angle_exponent":3,"kind":"ppr","paulis":"ZX","qubits":[["q",1],["q",0]],"sign":1},
      {"angle_exponent":3,"kind":"ppr","paulis":"Z","qubits":[["q",2]],"sign":1}
    ]},
    {"clbit":["c",0],"kind":"ppm","paulis":"X","qubits":[["q",0]],"sign":1}
  ]
}
```

## Decisions

1. **JSON file instead of another route.** The export writes integers for the
   sign and angle exponent, so the importer computes angles from exact values.
   Rejected alternatives:

   - *OpenQASM 3.* Qiskit 2.6.2 cannot export `PauliProductMeasurement` to
     OpenQASM 3 ("non-unitary subroutine calls are not yet supported"), and a
     rotation read back from OpenQASM would be an anonymous custom gate.
     `qasm3.loads_experimental` also rejects `gphase`.
   - *Qiskit C API from the harness.* Qiskit 2.6 has
     `qk_circuit_pauli_product_rotation` and
     `qk_circuit_pauli_product_measurement`, and the repository builds circuits
     with this API in `bindings/mlir/Target/Qiskit/`. In the wheel, the
     functions are reached through a table that Qiskit's Python module provides
     (`_Qk_API_Circuit`), so a standalone executable cannot call them. This
     route fits only if PBC moves into `mlir/` and the Python bindings, as an
     extension of `QCProgram.to_qiskit`; it would also need Qiskit 2.6, because
     the 2.5 adapter has no such functions.
   - *Parsing `.pbc.mlir` text in Python.* It would have to follow SSA names
     through `qtensor` operations and layer arguments, which `WireNumbering`
     already does in C++.

2. **Qubits are register slots, found through `WireNumbering`.** The wire
   analysis numbers wires in order of first appearance, so wire 0 is not
   necessarily `q[0]`. `WireNumbering::getOrigin` returns the root of a wire: a
   register root with a slot index, or a scalar root. The export maps a register
   root to its `qtensor.alloc` and a scalar root to its `qco.alloc`; any other
   origin is unsupported. A qubit that the program inserts and extracts again
   keeps its wire and therefore its slot. This keeps one owner for the rules of
   value-to-qubit tracking.

3. **Register names.** A register takes the name in its `mqt.register_name`
   attribute. The MQT dialect verifier already makes these names unique in the
   entry block, and `qco.alloc` cannot carry one. A register without a name gets
   the first name `q<i>` or `c<i>` (`i = 0, 1, ...`) that no register of its
   kind uses, including registers allocated later. Naming therefore never fails.
   Qiskit requires unique names only within one kind.

4. **Measurement outcomes go to the bit of their `cbit.store`.** The store must
   write to a `cbit.alloc` register of the entry function at a constant index.
   The export collects all registers before the operations, so the classical
   register may be allocated after the measurement. A `cbit.store` of any other
   value fails, because the circuit cannot represent it.

5. **Diagnostics stop at the first unsupported operation.** Each rejection gives
   exactly one diagnostic, so a computed value does not cascade into a second
   diagnostic at its user. Since only `arith.constant` produces classical values
   and entry arguments fail, a computed `qco.gphase` angle fails at the
   operation that computes it, and a dynamic index fails at the function. The
   checks for constant indices remain as guards.

6. **Layers survive the import as barriers by default.**
   `load_circuit(..., layers=...)` accepts `"barrier"` (default), which puts a
   barrier on all qubits before and after each layer (adjacent layers share
   one), and `"inline"`, which adds the members without a marker. Barriers are
   ignored by `Operator`. Rejected: a Qiskit `box`, because `Operator` rejects
   circuits with control flow.

7. **The export is buffered and changes nothing.**
   `exportCircuitJSON(ModuleOp, StringRef stage, raw_ostream&)` checks the whole
   function first and writes only on success. It writes each rotation and
   measurement on one line, so that a person can read the file. The harness
   writes into a buffer first, so a failed export leaves no file; it then
   reports the stage and exits with status 1.

8. **The importer checks the format.** It rejects an unknown `format` or
   `version`, an unknown `kind`, a non-rotation in a layer, a letter outside
   `IXYZ`, a length mismatch between `paulis` and `qubits`, a repeated qubit, an
   unknown register, an index out of range, and an all-`I` measurement. It
   raises `FormatError`, a subclass of `ValueError`, whose message starts with
   the JSON path of the problem. It stores `stage` in `QuantumCircuit.metadata`.

9. **Command output.** `pbc_to_qiskit.py <file>` prints the circuit drawing
   (with `cregbundle=False`, because a measurement instruction other than
   `measure` makes Qiskit's text drawer warn otherwise) and a summary: the
   number of rotations for each angle exponent (the `k = 3` count is the T
   count), the number of measurements, and the number of layers. `--qpy <file>`
   also saves the circuit as QPY; QPY 2.6.2 round-trips both instructions.

## Validation

From the repository root, after configuring `build/release` with
`-DMQT_BUILD_PBC_HARNESS=ON` (see `PBC_Harness/LOCAL_BUILD.md`):

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest PBC_Harness/test/test_pbc_to_qiskit.py
build/release/PBC_Harness/pbc-simple-setup --program=clifford-t --stage=layers --emit=file,json
.venv/bin/python PBC_Harness/pbc_to_qiskit.py PBC_Harness/outputs/layers-output.pbc.json
uvx ruff check --no-fix PBC_Harness/pbc_to_qiskit.py PBC_Harness/test/
```

Running `pbc-simple-setup` deletes the previous contents of
`PBC_Harness/outputs`.

The export tests compare the parsed output with an expected `llvm::json::Value`,
because another program reads the exact content. They cover rotations with `I`
letters, both signs, and `k ∈ {1, 3, 4}` on out-of-order slots; two qubit
registers with a re-extracted qubit, a scalar `qco.alloc`, and generated names
that skip a later explicit name; a signed two-qubit measurement stored to a
register allocated after it; the `layers` IR of `clifford-t` with two global
phases; and rejection with one diagnostic and empty output for a QCO gate, a
computed angle, entry arguments, an outcome that feeds `qco.if`, an unused
outcome, an all-`I` measurement, and a store of a constant.

The import tests check that the `Operator` of each rotation equals
`cos φ·I − i·sin φ·P`, with `P` built by `numpy.kron` in Qiskit's qubit order;
that measuring `Z`, `−Z`, `XZ`, and `−XZ` gives deterministic outcomes on
prepared eigenstates while `ZX` does not (`BasicSimulator` after `transpile`);
the global phase and both layer modes; the summary, the command, and QPY; and
each rejection of decision 8.

Latest result (local, Qiskit 2.6.2): all harness unit tests and all import tests
pass, and ruff reports no problems. End-to-end, the circuit of the `pbc` stage
without its measurements has the same `Operator`, including global phase, as the
input program without its measurements, for both the `clifford-t` program and
`inputs/example-synthesized.qasm`. The summary of the `layers` stage of
`clifford-t` reports 4 rotations with `k = 3` in 2 layers. The end-to-end
comparison was a one-off script, not a checked-in test.

## Limitations and follow-ups

- Inputs with physical qubits (`$0` in OpenQASM, `qco.static` in QCO), which
  `synthesize_clifford_t.py` produces when Qiskit moves a SWAP into the qubit
  order, are not exported, by decision: the export fails at the first
  `qco.static`. The PBC implementation does not support SWAPs, so such a failure
  points to an earlier problem in the input.
- Control flow, resets, mid-circuit classical logic, and function calls are not
  exported. The harness stages do not contain them.
- The format describes a single entry function. Multiple functions would need a
  new version of the format.
- The global phase is a sum of floating-point constants; its value is exact only
  up to rounding, as in the IR. Qiskit reduces it modulo 2π, so a residue such
  as `-4.4e-16` appears as `2π` in drawings.
- Follow-up: a verification script that compares each stage with the input
  program and with the Clifford+T output of the
  [lowering plan](pbc-to-qco-lowering.md). The `pbc` stage keeps the unitary of
  the input, so `Operator` equality applies after removing the measurements.
  `absorbed` and `reduced` move Clifford rotations into the measurements, so
  they keep only the outcome distribution; `layers` keeps the unitary of
  `reduced`. For distributions,
  `circuit.decompose(["pauli_product_measurement"])` gives Qiskit's own
  decomposition of the measurements, which shares no code with the lowering.
