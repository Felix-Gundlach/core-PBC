# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- a standalone script, not part of a package

"""Read a PBC program that the harness exported as JSON into a Qiskit circuit.

``pbc-simple-setup --emit=json`` writes ``PBC_Harness/outputs/<stage>-output.pbc.json``
for each stage that produces a PBC program. This script reads such a file and
builds a Qiskit circuit that still consists of Pauli product rotations and
measurements, Qiskit's ``PauliProductRotationGate`` and
``PauliProductMeasurement``. ``exportCircuitJSON`` in
``PBC_Harness/Export/CircuitJSON.h`` defines the file format.

The conversion follows these relations:

- The PBC rotation ``exp(-iPφ)`` with ``φ = s·π/2^k`` is
  ``PauliProductRotationGate(P, 2φ)``, because Qiskit's gate applies
  ``exp(-iθ/2·P)``.
- In the file, letter ``i`` of a product acts on qubit ``i`` of the operation.
  Qiskit Pauli labels are little-endian, so the label is the product reversed,
  and the qubits are appended in the order of the file.
- A measurement with sign ``-1`` measures ``-P``. The outcome 0 means the
  eigenvalue +1 in both conventions.

As a command, the script prints the circuit and a summary of its resources.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ClassicalRegister, QuantumRegister
from qiskit.circuit.library import PauliProductMeasurement, PauliProductRotationGate
from qiskit.quantum_info import Pauli

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

FORMAT = "pbc-harness-circuit"
VERSION = 1
PAULI_LETTERS = frozenset("IXYZ")
MAX_ANGLE_EXPONENT = 63

LayerMode = Literal["barrier", "inline"]
Bit = tuple[str, int]


class FormatError(ValueError):
    """The content of a file does not follow version 1 of the format.

    The message starts with the JSON path of the problem, such as
    ``$.operations[2].qubits[0]``.
    """


@dataclass(frozen=True)
class Rotation:
    """A Pauli product rotation ``exp(-iPφ)`` with ``φ = sign·π/2^angle_exponent``."""

    paulis: str
    qubits: tuple[Bit, ...]
    sign: int
    angle_exponent: int

    @property
    def qiskit_angle(self) -> float:
        """The angle ``2φ`` of the equivalent ``PauliProductRotationGate``."""
        # Scaling by a power of two is exact.
        return self.sign * math.ldexp(math.pi, 1 - self.angle_exponent)


@dataclass(frozen=True)
class Measurement:
    """A measurement of ``sign·P`` whose outcome goes to ``clbit``."""

    paulis: str
    qubits: tuple[Bit, ...]
    sign: int
    clbit: Bit


@dataclass(frozen=True)
class Layer:
    """A layer of pairwise commuting rotations."""

    rotations: tuple[Rotation, ...]


Operation = Rotation | Measurement | Layer


@dataclass(frozen=True)
class Program:
    """A PBC program as the file describes it."""

    stage: str
    qubit_registers: dict[str, int]
    clbit_registers: dict[str, int]
    global_phase: float
    operations: tuple[Operation, ...]


@dataclass(frozen=True)
class Summary:
    """The resources of a program."""

    rotations_by_exponent: dict[int, int]
    measurements: int
    layers: int

    def format(self) -> str:
        """Return the summary as text with one line for each count.

        Returns:
            The text. The rotations with ``k = 3`` are π/8 rotations; their
            count is the T count.
        """
        lines = ["Rotations by angle exponent k (angle pi/2^k):"]
        lines.extend(
            f"  k = {exponent}: {count}" + (" (T count)" if exponent == 3 else "")
            for exponent, count in sorted(self.rotations_by_exponent.items())
        )
        if not self.rotations_by_exponent:
            lines.append("  none")
        lines.extend((f"Measurements: {self.measurements}", f"Layers: {self.layers}"))
        return "\n".join(lines) + "\n"


def _member(obj: object, key: str, path: str) -> object:
    if not isinstance(obj, Mapping):
        msg = f"{path}: expected an object"
        raise FormatError(msg)
    if key not in obj:
        msg = f"{path}: missing member '{key}'"
        raise FormatError(msg)
    return obj[key]


def _int(value: object, path: str) -> int:
    # bool is a subclass of int, but true is not a valid integer in the format.
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{path}: expected an integer"
        raise FormatError(msg)
    return value


def _str(value: object, path: str) -> str:
    if not isinstance(value, str):
        msg = f"{path}: expected a string"
        raise FormatError(msg)
    return value


def _list(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        msg = f"{path}: expected an array"
        raise FormatError(msg)
    return value


def _registers(value: object, path: str) -> dict[str, int]:
    registers: dict[str, int] = {}
    for index, entry in enumerate(_list(value, path)):
        entry_path = f"{path}[{index}]"
        name = _str(_member(entry, "name", entry_path), f"{entry_path}.name")
        size = _int(_member(entry, "size", entry_path), f"{entry_path}.size")
        if name in registers:
            msg = f"{entry_path}.name: repeated register name '{name}'"
            raise FormatError(msg)
        if size < 1:
            msg = f"{entry_path}.size: expected a positive size"
            raise FormatError(msg)
        registers[name] = size
    return registers


def _bit(value: object, registers: Mapping[str, int], path: str) -> Bit:
    pair = _list(value, path)
    if len(pair) != 2:
        msg = f"{path}: expected a pair [register name, index]"
        raise FormatError(msg)
    name = _str(pair[0], f"{path}[0]")
    index = _int(pair[1], f"{path}[1]")
    if name not in registers:
        msg = f"{path}[0]: unknown register '{name}'"
        raise FormatError(msg)
    if not 0 <= index < registers[name]:
        msg = f"{path}[1]: index {index} is out of range for register '{name}' of size {registers[name]}"
        raise FormatError(msg)
    return name, index


def _sign(value: object, path: str) -> int:
    sign = _int(value, path)
    if sign not in {1, -1}:
        msg = f"{path}: expected 1 or -1"
        raise FormatError(msg)
    return sign


def _product(entry: object, qubit_registers: Mapping[str, int], path: str) -> tuple[str, tuple[Bit, ...]]:
    paulis = _str(_member(entry, "paulis", path), f"{path}.paulis")
    if not paulis or not set(paulis) <= PAULI_LETTERS:
        msg = f"{path}.paulis: expected a non-empty string of the letters I, X, Y, and Z"
        raise FormatError(msg)
    qubits_path = f"{path}.qubits"
    raw_qubits = _list(_member(entry, "qubits", path), qubits_path)
    if len(raw_qubits) != len(paulis):
        msg = f"{qubits_path}: {len(raw_qubits)} qubits for the {len(paulis)} letters of '{paulis}'"
        raise FormatError(msg)
    qubits = tuple(_bit(qubit, qubit_registers, f"{qubits_path}[{i}]") for i, qubit in enumerate(raw_qubits))
    if len(set(qubits)) != len(qubits):
        msg = f"{qubits_path}: a qubit occurs more than once"
        raise FormatError(msg)
    return paulis, qubits


def _rotation(entry: object, qubit_registers: Mapping[str, int], path: str) -> Rotation:
    paulis, qubits = _product(entry, qubit_registers, path)
    sign = _sign(_member(entry, "sign", path), f"{path}.sign")
    exponent_path = f"{path}.angle_exponent"
    exponent = _int(_member(entry, "angle_exponent", path), exponent_path)
    if not 1 <= exponent <= MAX_ANGLE_EXPONENT:
        msg = f"{exponent_path}: expected an integer from 1 to {MAX_ANGLE_EXPONENT}"
        raise FormatError(msg)
    return Rotation(paulis, qubits, sign, exponent)


@dataclass(frozen=True)
class _Registers:
    qubits: Mapping[str, int]
    clbits: Mapping[str, int]


def _measurement(entry: object, program: _Registers, path: str) -> Measurement:
    paulis, qubits = _product(entry, program.qubits, path)
    if set(paulis) == {"I"}:
        msg = f"{path}.paulis: Qiskit cannot measure a product of only I letters"
        raise FormatError(msg)
    sign = _sign(_member(entry, "sign", path), f"{path}.sign")
    clbit = _bit(_member(entry, "clbit", path), program.clbits, f"{path}.clbit")
    return Measurement(paulis, qubits, sign, clbit)


def _operation(entry: object, registers: _Registers, path: str) -> Operation:
    kind = _str(_member(entry, "kind", path), f"{path}.kind")
    if kind == "ppr":
        return _rotation(entry, registers.qubits, path)
    if kind == "ppm":
        return _measurement(entry, registers, path)
    if kind == "layer":
        members_path = f"{path}.operations"
        rotations = []
        for index, member in enumerate(_list(_member(entry, "operations", path), members_path)):
            member_path = f"{members_path}[{index}]"
            member_kind = _str(_member(member, "kind", member_path), f"{member_path}.kind")
            if member_kind != "ppr":
                msg = f"{member_path}.kind: a layer contains only 'ppr' entries, not '{member_kind}'"
                raise FormatError(msg)
            rotations.append(_rotation(member, registers.qubits, member_path))
        return Layer(tuple(rotations))
    msg = f"{path}.kind: unknown operation kind '{kind}'"
    raise FormatError(msg)


def parse_program(data: object) -> Program:
    """Check the parsed content of a file and return its program.

    Args:
        data: The value that ``json.load`` returns for the file.

    Returns:
        The program.

    Raises:
        FormatError: If the content does not follow version 1 of the format.
    """
    file_format = _member(data, "format", "$")
    if file_format != FORMAT:
        msg = f"$.format: expected '{FORMAT}', not {file_format!r}"
        raise FormatError(msg)
    version = _member(data, "version", "$")
    if version != VERSION or isinstance(version, bool):
        msg = f"$.version: this script reads version {VERSION}, not {version!r}"
        raise FormatError(msg)
    stage = _str(_member(data, "stage", "$"), "$.stage")
    registers = _Registers(
        qubits=_registers(_member(data, "qubit_registers", "$"), "$.qubit_registers"),
        clbits=_registers(_member(data, "clbit_registers", "$"), "$.clbit_registers"),
    )
    global_phase = _member(data, "global_phase", "$")
    if not isinstance(global_phase, (int, float)) or isinstance(global_phase, bool):
        msg = "$.global_phase: expected a number"
        raise FormatError(msg)
    operations = tuple(
        _operation(entry, registers, f"$.operations[{index}]")
        for index, entry in enumerate(_list(_member(data, "operations", "$"), "$.operations"))
    )
    return Program(
        stage=stage,
        qubit_registers=dict(registers.qubits),
        clbit_registers=dict(registers.clbits),
        global_phase=float(global_phase),
        operations=operations,
    )


def read_program(path: str | os.PathLike[str]) -> Program:
    """Read and check a file that ``pbc-simple-setup --emit=json`` wrote.

    Args:
        path: The file.

    Returns:
        The program.

    Raises:
        FormatError: If the file is not valid JSON or does not follow version 1
            of the format.
    """
    with Path(path).open(encoding="utf-8") as file:
        try:
            data = json.load(file)
        except json.JSONDecodeError as error:
            msg = f"{path}: not valid JSON: {error}"
            raise FormatError(msg) from error
    return parse_program(data)


def to_circuit(program: Program, *, layers: LayerMode = "barrier") -> QuantumCircuit:
    """Build the Qiskit circuit of a program.

    Args:
        program: The program.
        layers: ``"barrier"`` puts a barrier on all qubits before and after
            each layer, so that drawings show the layers; ``Operator`` ignores
            barriers. ``"inline"`` adds the members of each layer without a
            marker.

    Returns:
        A circuit with one register for each register of the program, the
        global phase of the program, and ``{"stage": <stage>}`` as metadata.

    Raises:
        ValueError: If ``layers`` is not ``"barrier"`` or ``"inline"``.
    """
    if layers not in {"barrier", "inline"}:
        msg = f"layers must be 'barrier' or 'inline', not {layers!r}"
        raise ValueError(msg)
    qregs = {name: QuantumRegister(size, name) for name, size in program.qubit_registers.items()}
    cregs = {name: ClassicalRegister(size, name) for name, size in program.clbit_registers.items()}
    circuit = QuantumCircuit(
        *qregs.values(),
        *cregs.values(),
        global_phase=program.global_phase,
        metadata={"stage": program.stage},
    )

    def append_rotation(rotation: Rotation) -> None:
        gate = PauliProductRotationGate(Pauli(rotation.paulis[::-1]), rotation.qiskit_angle)
        circuit.append(gate, [qregs[name][index] for name, index in rotation.qubits])

    def append_barrier() -> None:
        # Two adjacent layers share one barrier.
        if not circuit.data or circuit.data[-1].operation.name != "barrier":
            circuit.barrier()

    for operation in program.operations:
        if isinstance(operation, Rotation):
            append_rotation(operation)
        elif isinstance(operation, Measurement):
            label = ("-" if operation.sign < 0 else "") + operation.paulis[::-1]
            name, index = operation.clbit
            circuit.append(
                PauliProductMeasurement(Pauli(label)),
                [qregs[qubit_name][qubit_index] for qubit_name, qubit_index in operation.qubits],
                [cregs[name][index]],
            )
        else:
            if layers == "barrier":
                append_barrier()
            for rotation in operation.rotations:
                append_rotation(rotation)
            if layers == "barrier":
                append_barrier()
    return circuit


def load_circuit(
    source: str | os.PathLike[str] | Mapping[str, Any], *, layers: LayerMode = "barrier"
) -> QuantumCircuit:
    """Read an exported PBC program into a Qiskit circuit.

    This is :func:`read_program` or :func:`parse_program` followed by
    :func:`to_circuit`, so it raises :class:`FormatError` for content that does
    not follow version 1 of the format.

    Args:
        source: The path of a file that ``pbc-simple-setup --emit=json`` wrote,
            or the parsed content of such a file.
        layers: How to mark layers; see :func:`to_circuit`.

    Returns:
        The circuit.
    """
    program = parse_program(source) if isinstance(source, Mapping) else read_program(source)
    return to_circuit(program, layers=layers)


def summarize(program: Program) -> Summary:
    """Count the rotations, measurements, and layers of a program.

    Args:
        program: The program.

    Returns:
        The counts. Rotations in layers count as rotations.
    """
    exponents: Counter[int] = Counter()
    measurements = 0
    layers = 0
    for operation in program.operations:
        if isinstance(operation, Rotation):
            exponents[operation.angle_exponent] += 1
        elif isinstance(operation, Measurement):
            measurements += 1
        else:
            layers += 1
            exponents.update(rotation.angle_exponent for rotation in operation.rotations)
    return Summary(dict(exponents), measurements, layers)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The arguments without the program name. ``None`` uses ``sys.argv``.

    Returns:
        The exit code: 0 on success, 1 if the file cannot be read.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="a file that pbc-simple-setup --emit=json wrote")
    parser.add_argument(
        "--layers",
        choices=["barrier", "inline"],
        default="barrier",
        help="mark each layer with barriers or add its members without a marker (default: %(default)s)",
    )
    parser.add_argument("--qpy", type=Path, metavar="FILE", help="also save the circuit as QPY to FILE")
    args = parser.parse_args(argv)

    try:
        program = read_program(args.file)
    except (OSError, ValueError) as error:
        sys.stderr.write(f"Cannot read {args.file}: {error}\n")
        return 1
    circuit = to_circuit(program, layers=args.layers)
    sys.stdout.write(f"Stage: {program.stage}\n")
    sys.stdout.write(f"{circuit.draw(output='text', cregbundle=False)}\n")
    sys.stdout.write(summarize(program).format())
    if args.qpy is not None:
        with args.qpy.open("wb") as file:
            qpy.dump(circuit, file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
