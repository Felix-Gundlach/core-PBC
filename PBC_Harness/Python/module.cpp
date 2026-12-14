/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

// This file includes no MLIR header: it builds with RTTI and exceptions, which
// nanobind needs, and the MLIR libraries build without them.

#include "Runtime/stage_export.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h> // NOLINT(misc-include-cleaner)
#include <stdexcept>
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

using mlir::pbc::harness::StageExport;

NB_MODULE(_pbc_harness, m) {
  m.doc() = "Run the stages of the PBC harness in Python.\n"
            "\n"
            "The module runs the same code as pbc-simple-setup, but reads the "
            "program from a string and writes no file.";

  nb::class_<StageExport>(m, "StageExport",
                          "The exported circuits of a PBC stage.")
      .def_ro("circuit_json", &StageExport::circuitJSON,
              "The circuit as JSON, the content of "
              "``<stage>-output.pbc.json``.")
      .def_ro("qasm", &StageExport::qasm,
              "The circuit as OpenQASM 3 with standard gates, the content of "
              "``<stage>-output.qasm``.");

  m.def(
      "export_stage",
      [](const std::string& qasm, const std::string& stage, bool simplify) {
        StageExport result;
        {
          // The export touches no Python object.
          const nb::gil_scoped_release release;
          result = mlir::pbc::harness::exportStage(qasm, stage, simplify);
        }
        switch (result.status) {
        case StageExport::Status::Success:
          break;
        case StageExport::Status::InvalidStage:
          throw nb::value_error(result.message.c_str());
        case StageExport::Status::Failure:
          throw std::runtime_error(result.message);
        }
        return result;
      },
      "qasm"_a, nb::kw_only(), "stage"_a = "pbc", "simplify"_a = false,
      "Run the harness stages on an OpenQASM program and export the last "
      "stage.\n"
      "\n"
      "The function does what ``pbc-simple-setup --stage=<stage> "
      "--emit=json,qasm`` does for the last stage. Each call uses its own "
      "MLIR context.\n"
      "\n"
      "Args:\n"
      "    qasm: The OpenQASM program.\n"
      "    stage: The last stage to run. It must be a PBC stage: ``pbc``, "
      "``absorbed``, ``layers``, ``reduced``, or ``mcr``.\n"
      "    simplify: Run canonicalize and CSE in each stage, as "
      "``--simplify`` does.\n"
      "\n"
      "Returns:\n"
      "    The circuit JSON and the OpenQASM 3 text of the stage.\n"
      "\n"
      "Raises:\n"
      "    ValueError: If ``stage`` is not a PBC stage.\n"
      "    RuntimeError: If the translation, a pass, or an export fails. The "
      "message contains the MLIR diagnostics.");
}
