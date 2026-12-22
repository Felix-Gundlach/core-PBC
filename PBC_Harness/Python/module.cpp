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

#include "Runtime/rotation_pipeline.h"
#include "Runtime/stage_export.h"

#include <cstdint>
#include <map>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>    // NOLINT(misc-include-cleaner)
#include <nanobind/stl/string.h> // NOLINT(misc-include-cleaner)
#include <nanobind/stl/vector.h> // NOLINT(misc-include-cleaner)
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

using mlir::pbc::harness::RotationPipelineResult;
using mlir::pbc::harness::StageExport;

NB_MODULE(_pbc_harness, m) {
  m.doc() = "Run the stages and passes of the PBC harness in Python.\n"
            "\n"
            "The module runs the same code as pbc-simple-setup, but reads the "
            "program from a string and writes no file. It also runs pass "
            "pipelines on lists of pi/8 rotations.";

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
      "``absorbed``, ``layers``, ``reduced``, or ``mcr-merge``.\n"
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

  nb::class_<RotationPipelineResult>(
      m, "RotationPipelineResult",
      "The result of a pass pipeline on a list of pi/8 rotations.")
      .def_ro("circuit_json", &RotationPipelineResult::circuitJSON,
              "The result in the circuit JSON format of the harness, with the "
              "stage name ``rotation-pipeline``.")
      .def_ro("rotations_per_exponent",
              &RotationPipelineResult::rotationsPerExponent,
              "The number of rotations for each angle exponent ``k`` of the "
              "angle ``pi/2^k``. The count for ``k = 3`` is the number of "
              "pi/8 rotations.")
      .def_ro("num_layers", &RotationPipelineResult::numLayers,
              "The number of fixed-point layers of the result.")
      .def_ro("num_layer_ops", &RotationPipelineResult::numLayerOps,
              "The number of ``pbc.layer`` operations in the result.")
      .def_ro("seconds", &RotationPipelineResult::seconds,
              "The wall-clock time of the pass run alone, in seconds.")
      .def_prop_ro(
          "statistics",
          [](const RotationPipelineResult& result) {
            std::map<std::string, uint64_t> statistics;
            for (const auto& statistic : result.statistics) {
              statistics[statistic.pass + "." + statistic.name] +=
                  statistic.value;
            }
            return statistics;
          },
          "The statistics of the top-level passes.\n"
          "\n"
          "The keys are ``<pass>.<statistic>``. If a pass occurs more than "
          "once in the pipeline, its values add up. The values are nonzero "
          "only in builds with ``LLVM_ENABLE_STATS``.")
      .def_ro("ir", &RotationPipelineResult::ir,
              "The IR of the result as text, or an empty string unless "
              "``emit_ir`` is true.");

  m.def(
      "run_rotation_pipeline",
      [](const std::vector<std::string>& rotations, const std::string& pipeline,
         bool emitIR) {
        RotationPipelineResult result;
        {
          // The run touches no Python object.
          const nb::gil_scoped_release release;
          result = mlir::pbc::harness::runRotationPipeline(rotations, pipeline,
                                                           emitIR);
        }
        switch (result.status) {
        case RotationPipelineResult::Status::Success:
          break;
        case RotationPipelineResult::Status::InvalidInput:
          throw nb::value_error(result.message.c_str());
        case RotationPipelineResult::Status::Failure:
          throw std::runtime_error(result.message);
        }
        return result;
      },
      "rotations"_a, nb::kw_only(), "pipeline"_a, "emit_ir"_a = false,
      "Run an MLIR pass pipeline on a PBC program of pi/8 rotations.\n"
      "\n"
      "The function builds a program that allocates the qubits, applies the "
      "rotations in list order, and ends each qubit without a measurement. "
      "This program is in PBC normal form. Then it runs the pipeline, checks "
      "that the result is a valid PBC program in normal form, flat or in "
      "layers, and exports it. Each call uses its own MLIR context.\n"
      "\n"
      "Args:\n"
      "    rotations: The rotations in program order, each ``+P`` or ``-P``. "
      "``P`` is a string of the letters ``I``, ``X``, ``Y``, and ``Z`` with "
      "at least one letter other than ``I``, and letter ``i`` acts on qubit "
      "``i``. All products have the same length, the number of qubits. "
      "``+P`` is the rotation ``exp(-i*pi/8*P)``, and ``-P`` is "
      "``exp(i*pi/8*P)``.\n"
      "    pipeline: An MLIR textual pass pipeline on ``builtin.module``, "
      "such as ``pbc-mcr-sweep{rounds=3}``. It can use the passes of the "
      "harness, ``canonicalize``, and ``cse``. The empty string runs no "
      "pass.\n"
      "    emit_ir: Return the IR of the result in ``ir``.\n"
      "\n"
      "Returns:\n"
      "    The result as circuit JSON, its counts, the pass statistics, and "
      "the time of the pass run. The time does not include building, "
      "checking, or exporting the program.\n"
      "\n"
      "Raises:\n"
      "    ValueError: If the rotation list or the pipeline text is not "
      "valid.\n"
      "    RuntimeError: If a pass fails, the result is not a valid PBC "
      "program in normal form, or the export fails. The message contains the "
      "MLIR diagnostics.");
}
