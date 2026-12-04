/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "Runtime/stages.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::pbc::harness {

/// The output files that `writeOutputs` writes for a stage.
struct OutputKinds {
  /// The IR in `<stage>-output.<dialect>.mlir`.
  bool file = false;
  /// The `view-op-graph` Graphviz graph in `<stage>-output.dot`.
  bool dot = false;
  /// For a PBC stage, the circuit in `<stage>-output.pbc.json`, for
  /// `PBC_Harness/pbc_to_qiskit.py`.
  bool json = false;
  /// The OpenQASM 3 gate circuit in `<stage>-output.qasm`.
  bool qasm = false;
};

/// Prepares `PBC_HARNESS_OUTPUT_DIR` for a run.
///
/// Creates the directory and removes the IR, graph, image, circuit, and
/// OpenQASM files of all stages, so that the directory contains only the
/// outputs of this run, even if a stage fails. The build sets the macro to
/// `PBC_Harness/outputs`.
///
/// \returns False, with a message on stderr, if the directory cannot be
///          created or a file cannot be removed.
bool prepareOutputDirectory();

/// Writes the requested output files of a stage to `PBC_HARNESS_OUTPUT_DIR`.
///
/// The circuit JSON is written only for a PBC stage. For the OpenQASM circuit,
/// the function lowers a copy of the module to QC: a PBC stage goes through
/// `pbc-inline-layers`, `pbc-to-qco`, and `normalize-global-phases`, and every
/// stage after `qc` goes through `qco-to-qc`. The global phase is a top-level
/// `gphase` statement. The function does not change @p moduleOp.
///
/// \param moduleOp The IR of the stage.
/// \param stage The stage that produced @p moduleOp.
/// \param kinds The files to write.
/// \returns False, with a diagnostic or a message on stderr, at the first file
///          that cannot be written.
bool writeOutputs(ModuleOp moduleOp, Stage stage, const OutputKinds& kinds);

/// Prints the rotation and layer counts of each function to stderr.
///
/// The counts go to stderr, so that stdout keeps only the IR.
///
/// \returns False if `pbc::summarizeLayers` fails for a function.
bool printLayerSummaries(ModuleOp moduleOp);

} // namespace mlir::pbc::harness
