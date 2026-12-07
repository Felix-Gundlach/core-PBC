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

// This header is the boundary to the Python module of the harness. The module
// builds with RTTI and exceptions, as nanobind needs them, and the MLIR
// libraries build without them. Thus the header uses no MLIR type.

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace mlir::pbc::harness {

/// The result of `exportStage`.
struct StageExport {
  /// The outcome of the export.
  enum class Status : uint8_t {
    /// The export succeeded. `circuitJSON` and `qasm` contain the outputs.
    Success,
    /// The stage name is unknown or does not name a PBC stage.
    InvalidStage,
    /// The translation, a pass of a stage, or an export failed.
    Failure,
  };

  /// The outcome of the export.
  Status status = Status::Success;
  /// The content of `<stage>-output.pbc.json`, if the export succeeded.
  std::string circuitJSON;
  /// The content of `<stage>-output.qasm`, if the export succeeded.
  std::string qasm;
  /// The diagnostics, if the export failed.
  std::string message;
};

/// Runs the harness stages on an OpenQASM program and exports the last stage.
///
/// The function does what `pbc-simple-setup --stage=<stage> --emit=json,qasm`
/// does for the last stage, but reads the program from a string and writes no
/// file. Each call uses its own `MLIRContext`.
///
/// \param qasm The OpenQASM program.
/// \param stage The name of the last stage, such as `pbc`. It must name a PBC
///        stage, because only these have a JSON export.
/// \param simplify True to run canonicalize and CSE in each stage, as
///        `--simplify` does.
/// \returns The exported circuits, or the status and the diagnostics of the
///          failure.
StageExport exportStage(llvm::StringRef qasm, llvm::StringRef stage,
                        bool simplify);

} // namespace mlir::pbc::harness
