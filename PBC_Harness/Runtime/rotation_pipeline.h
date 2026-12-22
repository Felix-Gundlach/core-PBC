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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mlir::pbc::harness {

/// A statistic of a pass that `runRotationPipeline` ran.
struct PassStatistic {
  /// The pass argument, such as `pbc-mcr-sweep`.
  std::string pass;
  /// The name of the statistic.
  std::string name;
  /// The value after the run.
  uint64_t value = 0;
};

/// The result of `runRotationPipeline`.
struct RotationPipelineResult {
  /// The outcome of the run.
  enum class Status : uint8_t {
    /// The run succeeded, and the result passed all checks.
    Success,
    /// The rotation list or the pipeline text is not valid.
    InvalidInput,
    /// A pass failed, the result failed a check, or the export failed.
    Failure,
  };

  /// The outcome of the run.
  Status status = Status::Success;
  /// The diagnostics, if the run failed.
  std::string message;
  /// The result in the harness format `pbc-harness-circuit`, with the stage
  /// name `rotation-pipeline`. `pbc::exportCircuitJSON` defines the format.
  std::string circuitJSON;
  /// The number of rotations for each angle exponent `k` in the result. The
  /// count for `k = 3` is the number of π/8 rotations.
  std::map<uint64_t, size_t> rotationsPerExponent;
  /// The number of fixed-point layers of the result, as
  /// `pbc::summarizeLayers` counts them.
  size_t numLayers = 0;
  /// The number of `pbc.layer` operations in the result.
  size_t numLayerOps = 0;
  /// The wall-clock time of the pass run alone, in seconds.
  double seconds = 0;
  /// The statistics of the top-level passes, in pipeline order. The values
  /// are nonzero only in builds with `LLVM_ENABLE_STATS`.
  std::vector<PassStatistic> statistics;
  /// The IR of the result as text, if the caller requested it.
  std::string ir;
};

/// Runs an MLIR pass pipeline on a PBC program of π/8 rotations.
///
/// The function builds the entry function `@main` without arguments or
/// results. It allocates one qubit for each letter of a product with
/// `qco.alloc`, applies the rotations in list order as `pbc.ppr` operations on
/// the qubits whose letter is not `I`, and ends each qubit at `qco.sink`. This
/// program is in PBC normal form. Then the function runs the pipeline, checks
/// the result, and exports it. Each call uses its own `MLIRContext`.
///
/// Supported input: each rotation is `+P` or `-P`, where `P` is a string of
/// the letters `I`, `X`, `Y`, and `Z` with at least one letter other than `I`.
/// Letter `i` acts on qubit `i`. All products have the same length, which is
/// the number of qubits. `+P` is the rotation `exp(-iπ/8·P)`, and `-P` is
/// `exp(iπ/8·P)`.
///
/// \param rotations The rotations in program order. The list must not be
///        empty.
/// \param pipeline An MLIR textual pass pipeline on `builtin.module`, such as
///        `pbc-mcr-sweep{rounds=3}`. The empty string runs no pass. The
///        pipeline can use the harness transforms and conversions,
///        `canonicalize`, and `cse`. It must leave a PBC program in normal
///        form, flat or in layers.
/// \param emitIR True to return the IR of the result as text.
/// \returns The result and its counts, or the status and the diagnostics of
///          the failure.
RotationPipelineResult
runRotationPipeline(llvm::ArrayRef<std::string> rotations,
                    llvm::StringRef pipeline, bool emitIR);

} // namespace mlir::pbc::harness
