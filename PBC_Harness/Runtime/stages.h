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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace mlir::pbc::harness {

/// The stages of `pbc-simple-setup`.
///
/// The stages run in this order. Each stage starts from the IR of the stage
/// before it. The value of a stage is its index in `STAGES`.
enum class Stage : uint8_t { QC, QCO, PBC, Absorbed, Layers, Reduced, MCR };

/// The names that the output files of a stage use.
struct StageInfo {
  /// The stem of the output files: `<name>-output.<dialect>.mlir`,
  /// `<name>-output.dot`, `<name>-output.png`, `<name>-output.pbc.json`, and
  /// `<name>-output.qasm`.
  StringRef name;
  /// The dialect of the operations that the stage produces, for the file
  /// extension.
  StringRef dialect;
};

/// The information of each stage, in the order of `Stage`.
inline constexpr auto STAGES = std::to_array<StageInfo>({
    {.name = "qc", .dialect = "qc"},
    {.name = "qco", .dialect = "qco"},
    {.name = "pbc", .dialect = "pbc"},
    {.name = "absorbed", .dialect = "pbc"},
    {.name = "layers", .dialect = "pbc"},
    {.name = "reduced", .dialect = "pbc"},
    {.name = "mcr", .dialect = "pbc"},
});

/// Returns the information of @p stage.
inline const StageInfo& stageInfo(Stage stage) {
  return STAGES[static_cast<size_t>(stage)];
}

/// Returns true if @p stage produces a PBC program.
inline bool isPBCStage(const StageInfo& stage) {
  return stage.dialect == "pbc";
}

} // namespace mlir::pbc::harness
