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
enum class Stage : uint8_t {
  QC,
  QCO,
  PBC,
  Absorbed,
  Layers,
  Reduced,
  MCRMerge
};

/// The name, description, and outputs of a stage.
struct StageInfo {
  /// The stem of the output files: `<name>-output.<dialect>.mlir`,
  /// `<name>-output.dot`, `<name>-output.png`, `<name>-output.pbc.json`, and
  /// `<name>-output.qasm`.
  StringRef name;
  /// The dialect of the operations that the stage produces, for the file
  /// extension.
  StringRef dialect;
  /// What the stage does, with its passes, for the help of
  /// `pbc-simple-setup --stage`.
  StringRef description;
  /// True if the stage produces `pbc.layer` operations, so that
  /// `pbc-simple-setup` prints the layer counts of each function after it.
  bool layered = false;
};

/// The information of each stage, in the order of `Stage`.
inline constexpr auto STAGES = std::to_array<StageInfo>({
    {
        .name = "qc",
        .dialect = "qc",
        .description = "Translate the qasm program to QC",
    },
    {
        .name = "qco",
        .dialect = "qco",
        .description = "Then convert QC to QCO (qc-to-qco)",
    },
    {
        .name = "pbc",
        .dialect = "pbc",
        .description = "Then convert the Clifford+T gates to Pauli product "
                       "rotations (qco-to-pbc, normalize-global-phases)",
    },
    {
        .name = "absorbed",
        .dialect = "pbc",
        .description = "Then remove the Clifford rotations "
                       "(pbc-absorb-clifford-rotations)",
    },
    {
        .name = "layers",
        .dialect = "pbc",
        .description = "Then group the non-Clifford rotations into layers "
                       "(pbc-group-layers)",
        .layered = true,
    },
    {
        .name = "reduced",
        .dialect = "pbc",
        .description = "Then merge the non-Clifford rotations within the "
                       "layers (pbc-reduce-layers)",
        .layered = true,
    },
    {
        .name = "mcr-merge",
        .dialect = "pbc",
        .description = "Then merge the pi/8 rotations after exchanges by the "
                       "multi-product commutation relation (pbc-mcr-merge)",
        .layered = true,
    },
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
