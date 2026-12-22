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
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::pbc::harness {

/// Adds the dialects that the stages of the harness produce or read.
///
/// \param registry The registry that receives the dialects.
void registerHarnessDialects(DialectRegistry& registry);

/// The options of `runStages`.
struct StageOptions {
  /// Run canonicalize and CSE after the passes of each stage.
  bool simplify = false;
  /// Print the statistics of the passes of each stage to stderr after the
  /// stage. Pass statistics count only in builds with `LLVM_ENABLE_STATS`,
  /// which requires that `NDEBUG` is undefined or that
  /// `LLVM_FORCE_ENABLE_STATS` is set.
  bool statistics = false;
};

/// Adds the passes of one stage to a pass manager.
///
/// The `qc` stage has no pass of its own. With @p simplify, every stage then
/// runs canonicalize and CSE.
///
/// \param pm The pass manager that receives the passes.
/// \param stage The stage.
/// \param simplify True to add canonicalize and CSE after the passes.
void addStagePasses(PassManager& pm, Stage stage, bool simplify);

/// Runs the stages up to @p lastStage on a QC module.
///
/// The module must contain the `qc` stage, as the OpenQASM translation gives
/// it. Each stage starts from the IR of the stage before it. After each stage,
/// including `qc`, the function calls @p afterStage with the module and the
/// stage.
///
/// \param moduleOp The module. The stages change it in place.
/// \param lastStage The last stage to run.
/// \param options The options of each stage.
/// \param afterStage The callback after each stage. A failure stops the run.
/// \returns Failure if a pass or @p afterStage fails. A failed pass reports
///          its diagnostics through the context of @p moduleOp.
[[nodiscard]] LogicalResult
runStages(ModuleOp moduleOp, Stage lastStage, const StageOptions& options,
          llvm::function_ref<LogicalResult(ModuleOp, Stage)> afterStage);

} // namespace mlir::pbc::harness
