/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Runtime/stage_export.h"

#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "Runtime/pipeline.h"
#include "Runtime/stages.h"
#include "Runtime/write_outputs.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>

namespace mlir::pbc::harness {

// Returns the PBC stage with the name, if there is one.
static std::optional<Stage> findPBCStage(StringRef name) {
  for (size_t i = 0; i < STAGES.size(); ++i) {
    if (STAGES[i].name == name && isPBCStage(STAGES[i])) {
      return static_cast<Stage>(i);
    }
  }
  return std::nullopt;
}

// Returns the failure result with the message. The diagnostics follow the
// message, or a note if there are none.
static StageExport exportFailure(StringRef message, StringRef diagnostics) {
  StageExport result;
  result.status = StageExport::Status::Failure;
  result.message = message.str();
  result.message +=
      diagnostics.empty() ? StringRef(" (no diagnostics)") : StringRef(":\n");
  result.message += diagnostics;
  return result;
}

StageExport exportStage(StringRef qasm, StringRef stage, bool simplify) {
  const auto lastStage = findPBCStage(stage);
  if (!lastStage) {
    StageExport result;
    result.status = StageExport::Status::InvalidStage;
    result.message = "'" + stage.str() + "' is not a PBC stage; use one of:";
    StringRef separator = " ";
    for (const auto& candidate : STAGES) {
      if (isPBCStage(candidate)) {
        result.message += separator;
        result.message += candidate.name;
        separator = ", ";
      }
    }
    return result;
  }
  const auto& info = stageInfo(*lastStage);

  DialectRegistry registry;
  registerHarnessDialects(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  // The handler prints each diagnostic with its line of the program.
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(qasm, "<input>",
                                       /*RequiresNullTerminator=*/false),
      llvm::SMLoc());
  std::string diagnostics;
  llvm::raw_string_ostream diagnosticStream(diagnostics);
  const SourceMgrDiagnosticHandler handler(sourceMgr, &context,
                                           diagnosticStream);

  auto moduleOp = qc::translateOpenQASMToQC(sourceMgr, &context);
  if (!moduleOp) {
    return exportFailure("cannot translate the OpenQASM program to QC",
                         diagnostics);
  }
  if (failed(runStages(*moduleOp, *lastStage, {.simplify = simplify},
                       [](ModuleOp, Stage) { return success(); }))) {
    return exportFailure(("cannot run the stages up to " + info.name).str(),
                         diagnostics);
  }
  auto circuitJSON = exportCircuitJSONText(*moduleOp, *lastStage);
  auto qasmText = exportQasmText(*moduleOp, *lastStage);
  if (failed(circuitJSON) || failed(qasmText)) {
    return exportFailure(("cannot export the stage " + info.name).str(),
                         diagnostics);
  }

  StageExport result;
  result.circuitJSON = std::move(*circuitJSON);
  result.qasm = std::move(*qasmText);
  return result;
}

} // namespace mlir::pbc::harness
