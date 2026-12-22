/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Runtime/write_outputs.h"

#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"

#include "Analysis/Layering.h"
#include "Conversion/PBCToQCO.h"
#include "Export/CircuitJSON.h"
#include "Runtime/stages.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/ViewOpGraph.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <string>
#include <system_error>
#include <utility>

namespace mlir::pbc::harness {

// Returns the path of an output file in PBC_HARNESS_OUTPUT_DIR.
static llvm::SmallString<128> outputPath(const StageInfo& stage,
                                         StringRef suffix) {
  llvm::SmallString<128> path(PBC_HARNESS_OUTPUT_DIR);
  llvm::sys::path::append(path, stage.name + "-output" + suffix);
  return path;
}

static llvm::SmallString<16> mlirSuffix(const StageInfo& stage) {
  return llvm::SmallString<16>({".", stage.dialect, ".mlir"});
}

// Removes the IR, graph, image, circuit, and OpenQASM file of the stage. Files
// that do not exist are ignored.
static bool removeOutputs(const StageInfo& stage) {
  const std::array paths = {
      outputPath(stage, mlirSuffix(stage)),
      outputPath(stage, ".dot"),
      outputPath(stage, ".png"),
      outputPath(stage, ".pbc.json"),
      outputPath(stage, ".qasm"),
  };
  return llvm::all_of(paths, [](const llvm::SmallString<128>& path) {
    if (std::error_code ec =
            llvm::sys::fs::remove(path, /*IgnoreNonExisting=*/true)) {
      llvm::errs() << "Cannot remove " << path << ": " << ec.message() << "\n";
      return false;
    }
    return true;
  });
}

// Opens the output file of the stage with the suffix and passes its stream to
// the callback, which writes the content and returns false on failure.
static bool
writeOutputFile(const StageInfo& stage, StringRef suffix,
                llvm::function_ref<bool(llvm::raw_ostream&)> write) {
  auto path = outputPath(stage, suffix);
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
    return false;
  }
  return write(os);
}

// Writes the text to the output file of the stage with the suffix.
static bool writeTextFile(const StageInfo& stage, StringRef suffix,
                          StringRef text) {
  return writeOutputFile(stage, suffix, [&](llvm::raw_ostream& os) {
    os << text;
    return true;
  });
}

FailureOr<std::string> exportCircuitJSONText(ModuleOp moduleOp, Stage stage) {
  const auto& info = stageInfo(stage);
  assert(isPBCStage(info) && "the JSON export needs a PBC stage");
  std::string text;
  llvm::raw_string_ostream buffer(text);
  if (failed(exportCircuitJSON(moduleOp, info.name, buffer))) {
    return emitError(moduleOp.getLoc())
           << "cannot export the circuit of the stage " << info.name;
  }
  return text;
}

// The translation consumes its module, and the later stages need the IR of
// this stage, so the export works on a copy.
FailureOr<std::string> exportQasmText(ModuleOp moduleOp, Stage stage) {
  const auto& info = stageInfo(stage);
  OwningOpRef<ModuleOp> copy(moduleOp.clone());
  auto pm = PassManager::on<ModuleOp>(moduleOp.getContext());
  if (isPBCStage(info)) {
    pm.addPass(createInlineLayers());
    pm.addPass(createPBCToQCO());
    pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  }
  if (info.dialect != "qc") {
    pm.addPass(createQCOToQC());
  }
  if (failed(pm.run(*copy))) {
    return emitError(moduleOp.getLoc())
           << "cannot lower the stage " << info.name << " to QC";
  }
  auto text = qc::translateQCToOpenQASM3(std::move(copy));
  if (failed(text)) {
    return emitError(moduleOp.getLoc())
           << "cannot translate the stage " << info.name << " to OpenQASM 3";
  }
  return text;
}

bool prepareOutputDirectory() {
  if (std::error_code ec =
          llvm::sys::fs::create_directories(PBC_HARNESS_OUTPUT_DIR)) {
    llvm::errs() << "Cannot create " << PBC_HARNESS_OUTPUT_DIR << ": "
                 << ec.message() << "\n";
    return false;
  }
  return llvm::all_of(STAGES, removeOutputs);
}

bool writeOutputs(ModuleOp moduleOp, Stage stage, const OutputKinds& kinds) {
  const auto& info = stageInfo(stage);
  if (kinds.file &&
      !writeOutputFile(info, mlirSuffix(info), [&](llvm::raw_ostream& os) {
        moduleOp->print(os);
        return true;
      })) {
    return false;
  }
  if (kinds.dot && !writeOutputFile(info, ".dot", [&](llvm::raw_ostream& os) {
        // The pass does not change the IR. It only prints the graph to the
        // stream.
        auto pm = PassManager::on<ModuleOp>(moduleOp.getContext());
        pm.addPass(createViewOpGraphPass(os));
        return succeeded(pm.run(moduleOp.getOperation()));
      })) {
    return false;
  }
  if (kinds.json && isPBCStage(info)) {
    auto text = exportCircuitJSONText(moduleOp, stage);
    if (failed(text) || !writeTextFile(info, ".pbc.json", *text)) {
      return false;
    }
  }
  if (kinds.qasm) {
    auto text = exportQasmText(moduleOp, stage);
    return succeeded(text) && writeTextFile(info, ".qasm", *text);
  }
  return true;
}

bool printLayerSummaries(ModuleOp moduleOp) {
  bool succeededAll = true;
  moduleOp.walk([&](func::FuncOp func) {
    auto summary = summarizeLayers(func);
    if (failed(summary)) {
      succeededAll = false;
      return;
    }
    llvm::errs() << "Layers of @" << func.getSymName() << ":\n";
    summary->print(llvm::errs());
  });
  return succeededAll;
}

} // namespace mlir::pbc::harness
