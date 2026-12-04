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
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/ViewOpGraph.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <system_error>
#include <utility>

namespace mlir::pbc::harness {

namespace {

// Returns the path of an output file in PBC_HARNESS_OUTPUT_DIR.
llvm::SmallString<128> outputPath(const StageInfo& stage, StringRef suffix) {
  llvm::SmallString<128> path(PBC_HARNESS_OUTPUT_DIR);
  llvm::sys::path::append(path, stage.name + "-output" + suffix);
  return path;
}

llvm::SmallString<16> mlirSuffix(const StageInfo& stage) {
  return llvm::SmallString<16>({".", stage.dialect, ".mlir"});
}

// Removes the IR, graph, image, circuit, and OpenQASM file of the stage. Files
// that do not exist are ignored.
bool removeOutputs(const StageInfo& stage) {
  for (const auto& path : {
           outputPath(stage, mlirSuffix(stage)),
           outputPath(stage, ".dot"),
           outputPath(stage, ".png"),
           outputPath(stage, ".pbc.json"),
           outputPath(stage, ".qasm"),
       }) {
    if (std::error_code ec =
            llvm::sys::fs::remove(path, /*IgnoreNonExisting=*/true)) {
      llvm::errs() << "Cannot remove " << path << ": " << ec.message() << "\n";
      return false;
    }
  }
  return true;
}

// Writes the text to the output file of the stage with the suffix.
bool writeTextFile(const StageInfo& stage, StringRef suffix, StringRef text) {
  auto path = outputPath(stage, suffix);
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
    return false;
  }
  os << text;
  return true;
}

// Writes the circuit of a PBC stage as JSON for PBC_Harness/pbc_to_qiskit.py.
// The export writes nothing if it fails, so no file is created then.
bool writeCircuitJSON(ModuleOp moduleOp, const StageInfo& stage) {
  std::string text;
  llvm::raw_string_ostream buffer(text);
  if (failed(exportCircuitJSON(moduleOp, stage.name, buffer))) {
    llvm::errs() << "Cannot export the circuit of the stage " << stage.name
                 << "\n";
    return false;
  }
  return writeTextFile(stage, ".pbc.json", text);
}

// Writes the program of the stage as an OpenQASM 3 gate circuit, so that tools
// that share no code with the harness, such as Qiskit, can check it. The
// translation consumes its module, and the later stages need the IR of this
// stage, so the export works on a copy.
bool writeQasm(ModuleOp moduleOp, const StageInfo& stage) {
  OwningOpRef<ModuleOp> copy(moduleOp.clone());
  auto pm = PassManager::on<ModuleOp>(moduleOp.getContext());
  if (isPBCStage(stage)) {
    pm.addPass(createInlineLayers());
    pm.addPass(createPBCToQCO());
    pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  }
  if (stage.dialect != "qc") {
    pm.addPass(createQCOToQC());
  }
  if (failed(pm.run(*copy))) {
    llvm::errs() << "Cannot lower the stage " << stage.name << " to QC\n";
    return false;
  }
  std::string text;
  llvm::raw_string_ostream buffer(text);
  if (failed(qc::translateQCToOpenQASM3(std::move(copy), buffer))) {
    llvm::errs() << "Cannot translate the stage " << stage.name
                 << " to OpenQASM 3\n";
    return false;
  }
  return writeTextFile(stage, ".qasm", text);
}

} // namespace

bool prepareOutputDirectory() {
  if (std::error_code ec =
          llvm::sys::fs::create_directories(PBC_HARNESS_OUTPUT_DIR)) {
    llvm::errs() << "Cannot create " << PBC_HARNESS_OUTPUT_DIR << ": "
                 << ec.message() << "\n";
    return false;
  }
  for (const auto& stage : STAGES) {
    if (!removeOutputs(stage)) {
      return false;
    }
  }
  return true;
}

bool writeOutputs(ModuleOp moduleOp, Stage stage, const OutputKinds& kinds) {
  const auto& info = stageInfo(stage);
  if (kinds.file) {
    auto path = outputPath(info, mlirSuffix(info));
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec);
    if (ec) {
      llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
      return false;
    }
    moduleOp->print(os);
  }
  if (kinds.dot) {
    auto path = outputPath(info, ".dot");
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec);
    if (ec) {
      llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
      return false;
    }
    // The pass does not change the IR. It only prints the graph to the stream.
    auto pm = PassManager::on<ModuleOp>(moduleOp.getContext());
    pm.addPass(createViewOpGraphPass(os));
    if (failed(pm.run(moduleOp.getOperation()))) {
      return false;
    }
  }
  if (kinds.json && isPBCStage(info) && !writeCircuitJSON(moduleOp, info)) {
    return false;
  }
  if (kinds.qasm) {
    return writeQasm(moduleOp, info);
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
