/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "Conversion/QCOToPBC.h"
#include "IR/PBCDialect.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/ViewOpGraph.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <system_error>

// Namespaces
using namespace mlir;

// Target Programs
extern const char* const BELL_STATE_QASM;
const char* const BELL_STATE_QASM = R"(OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;

h q[0];
cx q[0], q[1];

c = measure q;
)";

namespace {
// The stages run in this order. Each stage starts from the IR of the stage
// before it.
enum class Stage : uint8_t { QC, QCO, PBC, Absorbed };
enum class EmitKind : uint8_t { Stdout, File, Dot };

struct StageInfo {
  // Stem of the output files: <name>-output.<dialect>.mlir, <name>-output.dot
  // and <name>-output.png.
  StringRef name;
  // Dialect of the operations that the stage produces, for the file extension.
  StringRef dialect;
};

constexpr std::array<StageInfo, 4> STAGES = {
    {{.name = "qc", .dialect = "qc"},
     {.name = "qco", .dialect = "qco"},
     {.name = "pbc", .dialect = "pbc"},
     {.name = "absorbed", .dialect = "pbc"}}};

// Returns the path of an output file in PBC_HARNESS_OUTPUT_DIR. The build sets
// that macro to PBC_Harness/outputs.
llvm::SmallString<128> outputPath(const StageInfo& stage, StringRef suffix) {
  llvm::SmallString<128> path(PBC_HARNESS_OUTPUT_DIR);
  llvm::sys::path::append(path, stage.name + "-output" + suffix);
  return path;
}

llvm::SmallString<16> mlirSuffix(const StageInfo& stage) {
  return llvm::SmallString<16>({".", stage.dialect, ".mlir"});
}

// Removes the IR, graph and image of the stage. Files that do not exist are
// ignored.
bool removeOutputs(const StageInfo& stage) {
  for (const auto& path :
       {outputPath(stage, mlirSuffix(stage)), outputPath(stage, ".dot"),
        outputPath(stage, ".png")}) {
    if (std::error_code ec =
            llvm::sys::fs::remove(path, /*IgnoreNonExisting=*/true)) {
      llvm::errs() << "Cannot remove " << path << ": " << ec.message() << "\n";
      return false;
    }
  }
  return true;
}

// Writes the IR and the view-op-graph Graphviz graph of the stage, as
// requested.
bool writeOutputs(ModuleOp moduleOp, const StageInfo& stage, bool file,
                  bool dot) {
  if (file) {
    auto path = outputPath(stage, mlirSuffix(stage));
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec);
    if (ec) {
      llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
      return false;
    }
    moduleOp->print(os);
  }
  if (dot) {
    auto path = outputPath(stage, ".dot");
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
  return true;
}
} // namespace

// me code :)
int main(int argc, char** argv) {
  /*
   * Command Line Options
   */
  llvm::cl::opt<Stage> lastStage(
      "stage", llvm::cl::desc("The last stage to run"),
      llvm::cl::values(
          clEnumValN(Stage::QC, "qc", "Translate the qasm program to QC"),
          clEnumValN(Stage::QCO, "qco", "Then convert QC to QCO (qc-to-qco)"),
          clEnumValN(Stage::PBC, "pbc",
                     "Then convert the Clifford+T gates to Pauli product "
                     "rotations (qco-to-pbc, normalize-global-phases)"),
          clEnumValN(Stage::Absorbed, "absorbed",
                     "Then remove the Clifford rotations "
                     "(pbc-absorb-clifford-rotations)")),
      llvm::cl::init(Stage::QC));
  llvm::cl::list<EmitKind> emitKinds(
      "emit",
      llvm::cl::desc("Comma-separated list of outputs (default: stdout)"),
      llvm::cl::CommaSeparated,
      llvm::cl::values(
          clEnumValN(EmitKind::Stdout, "stdout",
                     "Print the IR of the last stage to stdout"),
          clEnumValN(EmitKind::File, "file",
                     "Write the IR of each stage that ran to "
                     "PBC_Harness/outputs/<stage>-output.<dialect>.mlir"),
          clEnumValN(EmitKind::Dot, "dot",
                     "Write the view-op-graph Graphviz graph of each stage "
                     "that ran to PBC_Harness/outputs/<stage>-output.dot")));
  llvm::cl::opt<bool> simplify(
      "simplify", llvm::cl::desc("Run canonicalize and CSE on the QC IR"),
      llvm::cl::init(false));
  llvm::cl::ParseCommandLineOptions(argc, argv, "PBC simple setup harness\n");

  const bool emitStdout =
      emitKinds.empty() || llvm::is_contained(emitKinds, EmitKind::Stdout);
  const bool emitFile = llvm::is_contained(emitKinds, EmitKind::File);
  const bool emitDot = llvm::is_contained(emitKinds, EmitKind::Dot);

  /*
   * Output preparation
   */
  // Remove the files of all stages first, so that the directory contains only
  // the outputs of this run, even if a stage fails.
  if (std::error_code ec =
          llvm::sys::fs::create_directories(PBC_HARNESS_OUTPUT_DIR)) {
    llvm::errs() << "Cannot create " << PBC_HARNESS_OUTPUT_DIR << ": "
                 << ec.message() << "\n";
    return 1;
  }
  for (const auto& stage : STAGES) {
    if (!removeOutputs(stage)) {
      return 1;
    }
  }

  /*
   * Preparing Dialects
   */
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                  math::MathDialect, memref::MemRefDialect,
                  mlir::mqt::MQTDialect, pbc::PBCDialect, qc::QCDialect,
                  qco::QCODialect, qtensor::QTensorDialect, scf::SCFDialect>();
  MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  /*
   * Stages
   */
  std::string qasmString = BELL_STATE_QASM;
  auto moduleOp = qc::translateOpenQASMToQC(qasmString, &context);
  if (!moduleOp) {
    // been told errors go to the context, so I shouldn't need to do stuff here
    return 1;
  }

  for (size_t i = 0; i < STAGES.size(); ++i) {
    const auto stage = static_cast<Stage>(i);
    if (stage > lastStage) {
      break;
    }

    PassManager pm(&context);
    switch (stage) {
    case Stage::QC:
      break;
    case Stage::QCO:
      pm.addPass(createQCToQCO());
      break;
    case Stage::PBC:
      pm.addPass(pbc::createQCOToPBC());
      // qco-to-pbc adds one global phase for each gate. This merges them.
      pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
      break;
    case Stage::Absorbed:
      pm.addPass(pbc::createAbsorbCliffordRotations());
      break;
    }

    if (simplify) {
      // Canonicalizer moves constants to function start and merges equal
      // constants.
      pm.addPass(createCanonicalizerPass());
      // CSE merges equal operations without side effects.
      pm.addPass(createCSEPass());
    }

    if (failed(pm.run(*moduleOp))) {
      return 1;
    }

    if (!writeOutputs(*moduleOp, STAGES[i], emitFile, emitDot)) {
      return 1;
    }
  }

  /*
   * Output MLIR
   */
  if (emitStdout) {
    moduleOp->print(llvm::outs());
  }
  return 0;
}
