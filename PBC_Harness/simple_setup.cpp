/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Runtime/pipeline.h"
#include "Runtime/qasm_provider.h"
#include "Runtime/stages.h"
#include "Runtime/write_outputs.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>

// Namespaces
using namespace mlir;
using pbc::harness::Program;
using pbc::harness::Stage;

namespace {
enum class EmitKind : uint8_t { Stdout, File, Dot, Json, Qasm };

// The values of --program: a built-in program or the file that --input names.
enum class Source : uint8_t { Bell, CliffordT, File };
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
                     "(pbc-absorb-clifford-rotations)"),
          clEnumValN(Stage::Layers, "layers",
                     "Then group the non-Clifford rotations into layers "
                     "(pbc-group-layers)"),
          clEnumValN(Stage::Reduced, "reduced",
                     "Then merge the non-Clifford rotations within the "
                     "layers (pbc-reduce-layers)"),
          clEnumValN(Stage::MCR, "mcr",
                     "Then merge the pi/8 rotations after exchanges by the "
                     "multi-product commutation relation (pbc-mcr-merge)")),
      llvm::cl::init(Stage::QC));
  llvm::cl::opt<Source> source(
      "program", llvm::cl::desc("The qasm program to translate"),
      llvm::cl::values(
          clEnumValN(Source::Bell, "bell", "A Bell pair on two qubits"),
          clEnumValN(Source::CliffordT, "clifford-t",
                     "A Clifford+T program on three qubits, for the layer "
                     "stages"),
          clEnumValN(Source::File, "file",
                     "The OpenQASM file that --input names")),
      llvm::cl::init(Source::Bell));
  llvm::cl::opt<std::string> inputFile(
      "input",
      llvm::cl::desc("The OpenQASM file to translate. A relative path is "
                     "relative to PBC_Harness/inputs. Without --program, it "
                     "selects --program=file. With a built-in program, the "
                     "harness ignores it"),
      llvm::cl::value_desc("file"));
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
                     "that ran to PBC_Harness/outputs/<stage>-output.dot"),
          clEnumValN(EmitKind::Json, "json",
                     "Write the circuit of each PBC stage that ran to "
                     "PBC_Harness/outputs/<stage>-output.pbc.json, for "
                     "PBC_Harness/pbc_to_qiskit.py"),
          clEnumValN(EmitKind::Qasm, "qasm",
                     "Write each stage that ran as an OpenQASM 3 gate circuit "
                     "to PBC_Harness/outputs/<stage>-output.qasm")));
  llvm::cl::opt<bool> simplify(
      "simplify", llvm::cl::desc("Run canonicalize and CSE on the QC IR"),
      llvm::cl::init(false));
  llvm::cl::ParseCommandLineOptions(argc, argv, "PBC simple setup harness\n");
  // --input alone selects the file. A built-in program ignores --input, so a
  // launch config can always pass it and let --program select the source.
  const bool onlyInput = source.getNumOccurrences() == 0 && !inputFile.empty();
  const bool readFile = source == Source::File || onlyInput;
  if (readFile && inputFile.empty()) {
    llvm::errs() << "--program=file needs --input=<file>\n";
    return 1;
  }
  if (!readFile && !inputFile.empty()) {
    llvm::errs() << "Ignoring --input=" << inputFile
                 << ", because --program selects a built-in program\n";
  }

  const bool emitStdout =
      emitKinds.empty() || llvm::is_contained(emitKinds, EmitKind::Stdout);
  const pbc::harness::OutputKinds outputKinds{
      .file = llvm::is_contained(emitKinds, EmitKind::File),
      .dot = llvm::is_contained(emitKinds, EmitKind::Dot),
      .json = llvm::is_contained(emitKinds, EmitKind::Json),
      .qasm = llvm::is_contained(emitKinds, EmitKind::Qasm),
  };

  /*
   * Output preparation
   */
  if (!pbc::harness::prepareOutputDirectory()) {
    return 1;
  }

  /*
   * Preparing Dialects
   */
  DialectRegistry registry;
  pbc::harness::registerHarnessDialects(registry);
  MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  /*
   * Stages
   */
  OwningOpRef<ModuleOp> moduleOp =
      readFile ? pbc::harness::translateFile(inputFile, &context)
               : pbc::harness::translateProgram(source == Source::CliffordT
                                                    ? Program::CliffordT
                                                    : Program::Bell,
                                                &context);
  if (!moduleOp) {
    // been told errors go to the context, so I shouldn't need to do stuff here
    return 1;
  }

  auto afterStage = [&](ModuleOp stageModule, Stage stage) {
    if ((stage == Stage::Layers || stage == Stage::Reduced ||
         stage == Stage::MCR) &&
        !pbc::harness::printLayerSummaries(stageModule)) {
      return failure();
    }
    return success(pbc::harness::writeOutputs(stageModule, stage, outputKinds));
  };
  if (failed(pbc::harness::runStages(*moduleOp, lastStage, simplify,
                                     afterStage))) {
    return 1;
  }

  /*
   * Output MLIR
   */
  if (emitStdout) {
    moduleOp->print(llvm::outs());
  }
  return 0;
}
