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

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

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
enum class EmitMode : uint8_t { Stdout, File, Dot };
} // namespace

// Output files, relative to PBC_HARNESS_OUTPUT_DIR. The build sets that macro
// to PBC_Harness/outputs. Each stage uses its own files, so the stages can be
// compared.
static constexpr const char* QC_MLIR_OUTPUT_FILE = "qc-output.qc.mlir";
static constexpr const char* QC_DOT_OUTPUT_FILE = "qc-output.dot";
static constexpr const char* QCO_MLIR_OUTPUT_FILE = "qco-output.qco.mlir";
static constexpr const char* QCO_DOT_OUTPUT_FILE = "qco-output.dot";
static constexpr const char* PBC_MLIR_OUTPUT_FILE = "pbc-output.pbc.mlir";
static constexpr const char* PBC_DOT_OUTPUT_FILE = "pbc-output.dot";

// me code :)
int main(int argc, char** argv) {
  /*
   * Command Line Options
   */
  llvm::cl::opt<EmitMode> emitMode(
      "emit", llvm::cl::desc("Where to write the IR"),
      llvm::cl::values(
          clEnumValN(EmitMode::Stdout, "stdout", "Print the IR to stdout"),
          clEnumValN(EmitMode::File, "file",
                     "Write the IR to PBC_Harness/outputs/qc-output.qc.mlir "
                     "(qco-output.qco.mlir with --lower-to-qco, "
                     "pbc-output.pbc.mlir with --lower-to-pbc)"),
          clEnumValN(EmitMode::Dot, "dot",
                     "Write the view-op-graph Graphviz output to "
                     "PBC_Harness/outputs/qc-output.dot "
                     "(qco-output.dot with --lower-to-qco, pbc-output.dot "
                     "with --lower-to-pbc)")),
      llvm::cl::init(EmitMode::Stdout));
  llvm::cl::opt<bool> simplify(
      "simplify", llvm::cl::desc("Run canonicalize and CSE on the QC IR"),
      llvm::cl::init(false));
  llvm::cl::opt<bool> lowerQCO(
      "lower-to-qco",
      llvm::cl::desc("Convert the QC IR to QCO before emitting it"),
      llvm::cl::init(false));
  llvm::cl::opt<bool> lowerPBC(
      "lower-to-pbc",
      llvm::cl::desc("Convert the QC IR to QCO, then the Clifford+T gates to "
                     "Pauli product rotations, before emitting it"),
      llvm::cl::init(false));
  llvm::cl::ParseCommandLineOptions(argc, argv, "PBC simple setup harness\n");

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
   * QC(O)-MLIR preparation
   */
  std::string qasmString = BELL_STATE_QASM;
  auto moduleOp = qc::translateOpenQASMToQC(qasmString, &context);
  if (!moduleOp) {
    // been told errors go to the context, so I shouldn't need to do stuff here
    return 1;
  }

  if (simplify) {
    PassManager pm(&context);
    // Canonicalizer moves constants to function start and merges equal
    // constants.
    pm.addPass(createCanonicalizerPass());
    // CSE  merges equal operations without side effects.
    pm.addPass(createCSEPass());
    if (failed(pm.run(*moduleOp))) {
      return 1;
    }
  }

  if (lowerQCO || lowerPBC) {
    PassManager pm(&context);
    pm.addPass(createQCToQCO());
    if (failed(pm.run(*moduleOp))) {
      return 1;
    }
  }

  if (lowerPBC) {
    PassManager pm(&context);
    pm.addPass(pbc::createQCOToPBC());
    // qco-to-pbc adds one global phase for each gate. This merges them.
    pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
    if (failed(pm.run(*moduleOp))) {
      return 1;
    }
  }

  /*
   * Output MLIR
   */
  if (emitMode == EmitMode::Stdout) {
    moduleOp->print(llvm::outs());
    return 0;
  }

  llvm::SmallString<128> outputFile(PBC_HARNESS_OUTPUT_DIR);
  std::error_code ec = llvm::sys::fs::create_directories(outputFile);
  if (ec) {
    llvm::errs() << "Cannot create " << outputFile << ": " << ec.message()
                 << "\n";
    return 1;
  }
  const bool file = emitMode == EmitMode::File;
  if (lowerPBC) {
    llvm::sys::path::append(outputFile,
                            file ? PBC_MLIR_OUTPUT_FILE : PBC_DOT_OUTPUT_FILE);
  } else if (lowerQCO) {
    llvm::sys::path::append(outputFile,
                            file ? QCO_MLIR_OUTPUT_FILE : QCO_DOT_OUTPUT_FILE);
  } else {
    llvm::sys::path::append(outputFile,
                            file ? QC_MLIR_OUTPUT_FILE : QC_DOT_OUTPUT_FILE);
  }
  llvm::raw_fd_ostream os(outputFile, ec);
  if (ec) {
    llvm::errs() << "Cannot open " << outputFile << ": " << ec.message()
                 << "\n";
    return 1;
  }

  if (emitMode == EmitMode::File) {
    moduleOp->print(os);
    return 0;
  }

  // The pass does not change the IR. It only prints the graph to the stream.
  auto pm = PassManager::on<ModuleOp>(&context);
  pm.addPass(createViewOpGraphPass(os));
  if (failed(pm.run(moduleOp->getOperation()))) {
    return 1;
  }

  return 0;
}
