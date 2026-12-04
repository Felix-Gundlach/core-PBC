/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"
#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"

#include "Analysis/Layering.h"
#include "Conversion/PBCToQCO.h"
#include "Conversion/QCOToPBC.h"
#include "Export/CircuitJSON.h"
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
#include "mlir/IR/OwningOpRef.h"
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
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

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

// A Clifford+T program for the layer stages. After Clifford absorption, the
// two T gates on q[0] are X rotations in one layer, which pbc-reduce-layers
// merges into a π/4 rotation that the measurements absorb. The T-H-T sequences
// on q[1] and q[2] need two layers each. They are independent, but Litinski's
// naive partition of the program order takes three layers for them, and
// pbc-group-layers packs them into two.
extern const char* const CLIFFORD_T_QASM;
const char* const CLIFFORD_T_QASM = R"(OPENQASM 3.0;
include "stdgates.inc";

qubit[3] q;
bit[3] c;

h q[0];
t q[0];
cx q[0], q[1];
t q[0];
t q[1];
h q[1];
t q[1];
t q[2];
h q[2];
t q[2];

c = measure q;
)";

namespace {
enum class Program : uint8_t { Bell, CliffordT };
// The stages run in this order. Each stage starts from the IR of the stage
// before it.
enum class Stage : uint8_t { QC, QCO, PBC, Absorbed, Reduced, Layers };
enum class EmitKind : uint8_t { Stdout, File, Dot, Json, Qasm };

struct StageInfo {
  // Stem of the output files: <name>-output.<dialect>.mlir, <name>-output.dot,
  // <name>-output.png, <name>-output.pbc.json, and <name>-output.qasm.
  StringRef name;
  // Dialect of the operations that the stage produces, for the file extension.
  StringRef dialect;
};

constexpr auto STAGES = std::to_array<StageInfo>({
    {.name = "qc", .dialect = "qc"},
    {.name = "qco", .dialect = "qco"},
    {.name = "pbc", .dialect = "pbc"},
    {.name = "absorbed", .dialect = "pbc"},
    {.name = "reduced", .dialect = "pbc"},
    {.name = "layers", .dialect = "pbc"},
});

// Returns the path of the input file. A relative path is relative to
// PBC_HARNESS_INPUT_DIR. The build sets that macro to PBC_Harness/inputs.
llvm::SmallString<128> inputPath(StringRef file) {
  if (llvm::sys::path::is_absolute(file)) {
    return llvm::SmallString<128>(file);
  }
  llvm::SmallString<128> path(PBC_HARNESS_INPUT_DIR);
  llvm::sys::path::append(path, file);
  return path;
}

// Translates the OpenQASM file to QC. Diagnostics refer to the file name.
// Returns a null module if the file cannot be read or translated.
OwningOpRef<ModuleOp> translateFile(StringRef file, MLIRContext* context) {
  auto path = inputPath(file);
  auto buffer = llvm::MemoryBuffer::getFile(path, /*IsText=*/true);
  if (std::error_code ec = buffer.getError()) {
    llvm::errs() << "Cannot read " << path << ": " << ec.message() << "\n";
    return nullptr;
  }
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*buffer), llvm::SMLoc());
  return qc::translateOpenQASMToQC(sourceMgr, context);
}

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

// Returns true if the stage produces a PBC program, which the circuit export
// supports.
bool isPBCStage(const StageInfo& stage) { return stage.dialect == "pbc"; }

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

// Writes the circuit of a PBC stage as JSON for PBC_Harness/pbc_to_qiskit.py.
// The export writes nothing if it fails, so no file is created then.
bool writeCircuitJSON(ModuleOp moduleOp, const StageInfo& stage) {
  std::string text;
  llvm::raw_string_ostream buffer(text);
  if (failed(pbc::exportCircuitJSON(moduleOp, stage.name, buffer))) {
    llvm::errs() << "Cannot export the circuit of the stage " << stage.name
                 << "\n";
    return false;
  }
  auto path = outputPath(stage, ".pbc.json");
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
    return false;
  }
  os << text;
  return true;
}

// Writes the program of the stage as an OpenQASM 3 gate circuit, so that tools
// that share no code with the harness, such as Qiskit, can check it. The
// translation consumes its module, and the later stages need the IR of this
// stage, so the export works on a copy. A PBC stage is lowered to QCO first
// (pbc-inline-layers, pbc-to-qco, normalize-global-phases), and every stage
// after qc is converted to QC (qco-to-qc). The global phase is a top-level
// gphase statement.
bool writeQasm(ModuleOp moduleOp, const StageInfo& stage, Stage stageKind) {
  OwningOpRef<ModuleOp> copy(moduleOp.clone());
  auto pm = PassManager::on<ModuleOp>(moduleOp.getContext());
  if (isPBCStage(stage)) {
    pm.addPass(pbc::createInlineLayers());
    pm.addPass(pbc::createPBCToQCO());
    pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  }
  if (stageKind != Stage::QC) {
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
  auto path = outputPath(stage, ".qasm");
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "Cannot open " << path << ": " << ec.message() << "\n";
    return false;
  }
  os << text;
  return true;
}

// Writes the IR, the view-op-graph Graphviz graph, for a PBC stage the circuit
// JSON, and the OpenQASM 3 circuit of the stage, as requested.
bool writeOutputs(ModuleOp moduleOp, const StageInfo& stage, Stage stageKind,
                  bool file, bool dot, bool json, bool qasm) {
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
  if (json && isPBCStage(stage) && !writeCircuitJSON(moduleOp, stage)) {
    return false;
  }
  if (qasm) {
    return writeQasm(moduleOp, stage, stageKind);
  }
  return true;
}
} // namespace

// Prints the rotation and layer counts of each function to stderr, so that
// stdout keeps only the IR.
static bool printLayerSummaries(ModuleOp moduleOp) {
  bool succeededAll = true;
  moduleOp.walk([&](func::FuncOp func) {
    auto summary = pbc::summarizeLayers(func);
    if (failed(summary)) {
      succeededAll = false;
      return;
    }
    llvm::errs() << "Layers of @" << func.getSymName() << ":\n";
    summary->print(llvm::errs());
  });
  return succeededAll;
}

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
          clEnumValN(Stage::Reduced, "reduced",
                     "Then merge the non-Clifford rotations within layers "
                     "(pbc-reduce-layers)"),
          clEnumValN(Stage::Layers, "layers",
                     "Then group the non-Clifford rotations into layers "
                     "(pbc-group-layers)")),
      llvm::cl::init(Stage::QC));
  llvm::cl::opt<Program> program(
      "program", llvm::cl::desc("The qasm program to translate"),
      llvm::cl::values(
          clEnumValN(Program::Bell, "bell", "A Bell pair on two qubits"),
          clEnumValN(Program::CliffordT, "clifford-t",
                     "A Clifford+T program on three qubits, for the layer "
                     "stages")),
      llvm::cl::init(Program::Bell));
  llvm::cl::opt<std::string> inputFile(
      "input",
      llvm::cl::desc("Translate this OpenQASM file instead of a built-in "
                     "program. A relative path is relative to "
                     "PBC_Harness/inputs"),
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
  if (!inputFile.empty() && program.getNumOccurrences() > 0) {
    llvm::errs() << "Give either --program or --input, not both\n";
    return 1;
  }

  const bool emitStdout =
      emitKinds.empty() || llvm::is_contained(emitKinds, EmitKind::Stdout);
  const bool emitFile = llvm::is_contained(emitKinds, EmitKind::File);
  const bool emitDot = llvm::is_contained(emitKinds, EmitKind::Dot);
  const bool emitJson = llvm::is_contained(emitKinds, EmitKind::Json);
  const bool emitQasm = llvm::is_contained(emitKinds, EmitKind::Qasm);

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
  OwningOpRef<ModuleOp> moduleOp;
  if (!inputFile.empty()) {
    moduleOp = translateFile(inputFile, &context);
  } else {
    moduleOp = qc::translateOpenQASMToQC(
        program == Program::Bell ? BELL_STATE_QASM : CLIFFORD_T_QASM, &context);
  }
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
    case Stage::Reduced:
      // The statistics go to stderr after the run.
      // pm.enableStatistics();
      pm.addPass(pbc::createReduceLayers());
      break;
    case Stage::Layers:
      // pm.enableStatistics();
      pm.addPass(pbc::createGroupLayers());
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
    if ((stage == Stage::Reduced || stage == Stage::Layers) &&
        !printLayerSummaries(*moduleOp)) {
      return 1;
    }

    if (!writeOutputs(*moduleOp, STAGES[i], stage, emitFile, emitDot, emitJson,
                      emitQasm)) {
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
