/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Runtime/rotation_pipeline.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Conversion/PBCToQCO.h"
#include "Conversion/QCOToPBC.h"
#include "Export/CircuitJSON.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Runtime/pipeline.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace mlir::pbc::harness {

// The angle exponent of a π/8 rotation.
static constexpr uint64_t PI_8_ANGLE_EXPONENT = 3;

// The name of the source buffer that holds the rotations, one on each line.
// The rotation with index i has the location <rotations>:<i + 1>:1.
static constexpr StringRef ROTATIONS_BUFFER_NAME = "<rotations>";

namespace {
/// A rotation `±P` of the input list.
struct InputRotation {
  Sign sign = Sign::Plus;
  /// Letter `i` acts on qubit `i`.
  SmallVector<Pauli> letters;
};
} // namespace

// Registers the passes that a pipeline can name. MLIR's pass registry is
// global, so the passes are registered once for the process.
static void registerPipelinePasses() {
  [[maybe_unused]] static const bool PASSES_REGISTERED = [] {
    registerPBCTransformsPasses();
    registerQCOToPBCPasses();
    registerPBCToQCOPasses();
    registerCanonicalizerPass();
    registerCSEPass();
    return true;
  }();
}

// Returns the result with the status and the message.
static RotationPipelineResult
pipelineFailure(RotationPipelineResult::Status status, std::string message) {
  RotationPipelineResult result;
  result.status = status;
  result.message = std::move(message);
  return result;
}

// Returns the failure result with the message. The diagnostics follow the
// message, or a note if there are none.
static RotationPipelineResult pipelineFailure(StringRef message,
                                              StringRef diagnostics) {
  std::string text = message.str();
  text +=
      diagnostics.empty() ? StringRef(" (no diagnostics)") : StringRef(":\n");
  text += diagnostics;
  return pipelineFailure(RotationPipelineResult::Status::Failure,
                         std::move(text));
}

// Parses the rotation list. On failure, writes the reason to @p error. The
// rotations are counted from 1, as the lines of their locations.
static FailureOr<SmallVector<InputRotation>>
parseRotations(ArrayRef<std::string> rotations, llvm::raw_ostream& error) {
  if (rotations.empty()) {
    error << "the rotation list is empty";
    return failure();
  }
  SmallVector<InputRotation> parsed;
  parsed.reserve(rotations.size());
  for (auto [index, text] : llvm::enumerate(rotations)) {
    auto reject = [&, index = index, &text = text]() -> llvm::raw_ostream& {
      return error << "rotation " << index + 1 << " ('" << text << "') ";
    };
    StringRef product(text);
    InputRotation rotation;
    if (product.consume_front("-")) {
      rotation.sign = Sign::Minus;
    } else if (!product.consume_front("+")) {
      reject() << "does not start with '+' or '-'";
      return failure();
    }
    if (product.empty()) {
      reject() << "has no Pauli product";
      return failure();
    }
    for (size_t i = 0; i < product.size(); ++i) {
      const auto pauli = symbolizePauli(product.substr(i, 1));
      if (!pauli) {
        reject() << "has the letter '" << product[i] << "'; use I, X, Y, or Z";
        return failure();
      }
      rotation.letters.push_back(*pauli);
    }
    if (llvm::all_of(rotation.letters,
                     [](Pauli pauli) { return pauli == Pauli::I; })) {
      reject() << "has no letter other than I";
      return failure();
    }
    if (!parsed.empty() &&
        rotation.letters.size() != parsed.front().letters.size()) {
      reject() << "has " << rotation.letters.size()
               << " letters, but rotation 1 has "
               << parsed.front().letters.size();
      return failure();
    }
    parsed.push_back(std::move(rotation));
  }
  return parsed;
}

// Builds the program of runRotationPipeline: @main allocates the qubits,
// applies the rotations on the qubits whose letter is not I, and sinks the
// qubits.
static OwningOpRef<ModuleOp> buildProgram(MLIRContext* context,
                                          ArrayRef<InputRotation> rotations) {
  OpBuilder builder(context);
  const Location unknown = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(unknown);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, unknown, "main",
                                   builder.getFunctionType({}, {}));
  mlir::mqt::setEntryPoint(main);
  builder.setInsertionPointToStart(main.addEntryBlock());

  SmallVector<Value> qubits;
  for (size_t q = 0; q < rotations.front().letters.size(); ++q) {
    qubits.push_back(qco::AllocOp::create(builder, unknown).getResult());
  }
  SmallVector<Value> operands;
  SmallVector<Pauli> letters;
  SmallVector<size_t> targets;
  for (auto [index, rotation] : llvm::enumerate(rotations)) {
    operands.clear();
    letters.clear();
    targets.clear();
    for (auto [q, letter] : llvm::enumerate(rotation.letters)) {
      if (letter != Pauli::I) {
        operands.push_back(qubits[q]);
        letters.push_back(letter);
        targets.push_back(q);
      }
    }
    const auto loc = FileLineColLoc::get(context, ROTATIONS_BUFFER_NAME,
                                         index + 1, /*column=*/1);
    auto op = PPROp::create(builder, loc, operands, letters, rotation.sign,
                            PI_8_ANGLE_EXPONENT);
    for (auto [q, result] : llvm::zip_equal(targets, op.getQubitsOut())) {
      qubits[q] = result;
    }
  }
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, unknown, qubit);
  }
  func::ReturnOp::create(builder, unknown);
  return moduleOp;
}

RotationPipelineResult runRotationPipeline(ArrayRef<std::string> rotations,
                                           StringRef pipeline, bool emitIR) {
  std::string error;
  llvm::raw_string_ostream errorStream(error);
  auto parsed = parseRotations(rotations, errorStream);
  if (failed(parsed)) {
    return pipelineFailure(RotationPipelineResult::Status::InvalidInput,
                           std::move(error));
  }

  DialectRegistry registry;
  registerHarnessDialects(registry);
  // The authors' MCR compiler is single-threaded, so the passes run on one
  // thread, too.
  MLIRContext context(registry, MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();

  registerPipelinePasses();
  auto pm = PassManager::on<ModuleOp>(&context);
  // The time must not include the verification. The checks after the run
  // verify the result once.
  pm.enableVerifier(false);
  std::string parseError;
  llvm::raw_string_ostream parseErrorStream(parseError);
  if (failed(parsePassPipeline(pipeline, pm, parseErrorStream))) {
    return pipelineFailure(RotationPipelineResult::Status::InvalidInput,
                           "invalid pass pipeline '" + pipeline.str() +
                               "': " + parseError);
  }

  // The handler prints each diagnostic with the rotation of its location.
  std::string sourceText;
  for (const std::string& rotation : rotations) {
    sourceText += rotation;
    sourceText += '\n';
  }
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(sourceText, ROTATIONS_BUFFER_NAME,
                                       /*RequiresNullTerminator=*/false),
      llvm::SMLoc());
  std::string diagnostics;
  llvm::raw_string_ostream diagnosticStream(diagnostics);
  const SourceMgrDiagnosticHandler handler(sourceMgr, &context,
                                           diagnosticStream);

  auto moduleOp = buildProgram(&context, *parsed);

  const auto start = std::chrono::steady_clock::now();
  const LogicalResult ran = pm.run(*moduleOp);
  const auto stop = std::chrono::steady_clock::now();
  if (failed(ran)) {
    return pipelineFailure(
        ("cannot run the pass pipeline '" + pipeline + "'").str(), diagnostics);
  }

  // verifyNormalForm runs qco::verifyLinearity first.
  if (failed(verify(*moduleOp)) || failed(verifyNormalForm(*moduleOp)) ||
      failed(verifyLayers(*moduleOp))) {
    return pipelineFailure(("the result of the pass pipeline '" + pipeline +
                            "' is not a valid PBC program in normal form")
                               .str(),
                           diagnostics);
  }

  RotationPipelineResult result;
  llvm::raw_string_ostream circuitStream(result.circuitJSON);
  if (failed(
          exportCircuitJSON(*moduleOp, "rotation-pipeline", circuitStream))) {
    return pipelineFailure("cannot export the result as circuit JSON",
                           diagnostics);
  }
  // The export succeeded, so the entry function exists.
  auto summary = summarizeLayers(mlir::mqt::getEntryPoint(*moduleOp));
  if (failed(summary)) {
    return pipelineFailure("cannot count the rotations and layers of the "
                           "result",
                           diagnostics);
  }
  result.rotationsPerExponent = std::move(summary->rotationsPerExponent);
  result.numLayers = summary->numLayers;
  result.numLayerOps = summary->numLayerOps;
  result.seconds = std::chrono::duration<double>(stop - start).count();
  for (Pass& pass : pm.getPasses()) {
    // A nested pipeline such as `func.func(...)` has no argument.
    const StringRef argument =
        pass.getArgument().empty() ? pass.getName() : pass.getArgument();
    for (const Pass::Statistic* statistic : pass.getStatistics()) {
      result.statistics.push_back({
          .pass = argument.str(),
          .name = statistic->getName(),
          .value = statistic->getValue(),
      });
    }
  }
  if (emitIR) {
    llvm::raw_string_ostream irStream(result.ir);
    moduleOp->print(irStream);
  }
  return result;
}

} // namespace mlir::pbc::harness
