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

#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "Conversion/QCOToPBC.h"
#include "IR/PBCDialect.h"
#include "Runtime/stages.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h" // IWYU pragma: keep
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>

namespace mlir::pbc::harness {

void registerHarnessDialects(DialectRegistry& registry) {
  registry.insert<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                  math::MathDialect, memref::MemRefDialect,
                  mlir::mqt::MQTDialect, pbc::PBCDialect, qc::QCDialect,
                  qco::QCODialect, qtensor::QTensorDialect, scf::SCFDialect>();
}

void addStagePasses(PassManager& pm, Stage stage, bool simplify) {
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
  case Stage::Layers:
    pm.addPass(pbc::createGroupLayers());
    break;
  case Stage::Reduced:
    pm.addPass(pbc::createReduceLayers());
    break;
  case Stage::MCRMerge:
    pm.addPass(pbc::createMergeWithMCR());
    break;
  }

  if (simplify) {
    // Canonicalizer moves constants to function start and merges equal
    // constants.
    pm.addPass(createCanonicalizerPass());
    // CSE merges equal operations without side effects.
    pm.addPass(createCSEPass());
  }
}

LogicalResult
runStages(ModuleOp moduleOp, Stage lastStage, const StageOptions& options,
          llvm::function_ref<LogicalResult(ModuleOp, Stage)> afterStage) {
  for (size_t i = 0; i <= static_cast<size_t>(lastStage); ++i) {
    const auto stage = static_cast<Stage>(i);
    PassManager pm(moduleOp.getContext());
    if (options.statistics) {
      // The pass manager prints the statistics to stderr after the run.
      pm.enableStatistics();
    }
    addStagePasses(pm, stage, options.simplify);
    if (failed(pm.run(moduleOp)) || failed(afterStage(moduleOp, stage))) {
      return failure();
    }
  }
  return success();
}

} // namespace mlir::pbc::harness
