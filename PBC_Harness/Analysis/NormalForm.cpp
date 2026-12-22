/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Analysis/NormalForm.h"

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "Analysis/Layering.h"
#include "Analysis/Wires.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstddef>
#include <optional>

using namespace mlir;
using namespace mlir::pbc;

namespace {

/// The letter X, Y, or Z that a measurement applies to one wire.
struct MeasuredLetter {
  size_t measurement;
  Pauli pauli;
};

/// Wire tracking and measurement history for one function body.
class FunctionChecker {
public:
  LogicalResult check(func::FuncOp func) {
    if (func.isDeclaration()) {
      return success();
    }
    if (!func.getBody().hasOneBlock()) {
      return func.emitOpError("must have one block in PBC normal form");
    }
    for (auto& op : func.getBody().front()) {
      if (failed(checkOp(&op))) {
        return failure();
      }
    }
    return success();
  }

private:
  LogicalResult checkOp(Operation* op) {
    return TypeSwitch<Operation*, LogicalResult>(op)
        .Case([&](PPROp rotation) { return checkRotation(rotation); })
        .Case([&](LayerOp layer) { return checkLayer(layer); })
        .Case([&](PPMOp measurement) { return checkMeasurement(measurement); })
        .Case<qtensor::ExtractOp, qtensor::InsertOp, qtensor::FromElementsOp,
              qco::AllocOp, qco::StaticOp, qco::SinkOp, qco::GPhaseOp,
              qtensor::AllocOp, qtensor::DeallocOp, func::ReturnOp>(
            [&](Operation* other) { return wires_.visit(other); })
        .Default([](Operation* other) -> LogicalResult {
          if (isClassical(other)) {
            return success();
          }
          return other->emitOpError(
              "is not allowed in PBC normal form, which permits only "
              "pbc.ppr, pbc.layer, pbc.ppm, qco.gphase, qubit and register "
              "management, and classical operations without regions or calls");
        });
  }

  /// Returns true for an operation without quantum values, regions, or calls.
  static bool isClassical(Operation* op) {
    return op->getNumRegions() == 0 && !isa<CallOpInterface>(op) &&
           llvm::none_of(op->getOperandTypes(), qco::isLinearQubitType) &&
           llvm::none_of(op->getResultTypes(), qco::isLinearQubitType);
  }

  static LogicalResult checkNonClifford(PPROp rotation) {
    if (rotation.isClifford()) {
      return rotation.emitOpError("requires an angle exponent of at least 3 "
                                  "in PBC normal form, but found ")
             << rotation.getAngleExponent()
             << "; Pauli and Clifford rotations must be absorbed into the "
                "measurements";
    }
    return success();
  }

  LogicalResult checkRotation(PPROp rotation) {
    if (seenMeasurement_) {
      return rotation.emitOpError(
          "must precede every Pauli product measurement in PBC normal form");
    }
    if (failed(checkNonClifford(rotation))) {
      return failure();
    }
    return wires_.visit(rotation);
  }

  /// A layer with only non-Clifford members is checked like one rotation on
  /// its qubits. The layer verifier allows Clifford members, so they are
  /// checked here.
  LogicalResult checkLayer(LayerOp layer) {
    if (seenMeasurement_) {
      return layer.emitOpError(
          "must precede every Pauli product measurement in PBC normal form");
    }
    for (PPROp member : layer.getMembers()) {
      if (failed(checkNonClifford(member))) {
        return failure();
      }
    }
    return wires_.visit(layer);
  }

  LogicalResult checkMeasurement(PPMOp measurement) {
    seenMeasurement_ = true;
    const size_t id = measurements_.size();
    SmallVector<unsigned> wires = llvm::map_to_vector(
        measurement.getQubitsIn(), [&](Value q) { return wires_.getWire(q); });
    auto letters = measurement.getLetters();

    // For each earlier measurement, count the shared wires on which the
    // letters differ and neither letter is I. An odd count means that the
    // products anticommute. I commutes with every letter, so the history
    // does not record it.
    DenseMap<size_t, size_t> differingWires;
    for (auto [wire, pauli] : llvm::zip_equal(wires, letters)) {
      if (pauli == Pauli::I) {
        continue;
      }
      for (const auto& earlier : history_[wire]) {
        if (earlier.pauli != pauli) {
          ++differingWires[earlier.measurement];
        }
      }
    }
    // Report the earliest anticommuting measurement, independently of the
    // iteration order of the map.
    std::optional<size_t> conflict;
    for (auto [earlier, count] : differingWires) {
      if (count % 2 == 1 && (!conflict || earlier < *conflict)) {
        conflict = earlier;
      }
    }
    if (conflict) {
      auto diagnostic = measurement.emitOpError(
          "does not commute with an earlier Pauli product measurement; "
          "measured products must commute in pairs in PBC normal form");
      diagnostic.attachNote(measurements_[*conflict].getLoc())
          << "earlier measurement here";
      return diagnostic;
    }

    for (auto [wire, pauli] : llvm::zip_equal(wires, letters)) {
      if (pauli != Pauli::I) {
        history_[wire].push_back({.measurement = id, .pauli = pauli});
      }
    }
    measurements_.push_back(measurement);
    return wires_.visit(measurement);
  }

  WireNumbering wires_;
  DenseMap<unsigned, SmallVector<MeasuredLetter>> history_;
  SmallVector<PPMOp> measurements_;
  bool seenMeasurement_ = false;
};

} // namespace

LogicalResult mlir::pbc::verifyNormalForm(Operation* root) {
  if (failed(qco::verifyLinearity(root))) {
    return failure();
  }
  const auto result = root->walk([](func::FuncOp func) {
    FunctionChecker checker;
    return failed(checker.check(func)) ? WalkResult::interrupt()
                                       : WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

BodyLayers mlir::pbc::scanBodyLayers(func::FuncOp func) {
  BodyLayers result;
  if (func.isDeclaration()) {
    return result;
  }
  for (Operation& op : func.getBody().front()) {
    if (isa<PPROp>(op)) {
      result.violation = &op;
      return result;
    }
    auto layer = dyn_cast<LayerOp>(op);
    if (!layer) {
      continue;
    }
    if (!result.layers.empty() &&
        result.layers.back()->getNextNode() != layer.getOperation()) {
      result.violation = result.layers.back()->getNextNode();
      result.nextLayer = layer;
      return result;
    }
    result.layers.push_back(layer);
  }
  return result;
}

/// Checks rules 2 and 3 of layered normal form for @p func, which is in
/// normal form.
static LogicalResult verifyConsecutiveLayers(func::FuncOp func) {
  BodyLayers body = scanBodyLayers(func);
  if (body.violation == nullptr) {
    return success();
  }
  if (!body.nextLayer) {
    return body.violation->emitOpError(
        "must be a member of a pbc.layer in layered normal form");
  }
  auto diagnostic = body.violation->emitOpError(
      "lies between two pbc.layer operations; in layered normal form, the "
      "layers are consecutive");
  diagnostic.attachNote(body.nextLayer.getLoc()) << "next layer here";
  return diagnostic;
}

LogicalResult mlir::pbc::verifyLayeredNormalForm(Operation* root) {
  if (failed(verifyNormalForm(root))) {
    return failure();
  }
  const auto result = root->walk([](func::FuncOp func) {
    return failed(verifyConsecutiveLayers(func)) ? WalkResult::interrupt()
                                                 : WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  return verifyLayers(root);
}
