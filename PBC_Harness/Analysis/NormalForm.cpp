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

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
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
#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

namespace {

/// A scalar qubit root with index -1, or a register root with a slot index.
using Wire = std::pair<Value, int64_t>;

constexpr int64_t SCALAR_WIRE = -1;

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
        .Case([&](PPMOp measurement) { return checkMeasurement(measurement); })
        .Case([&](qtensor::ExtractOp extract) { return trackExtract(extract); })
        .Case([&](qtensor::InsertOp insert) {
          registers_[insert.getResult()] = registerOf(insert.getDest());
          return success();
        })
        .Case([&](qtensor::FromElementsOp fromElements) {
          // Extracting slot i later continues the wire of element i.
          elementWires_[fromElements.getResult()] = llvm::map_to_vector(
              fromElements.getElements(), [&](Value q) { return wireOf(q); });
          return success();
        })
        .Case<qco::AllocOp, qco::StaticOp, qco::SinkOp, qco::GPhaseOp,
              qtensor::AllocOp, qtensor::DeallocOp, func::ReturnOp>(
            [](Operation*) { return success(); })
        .Default([](Operation* other) -> LogicalResult {
          if (isClassical(other)) {
            return success();
          }
          return other->emitOpError(
              "is not allowed in PBC normal form, which permits only "
              "pbc.ppr, pbc.ppm, qco.gphase, qubit and register management, "
              "and classical operations without regions or calls");
        });
  }

  /// Returns true for an operation without quantum values, regions, or calls.
  static bool isClassical(Operation* op) {
    return op->getNumRegions() == 0 && !isa<CallOpInterface>(op) &&
           llvm::none_of(op->getOperandTypes(), qco::isLinearQubitType) &&
           llvm::none_of(op->getResultTypes(), qco::isLinearQubitType);
  }

  LogicalResult checkRotation(PPROp rotation) {
    if (seenMeasurement_) {
      return rotation.emitOpError(
          "must precede every Pauli product measurement in PBC normal form");
    }
    if (rotation.isClifford()) {
      return rotation.emitOpError("requires an angle exponent of at least 3 "
                                  "in PBC normal form, but found ")
             << rotation.getAngleExponent()
             << "; Pauli and Clifford rotations must be absorbed into the "
                "measurements";
    }
    tieWires(rotation);
    return success();
  }

  LogicalResult checkMeasurement(PPMOp measurement) {
    seenMeasurement_ = true;
    const size_t id = measurements_.size();
    SmallVector<Wire> wires = llvm::map_to_vector(
        measurement.getQubitsIn(), [&](Value q) { return wireOf(q); });
    auto letters = measurement.getPaulis().getAsValueRange<PauliAttr, Pauli>();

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
    tieWires(measurement);
    return success();
  }

  LogicalResult trackExtract(qtensor::ExtractOp extract) {
    const auto index = getConstantIntValue(extract.getIndex());
    if (!index) {
      return extract.emitOpError(
          "requires a constant index in PBC normal form, because the check "
          "cannot prove that dynamic slots are distinct");
    }
    Value reg = registerOf(extract.getTensor());
    registers_[extract.getOutTensor()] = reg;
    // The extract verifier keeps constant indices in bounds of static shapes.
    const auto elements = elementWires_.find(reg);
    wires_[extract.getResult()] = elements != elementWires_.end()
                                      ? elements->second[*index]
                                      : Wire{reg, *index};
    return success();
  }

  void tieWires(qco::WireOpInterface op) {
    for (auto [in, out] :
         llvm::zip_equal(op.getInputQubits(), op.getOutputQubits())) {
      wires_[out] = wireOf(in);
    }
  }

  /// Returns the wire of a qubit value. Untracked values are scalar roots.
  [[nodiscard]] Wire wireOf(Value qubit) const {
    const auto it = wires_.find(qubit);
    return it != wires_.end() ? it->second : Wire{qubit, SCALAR_WIRE};
  }

  /// Returns the register root of a tensor value. Untracked values are roots.
  [[nodiscard]] Value registerOf(Value tensor) const {
    Value root = registers_.lookup(tensor);
    return root ? root : tensor;
  }

  DenseMap<Value, Wire> wires_;
  DenseMap<Value, Value> registers_;
  DenseMap<Value, SmallVector<Wire>> elementWires_;
  DenseMap<Wire, SmallVector<MeasuredLetter>> history_;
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
