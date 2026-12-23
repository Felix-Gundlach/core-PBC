/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Analysis/Wires.h"

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "IR/PBCOps.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::pbc;

LogicalResult WireNumbering::visit(Operation* op) {
  return TypeSwitch<Operation*, LogicalResult>(op)
      .Case([&](qtensor::ExtractOp extract) -> LogicalResult {
        const auto index = getConstantIntValue(extract.getIndex());
        if (!index) {
          return extract.emitOpError(
              "requires a constant index, because the wire analysis cannot "
              "prove that dynamic slots are distinct");
        }
        Value reg = getRegister(extract.getTensor());
        registers_[extract.getOutTensor()] = reg;
        wires_[extract.getResult()] = getSlotWire(reg, *index);
        return success();
      })
      .Case([&](qtensor::InsertOp insert) {
        Value reg = getRegister(insert.getDest());
        registers_[insert.getResult()] = reg;
        // An insert at a dynamic index keeps the slot assignment.
        // `qco::verifyLinearity` assumes that such an insert returns the qubit
        // to the slot that it came from.
        if (const auto index = getConstantIntValue(insert.getIndex())) {
          slots_[{reg, *index}] = getWire(insert.getScalar());
        }
        return success();
      })
      .Case([&](qtensor::FromElementsOp fromElements) {
        Value reg = fromElements.getResult();
        for (auto [index, element] :
             llvm::enumerate(fromElements.getElements())) {
          slots_[{reg, static_cast<int64_t>(index)}] = getWire(element);
        }
        return success();
      })
      .Case<PPROp, LayerOp>([&](Operation* rotationOrLayer) {
        recordOperandWires(rotationOrLayer);
        return success();
      })
      .Case([&](qco::WireOpInterface wireOp) {
        for (auto [in, out] : llvm::zip_equal(wireOp.getInputQubits(),
                                              wireOp.getOutputQubits())) {
          tie(in, out);
        }
        return success();
      })
      .Default([](Operation*) { return success(); });
}

unsigned WireNumbering::getWire(Value qubit) {
  // The operation that defines the qubit or owns the block argument.
  Operation* op = nullptr;
  unsigned position = 0;
  if (auto result = dyn_cast<OpResult>(qubit)) {
    op = result.getOwner();
    position = result.getResultNumber();
  } else {
    auto argument = cast<BlockArgument>(qubit);
    op = argument.getOwner()->getParentOp();
    position = argument.getArgNumber();
  }
  if (isa_and_present<PPROp, LayerOp>(op)) {
    if (op != lastEntry_.first) {
      if (auto it = firstOperandWire_.find(op); it != firstOperandWire_.end()) {
        lastEntry_ = *it;
      }
    }
    if (op == lastEntry_.first) {
      return operandWires_[lastEntry_.second + position];
    }
  }
  if (auto it = wires_.find(qubit); it != wires_.end()) {
    return it->second;
  }
  const unsigned wire = addWire({.root = qubit, .slot = std::nullopt});
  wires_[qubit] = wire;
  return wire;
}

Value WireNumbering::getRegister(Value tensor) const {
  Value root = registers_.lookup(tensor);
  return root ? root : tensor;
}

unsigned WireNumbering::getSlotWire(Value reg, int64_t index) {
  if (auto it = slots_.find({reg, index}); it != slots_.end()) {
    return it->second;
  }
  const unsigned wire = addWire({.root = reg, .slot = index});
  slots_[{reg, index}] = wire;
  return wire;
}

unsigned WireNumbering::addWire(WireOrigin origin) {
  origins_.push_back(origin);
  return static_cast<unsigned>(origins_.size() - 1);
}

void WireNumbering::tie(Value input, Value output) {
  // getWire can insert into the map, so it must run before the lookup below.
  const unsigned wire = getWire(input);
  wires_[output] = wire;
}

void WireNumbering::recordOperandWires(Operation* op) {
  assert(op->getNumResults() == op->getNumOperands() &&
         "each result must continue one operand");
  const size_t first = operandWires_.size();
  for (Value operand : op->getOperands()) {
    operandWires_.push_back(getWire(operand));
  }
  firstOperandWire_[op] = first;
  lastEntry_ = {op, first};
}
