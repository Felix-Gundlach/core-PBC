/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::pbc {

/// The value at which a wire starts.
struct WireOrigin {
  /// A register root, which is a tensor value, or a scalar root, which is a
  /// qubit value.
  Value root;
  /// The slot index in a register root. Empty for a scalar root.
  std::optional<int64_t> slot;
};

/// Numbers the qubit wires of one function body.
///
/// A wire is one qubit of the program over time. Its root is a scalar qubit
/// value that no tracked operation continues (an allocation, a static qubit,
/// or a block argument), or a register root together with a constant slot
/// index. The numbering follows these rules:
///
/// - The results of an operation that implements `qco::WireOpInterface`
///   continue its operands positionally, for example `pbc.ppr`, `pbc.ppm`, and
///   QCO gates. Block argument `i` and result `i` of a `pbc.layer` continue
///   operand `i`.
/// - A `qtensor.extract` at a constant index returns the wire of that slot. A
///   slot holds the wire of the qubit that the program last inserted there,
///   or of the element of `qtensor.from_elements`, or else its own wire.
/// - Every other qubit value is a new scalar root.
///
/// Wire numbers are dense and follow the order of first appearance. Visit
/// the operations in block order, and the members of a `pbc.layer` after the
/// layer. Register values are linear, so each register root has one current
/// slot assignment at each point of the traversal.
///
/// The numbering refers to operations and values of the IR, so the IR must not
/// change while it is in use.
class WireNumbering {
public:
  /// Records the wires of the values that @p op defines.
  ///
  /// \returns Failure, with a diagnostic, for a `qtensor.extract` at an index
  ///          that is not a constant. Two dynamic indices can name the same
  ///          slot, so their wires cannot be told apart.
  [[nodiscard]] LogicalResult visit(Operation* op);

  /// Returns the wire of @p qubit. An unknown value becomes a new scalar root.
  [[nodiscard]] unsigned getWire(Value qubit);

  /// Returns the wires of the operands of @p op, in operand order.
  ///
  /// Requires that @p op is a visited `pbc.ppr` or `pbc.layer`. The next call
  /// of `visit` invalidates the result.
  [[nodiscard]] ArrayRef<unsigned> getOperandWires(Operation* op) const {
    return ArrayRef(operandWires_)
        .slice(firstOperandWire_.at(op), op->getNumOperands());
  }

  /// Returns the number of wires numbered so far.
  [[nodiscard]] unsigned getNumWires() const {
    return static_cast<unsigned>(origins_.size());
  }

  /// Returns the root at which wire @p wire starts.
  ///
  /// A qubit that the program inserts into a slot and extracts again keeps its
  /// wire, so the origin is the place where the qubit first appeared, not the
  /// slot that holds it now. Requires `wire < getNumWires()`.
  [[nodiscard]] const WireOrigin& getOrigin(unsigned wire) const {
    return origins_[wire];
  }

private:
  /// Returns the register root of a tensor value. Unknown values are roots.
  [[nodiscard]] Value getRegister(Value tensor) const;

  /// Returns the wire of slot @p index of the register root @p reg.
  [[nodiscard]] unsigned getSlotWire(Value reg, int64_t index);

  /// Adds a wire that starts at @p origin and returns its number.
  unsigned addWire(WireOrigin origin);

  /// Records that @p output continues the wire of @p input.
  void tie(Value input, Value output);

  /// Records the wires of the operands of @p op, a `pbc.ppr` or `pbc.layer`.
  ///
  /// Result `i`, and block argument `i` of a layer, continue operand `i`, so
  /// `getWire` finds their wires without an entry for each value.
  void recordOperandWires(Operation* op);

  /// The wire of each value that `operandWires_` does not cover.
  DenseMap<Value, unsigned> wires_;
  /// The operand wires of all visited rotations and layers. The wires of one
  /// operation are consecutive.
  SmallVector<unsigned> operandWires_;
  /// For each visited rotation and layer, the index of its first operand wire
  /// in `operandWires_`.
  DenseMap<Operation*, size_t> firstOperandWire_;
  /// The entry of `firstOperandWire_` that was recorded or found last.
  /// Consecutive operands often come from one operation, so most calls of
  /// `getWire` need no lookup.
  std::pair<Operation*, size_t> lastEntry_{nullptr, 0};
  DenseMap<Value, Value> registers_;
  /// The wire that each slot of a register root holds now.
  DenseMap<std::pair<Value, int64_t>, unsigned> slots_;
  /// The origin of each wire, indexed by wire number.
  SmallVector<WireOrigin> origins_;
};

} // namespace mlir::pbc
