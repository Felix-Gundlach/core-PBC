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
class WireNumbering {
public:
  /// Reserves space for @p numValues qubit values.
  ///
  /// The numbering stores every qubit value that it visits. A caller that
  /// knows roughly how many values follow avoids most of the rehashing. The
  /// numbering does not depend on this call.
  void reserve(size_t numValues) {
    wires_.reserve(static_cast<unsigned>(numValues));
  }

  /// Records the wires of the values that @p op defines.
  ///
  /// \returns Failure, with a diagnostic, for a `qtensor.extract` at an index
  ///          that is not a constant. Two dynamic indices can name the same
  ///          slot, so their wires cannot be told apart.
  [[nodiscard]] LogicalResult visit(Operation* op);

  /// Returns the wire of @p qubit. An unknown value becomes a new scalar root.
  [[nodiscard]] unsigned getWire(Value qubit);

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

  void tie(Value input, Value output);

  DenseMap<Value, unsigned> wires_;
  DenseMap<Value, Value> registers_;
  /// The wire that each slot of a register root holds now.
  DenseMap<std::pair<Value, int64_t>, unsigned> slots_;
  /// The origin of each wire, indexed by wire number.
  SmallVector<WireOrigin> origins_;
};

} // namespace mlir::pbc
