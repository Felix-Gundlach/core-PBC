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

#include "IR/PBCDialect.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>

namespace mlir::pbc {

/// A Pauli product over wire numbers, without sign or phase.
///
/// The product is stored in the symplectic form: bit `w` of `x` is set for
/// the letters X and Y on wire `w`, and bit `w` of `z` for the letters Y and
/// Z. Wires without a set bit have the letter I. Two products with equal bit
/// vectors and equal sizes have the same axis.
class PauliString {
public:
  PauliString() = default;

  /// Creates the identity product on @p numWires wires.
  explicit PauliString(unsigned numWires) : x_(numWires), z_(numWires) {}

  /// Multiplies @p letter on @p wire into the product, ignoring the phase.
  ///
  /// The product grows if @p wire is not below its size.
  void multiply(unsigned wire, Pauli letter);

  /// Returns the letter on @p wire. Wires beyond the size have the letter I.
  [[nodiscard]] Pauli getLetter(unsigned wire) const;

  /// Returns true if the products anticommute.
  ///
  /// This is the case when the number of wires on which both letters are not
  /// I and differ is odd. The products may have different sizes.
  [[nodiscard]] bool anticommutes(const PauliString& other) const;

  /// Returns the wires with a letter other than I, in ascending order.
  [[nodiscard]] SmallVector<unsigned> getSupport() const;

  /// Returns the number of wires with a letter other than I.
  [[nodiscard]] size_t getWeight() const;

  /// Changes the size to @p numWires. Removed wires must have the letter I.
  void resize(unsigned numWires);

  [[nodiscard]] unsigned size() const { return x_.size(); }
  [[nodiscard]] const llvm::BitVector& getX() const { return x_; }
  [[nodiscard]] const llvm::BitVector& getZ() const { return z_; }

  bool operator==(const PauliString& other) const = default;

private:
  llvm::BitVector x_;
  llvm::BitVector z_;
};

} // namespace mlir::pbc
