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
#include "IR/PBCOps.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>
#include <utility>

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

  /// Multiplies @p rhs into the product from the right and returns the phase.
  ///
  /// Let `P` be the product before the call and `Q` the product after it.
  /// The function returns the exponent `e` in {0, 1, 2, 3} with
  /// `P·rhs = i^e·Q`. Each wire on which the letters anticommute adds `i` for
  /// the letter pairs XY, YZ, and ZX and `−i` for YX, ZY, and XZ, because
  /// `XY = iZ`. The product grows if @p rhs has more wires. The cost is
  /// linear in the number of 64-bit words of @p rhs.
  unsigned multiplyWithPhase(const PauliString& rhs);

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

/// Returns the Pauli product of @p rotation over wire numbers.
///
/// The product has @p numWires wires, or more if a wire number requires it.
/// Letter `i` of @p rotation goes to the wire `wireOf(operand i)`. The
/// function calls @p wireOf once for each operand, in operand order, also for
/// the operands with the letter I. Two operands must not have the same wire.
[[nodiscard]] PauliString getPauliProduct(PPROp rotation,
                                          function_ref<unsigned(Value)> wireOf,
                                          unsigned numWires = 0);

/// A Pauli product with a sign.
struct SignedPauliString {
  PauliString product;
  Sign sign = Sign::Plus;
};

/// Returns the product `abc` of three Pauli products for which the
/// multi-product commutation relation (MCR) can hold.
///
/// Theorem 2 of Mori, Hakoshima, and Fujii (arXiv:2509.20052) constructs the
/// fourth rotation of the relation. Let `A` and `B` commute and have different
/// axes, and let `C` anticommute with both. Then `A, B` and `C, D` satisfy the
/// relation exactly when `D = −ABC` for the signed axes. With
/// `abc = sign·product` for the returned values, the signed axis of `D` is
/// therefore `−s_A·s_B·s_C·sign·product` for rotations with the signs `s_A`,
/// `s_B`, and `s_C`. A rotation with the opposite sign also satisfies the
/// relation, but StandardMCR then splits a rotation
/// (`MultiProductCommutation.h`). The products may have different sizes. The
/// cost is linear in the number of 64-bit words of the products.
///
/// \returns The unsigned product of @p a, @p b, and @p c and its sign, or
///          `std::nullopt` if @p c does not anticommute with @p a and @p b,
///          if @p a and @p b have the same axis, or if @p a and @p b
///          anticommute. In the last case, `abc` is not Hermitian.
[[nodiscard]] std::optional<SignedPauliString>
getMultiProductAxis(const PauliString& a, const PauliString& b,
                    const PauliString& c);

/// Tests the multi-product commutation relation (MCR) for four Pauli
/// products and returns its sign.
///
/// Mori, Hakoshima, and Fujii (arXiv:2509.20052, Definition 2 and
/// Theorem 2) show that two pairs of π/8 rotations, `A`, `B` and `C`, `D`,
/// can exchange places as blocks if `A` and `B` commute, `C` anticommutes
/// with `A` and `B`, and `D = −ABC` for the signed axes. This function tests
/// the unsigned products: @p c must anticommute with @p a and @p b, @p a and
/// @p b must have different axes, and `abc` must be `±d`. If `abc` is not
/// Hermitian, which is the case exactly when @p a and @p b anticommute, the
/// relation does not hold.
///
/// For rotations with the signs `s_A`, `s_B`, `s_C`, and `s_D` and the
/// returned sign `s`, the signed axes satisfy `D = σ·ABC` with
/// `σ = s_D·s·s_A·s_B·s_C`. The relation does not depend on the order of
/// @p c and @p d. The products may have different sizes.
///
/// \returns The sign `s` with `d = s·abc`, or `std::nullopt` if the relation
///          does not hold up to this sign.
[[nodiscard]] std::optional<Sign> getMultiProductSign(const PauliString& a,
                                                      const PauliString& b,
                                                      const PauliString& c,
                                                      const PauliString& d);

} // namespace mlir::pbc

/// Keys a `DenseMap` by the axis of a Pauli product. Products of different
/// sizes are different keys.
template <> struct llvm::DenseMapInfo<mlir::pbc::PauliString> {
  static unsigned getHashValue(const mlir::pbc::PauliString& product) {
    return DenseMapInfo<std::pair<BitVector, BitVector>>::getHashValuePiecewise(
        product.getX(), product.getZ());
  }
  static bool isEqual(const mlir::pbc::PauliString& lhs,
                      const mlir::pbc::PauliString& rhs) {
    return lhs == rhs;
  }
};
