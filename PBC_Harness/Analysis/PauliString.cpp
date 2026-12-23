/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Analysis/PauliString.h"

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::pbc;

void PauliString::multiply(unsigned wire, Pauli letter) {
  if (wire >= size()) {
    resize(wire + 1);
  }
  switch (letter) {
  case Pauli::I:
    break;
  case Pauli::X:
    x_.flip(wire);
    break;
  case Pauli::Y:
    x_.flip(wire);
    z_.flip(wire);
    break;
  case Pauli::Z:
    z_.flip(wire);
    break;
  }
}

unsigned PauliString::multiplyWithPhase(const PauliString& rhs) {
  if (rhs.size() > size()) {
    resize(rhs.size());
  }
  // Each anticommuting wire adds i or −i = i³, so the exponent is the number
  // of anticommuting wires plus twice the number of wires with −i. On an
  // anticommuting wire, the pairs YX, ZY, and XZ are exactly those for which
  // x₁ ⊕ z₁ ⊕ x₂ ⊕ z₂ ⊕ x₁·z₂ is 1. The words of this product beyond those of
  // rhs meet the letter I and add nothing.
  ArrayRef<uintptr_t> x1 = x_.getData();
  ArrayRef<uintptr_t> z1 = z_.getData();
  ArrayRef<uintptr_t> x2 = rhs.x_.getData();
  ArrayRef<uintptr_t> z2 = rhs.z_.getData();
  unsigned exponent = 0;
  for (size_t i = 0; i < x2.size(); ++i) {
    const uintptr_t x1z2 = x1[i] & z2[i];
    const uintptr_t anticommuting = x1z2 ^ (z1[i] & x2[i]);
    const uintptr_t minusI =
        anticommuting & (x1[i] ^ z1[i] ^ x2[i] ^ z2[i] ^ x1z2);
    exponent += static_cast<unsigned>(std::popcount(anticommuting)) +
                (2 * static_cast<unsigned>(std::popcount(minusI)));
  }
  x_ ^= rhs.x_;
  z_ ^= rhs.z_;
  return exponent & 3U;
}

Pauli PauliString::getLetter(unsigned wire) const {
  if (wire >= size()) {
    return Pauli::I;
  }
  const bool x = x_.test(wire);
  const bool z = z_.test(wire);
  if (x && z) {
    return Pauli::Y;
  }
  if (x) {
    return Pauli::X;
  }
  return z ? Pauli::Z : Pauli::I;
}

bool PauliString::anticommutes(const PauliString& other) const {
  // The letters on a wire anticommute when x₁·z₂ ⊕ z₁·x₂ is 1. The bit
  // vectors keep their unused high bits clear, so whole words can be used.
  // getData returns the words as uintptr_t, the private BitWord type.
  ArrayRef<uintptr_t> x1 = x_.getData();
  ArrayRef<uintptr_t> z1 = z_.getData();
  ArrayRef<uintptr_t> x2 = other.x_.getData();
  ArrayRef<uintptr_t> z2 = other.z_.getData();
  const size_t numWords = std::min(x1.size(), x2.size());
  unsigned parity = 0;
  for (size_t i = 0; i < numWords; ++i) {
    parity ^=
        static_cast<unsigned>(std::popcount((x1[i] & z2[i]) ^ (z1[i] & x2[i])));
  }
  return (parity & 1U) == 1U;
}

SmallVector<unsigned> PauliString::getSupport() const {
  SmallVector<unsigned> support;
  llvm::BitVector letters = x_;
  letters |= z_;
  for (const unsigned wire : letters.set_bits()) {
    support.push_back(wire);
  }
  return support;
}

size_t PauliString::getWeight() const {
  llvm::BitVector letters = x_;
  letters |= z_;
  return letters.count();
}

void PauliString::resize(unsigned numWires) {
  assert((numWires >= size() || (x_.find_first_in(numWires, size()) == -1 &&
                                 z_.find_first_in(numWires, size()) == -1)) &&
         "removed wires must have the letter I");
  x_.resize(numWires);
  z_.resize(numWires);
}

PauliString mlir::pbc::getPauliProduct(PPROp rotation,
                                       function_ref<unsigned(Value)> wireOf,
                                       unsigned numWires) {
  PauliString product(numWires);
  for (auto [qubit, letter] :
       llvm::zip_equal(rotation.getQubitsIn(), rotation.getLetters())) {
    product.multiply(wireOf(qubit), letter);
  }
  return product;
}

std::optional<SignedPauliString>
mlir::pbc::getMultiProductAxis(const PauliString& a, const PauliString& b,
                               const PauliString& c) {
  if (!c.anticommutes(a) || !c.anticommutes(b)) {
    return std::nullopt;
  }
  SignedPauliString result{.product = a};
  unsigned exponent = result.product.multiplyWithPhase(b);
  if (result.product.getWeight() == 0) {
    // a and b have the same axis, so abc = ±c.
    return std::nullopt;
  }
  exponent += result.product.multiplyWithPhase(c);
  // c commutes with ab, so the exponent is odd exactly when a and b
  // anticommute. Then abc is not Hermitian.
  if (exponent % 2 == 1) {
    return std::nullopt;
  }
  result.sign = exponent % 4 == 0 ? Sign::Plus : Sign::Minus;
  return result;
}

std::optional<Sign> mlir::pbc::getMultiProductSign(const PauliString& a,
                                                   const PauliString& b,
                                                   const PauliString& c,
                                                   const PauliString& d) {
  std::optional<SignedPauliString> abc = getMultiProductAxis(a, b, c);
  if (!abc) {
    return std::nullopt;
  }
  // Wires beyond the size of a product have the letter I.
  PauliString axis = d;
  const unsigned numWires = std::max(abc->product.size(), axis.size());
  abc->product.resize(numWires);
  axis.resize(numWires);
  if (abc->product != axis) {
    return std::nullopt;
  }
  // abc = ±d, so d = ±abc with the same sign.
  return abc->sign;
}
