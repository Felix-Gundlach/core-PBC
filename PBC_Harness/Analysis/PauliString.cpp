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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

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
