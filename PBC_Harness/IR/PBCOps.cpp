/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "IR/PBCOps.h"

#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "IR/PBCDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Custom assembly directives
//===----------------------------------------------------------------------===//

// An optional `-` selects `minus`.
static ParseResult parseSign(OpAsmParser& parser, SignAttr& sign) {
  const bool minus = succeeded(parser.parseOptionalMinus());
  sign = SignAttr::get(parser.getContext(), minus ? Sign::Minus : Sign::Plus);
  return success();
}

static void printSign(OpAsmPrinter& printer, Operation* /*op*/, SignAttr sign) {
  if (sign.getValue() == Sign::Minus) {
    printer << '-';
  }
}

// A bare identifier such as `XIZ`. Letter `i` acts on operand `i`.
static ParseResult parsePauliProduct(OpAsmParser& parser, ArrayAttr& paulis) {
  const auto loc = parser.getCurrentLocation();
  StringRef letters;
  if (parser.parseKeyword(&letters)) {
    return failure();
  }
  auto* context = parser.getContext();
  SmallVector<Attribute> attrs;
  attrs.reserve(letters.size());
  for (size_t i = 0; i < letters.size(); ++i) {
    const auto pauli = symbolizePauli(letters.substr(i, 1));
    if (!pauli) {
      return parser.emitError(loc)
             << "expected a Pauli product of the letters I, X, Y, and Z, but "
                "found '"
             << letters << "'";
    }
    attrs.push_back(PauliAttr::get(context, *pauli));
  }
  paulis = ArrayAttr::get(context, attrs);
  return success();
}

static void printPauliProduct(OpAsmPrinter& printer, Operation* /*op*/,
                              ArrayAttr paulis) {
  for (auto pauli : paulis.getAsValueRange<PauliAttr, Pauli>()) {
    printer << stringifyPauli(pauli);
  }
}

// A bare identifier `pi_N`, where N = 2^k for 1 ≤ k ≤ 63. Stores k.
static ParseResult parseAngleExponent(OpAsmParser& parser,
                                      IntegerAttr& exponent) {
  const auto loc = parser.getCurrentLocation();
  StringRef keyword;
  if (parser.parseKeyword(&keyword)) {
    return failure();
  }
  StringRef digits = keyword;
  uint64_t denominator = 0;
  if (!digits.consume_front("pi_") || digits.getAsInteger(10, denominator) ||
      denominator < 2 || !llvm::isPowerOf2_64(denominator)) {
    return parser.emitError(loc)
           << "expected an angle 'pi_N', where N is a power of two from 2 "
              "to 2^63, but found '"
           << keyword << "'";
  }
  exponent = parser.getBuilder().getI64IntegerAttr(llvm::Log2_64(denominator));
  return success();
}

static void printAngleExponent(OpAsmPrinter& printer, Operation* /*op*/,
                               IntegerAttr exponent) {
  printer << "pi_" << (uint64_t{1} << exponent.getValue().getZExtValue());
}

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

static LogicalResult verifyProductArity(Operation* op, ArrayAttr paulis,
                                        size_t numQubits) {
  if (paulis.size() != numQubits) {
    return op->emitOpError("requires one Pauli letter for each qubit, but "
                           "found ")
           << paulis.size() << " letters and " << numQubits << " qubits";
  }
  return success();
}

#define GET_OP_CLASSES
#include "IR/PBCOps.cpp.inc"

// Adds the qubits, their result types, and the product and sign attributes.
// Operation creation moves the attributes into the operation's properties.
template <typename OpTy>
static void buildProduct(OpBuilder& builder, OperationState& state,
                         ValueRange qubits, ArrayRef<Pauli> paulis, Sign sign) {
  auto* context = builder.getContext();
  state.addOperands(qubits);
  state.addTypes(qubits.getTypes());
  state.addAttribute(
      OpTy::getPaulisAttrName(state.name),
      ArrayAttr::get(context, llvm::map_to_vector(paulis, [&](Pauli p) {
                       return Attribute(PauliAttr::get(context, p));
                     })));
  state.addAttribute(OpTy::getSignAttrName(state.name),
                     SignAttr::get(context, sign));
}

//===----------------------------------------------------------------------===//
// PPROp
//===----------------------------------------------------------------------===//

void PPROp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits, ArrayRef<Pauli> paulis, Sign sign,
                  uint64_t angleExponent) {
  buildProduct<PPROp>(odsBuilder, odsState, qubits, paulis, sign);
  odsState.addAttribute(
      getAngleExponentAttrName(odsState.name),
      odsBuilder.getI64IntegerAttr(static_cast<int64_t>(angleExponent)));
}

LogicalResult PPROp::verify() {
  return verifyProductArity(*this, getPaulis(), getQubitsIn().size());
}

double PPROp::getAngle() {
  const double magnitude =
      std::ldexp(std::numbers::pi, -static_cast<int>(getAngleExponent()));
  return getSign() == Sign::Minus ? -magnitude : magnitude;
}

qco::DynamicMatrix PPROp::getUnitaryMatrix() {
  // P|x⟩ = phase(x)·|x ⊕ flipMask⟩: X and Y flip their bit, Y and Z multiply
  // by −1 when their bit is set, and each Y contributes a factor i. I does
  // not change its bit.
  const size_t numQubits = getQubitsIn().size();
  uint64_t flipMask = 0;
  uint64_t signMask = 0;
  size_t numY = 0;
  for (auto [i, pauli] :
       llvm::enumerate(getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
    // Operand 0 is the most significant basis bit.
    const uint64_t bit = uint64_t{1} << (numQubits - 1 - i);
    switch (pauli) {
    case Pauli::I:
      break;
    case Pauli::X:
      flipMask |= bit;
      break;
    case Pauli::Y:
      flipMask |= bit;
      signMask |= bit;
      ++numY;
      break;
    case Pauli::Z:
      signMask |= bit;
      break;
    }
  }

  static constexpr std::array<qco::Complex, 4> POWERS_OF_I = {
      qco::Complex{1.0, 0.0},
      qco::Complex{0.0, 1.0},
      qco::Complex{-1.0, 0.0},
      qco::Complex{0.0, -1.0},
  };
  const double angle = getAngle();
  const double diagonal = std::cos(angle);
  // −i·sin φ·i^numY
  const auto offDiagonal =
      qco::Complex{0.0, -std::sin(angle)} * POWERS_OF_I.at(numY % 4);

  const auto dim = static_cast<int64_t>(uint64_t{1} << numQubits);
  qco::DynamicMatrix matrix(dim);
  for (int64_t column = 0; column < dim; ++column) {
    const auto basis = static_cast<uint64_t>(column);
    const double parity = std::popcount(basis & signMask) % 2 == 0 ? 1.0 : -1.0;
    matrix(column, column) += diagonal;
    matrix(static_cast<int64_t>(basis ^ flipMask), column) +=
        parity * offDiagonal;
  }
  return matrix;
}

//===----------------------------------------------------------------------===//
// PPMOp
//===----------------------------------------------------------------------===//

void PPMOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits, ArrayRef<Pauli> paulis, Sign sign) {
  buildProduct<PPMOp>(odsBuilder, odsState, qubits, paulis, sign);
  odsState.addTypes(odsBuilder.getI1Type());
}

LogicalResult PPMOp::verify() {
  return verifyProductArity(*this, getPaulis(), getQubitsIn().size());
}

void PPMOp::getAsmResultNames(function_ref<void(Value, StringRef)> setNameFn) {
  for (auto qubit : getQubitsOut()) {
    setNameFn(qubit, "q");
  }
  setNameFn(getResult(), "b");
}
