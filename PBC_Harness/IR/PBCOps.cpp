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

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "IR/PBCDialect.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/ErrorHandling.h"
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

// The modifier syntax of `qco.inv`: `(%arg = %operand, ...) { body }`.
static ParseResult
parseTargetAliasing(OpAsmParser& parser, Region& region,
                    SmallVectorImpl<OpAsmParser::UnresolvedOperand>& operands) {
  return mqt::parseTargetAliasing<qco::QubitType>(parser, region, operands);
}

static void printTargetAliasing(OpAsmPrinter& printer, Operation* /*op*/,
                                Region& region, OperandRange qubitsIn) {
  mqt::printTargetAliasing(printer, region, qubitsIn);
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

namespace {

/// The action `P|x⟩ = i^{numY}·(−1)^{|x ∧ sign|}·|x ⊕ flip⟩` of a Pauli
/// product on a basis state. X and Y flip their bit, Y and Z multiply by −1
/// when their bit is set, and each Y contributes a factor i.
struct PauliMasks {
  uint64_t flip = 0;
  uint64_t sign = 0;
  size_t numY = 0;

  /// Adds @p pauli on qubit @p position of @p numQubits. Qubit 0 is the most
  /// significant basis bit, as in QCO.
  void add(Pauli pauli, size_t numQubits, size_t position) {
    const uint64_t bit = uint64_t{1} << (numQubits - 1 - position);
    switch (pauli) {
    case Pauli::I:
      break;
    case Pauli::X:
      flip |= bit;
      break;
    case Pauli::Y:
      flip |= bit;
      sign |= bit;
      ++numY;
      break;
    case Pauli::Z:
      sign |= bit;
      break;
    }
  }
};

} // namespace

static qco::DynamicMatrix identityOn(size_t numQubits) {
  return qco::DynamicMatrix::identity(
      static_cast<int64_t>(uint64_t{1} << numQubits));
}

/// Returns `P_φ·M = (cos φ·I − i·sin φ·P)·M` for the product @p masks.
static qco::DynamicMatrix applyRotation(const qco::DynamicMatrix& matrix,
                                        const PauliMasks& masks, double angle) {
  static constexpr std::array<qco::Complex, 4> POWERS_OF_I = {
      qco::Complex{1.0, 0.0},
      qco::Complex{0.0, 1.0},
      qco::Complex{-1.0, 0.0},
      qco::Complex{0.0, -1.0},
  };
  const double diagonal = std::cos(angle);
  // −i·sin φ·i^numY
  const auto offDiagonal =
      qco::Complex{0.0, -std::sin(angle)} * POWERS_OF_I.at(masks.numY % 4);

  const int64_t dim = matrix.rows();
  qco::DynamicMatrix result(dim);
  for (int64_t row = 0; row < dim; ++row) {
    const auto basis = static_cast<uint64_t>(row);
    const double parity =
        std::popcount(basis & masks.sign) % 2 == 0 ? 1.0 : -1.0;
    const auto target = static_cast<int64_t>(basis ^ masks.flip);
    for (int64_t column = 0; column < dim; ++column) {
      const qco::Complex entry = matrix(row, column);
      result(row, column) += diagonal * entry;
      result(target, column) += parity * offDiagonal * entry;
    }
  }
  return result;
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

size_t PPROp::getPauliWeight() {
  return llvm::count_if(getPaulis().getAsValueRange<PauliAttr, Pauli>(),
                        [](Pauli pauli) { return pauli != Pauli::I; });
}

qco::DynamicMatrix PPROp::getUnitaryMatrix() {
  const size_t numQubits = getQubitsIn().size();
  PauliMasks masks;
  for (auto [i, pauli] :
       llvm::enumerate(getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
    masks.add(pauli, numQubits, i);
  }
  return applyRotation(identityOn(numQubits), masks, getAngle());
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

//===----------------------------------------------------------------------===//
// LayerOp
//===----------------------------------------------------------------------===//

void LayerOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                    ValueRange qubits) {
  odsState.addOperands(qubits);
  odsState.addTypes(qubits.getTypes());
  Region* region = odsState.addRegion();
  Block& body = region->emplaceBlock();
  for (Value qubit : qubits) {
    body.addArgument(qubit.getType(), odsState.location);
  }
}

LogicalResult LayerOp::verifyRegions() {
  const size_t numQubits = getQubitsIn().size();
  if (getQubitsOut().size() != numQubits) {
    return emitOpError("requires one result for each operand, but found ")
           << getQubitsOut().size() << " results and " << numQubits
           << " operands";
  }
  Block* body = getBody();
  if (body->getNumArguments() != numQubits ||
      !llvm::all_of(body->getArgumentTypes(), llvm::IsaPred<qco::QubitType>)) {
    return emitOpError("requires one qubit block argument for each operand");
  }

  // The wire of each live qubit value. A use removes its value, so a value
  // that is used twice, or that does not enter through a block argument, is
  // not found.
  DenseMap<Value, size_t> wires;
  for (auto [i, argument] : llvm::enumerate(body->getArguments())) {
    wires[argument] = i;
  }
  for (Operation& op : body->without_terminator()) {
    auto rotation = dyn_cast<PPROp>(op);
    if (!rotation || rotation.isClifford()) {
      auto diagnostic = emitOpError(
          "may contain only non-Clifford rotations, which are pbc.ppr with "
          "an angle exponent of at least 3");
      diagnostic.attachNote(op.getLoc()) << "this operation is not one";
      return diagnostic;
    }
    for (auto [in, out] :
         llvm::zip_equal(rotation.getQubitsIn(), rotation.getQubitsOut())) {
      const auto it = wires.find(in);
      if (it == wires.end()) {
        auto diagnostic = emitOpError(
            "requires each member to act on block arguments or on results "
            "of earlier members, and each qubit value to have one use");
        diagnostic.attachNote(op.getLoc()) << "this member violates it";
        return diagnostic;
      }
      const size_t wire = it->second;
      wires.erase(it);
      wires[out] = wire;
    }
  }

  Operation* terminator = body->getTerminator();
  if (terminator->getNumOperands() != numQubits) {
    return emitOpError("requires pbc.yield to return one qubit for each "
                       "operand, but it returns ")
           << terminator->getNumOperands();
  }
  for (auto [i, yielded] : llvm::enumerate(terminator->getOperands())) {
    const auto it = wires.find(yielded);
    if (it == wires.end() || it->second != i) {
      return emitOpError("requires operand ")
             << i << " of pbc.yield to continue block argument " << i;
    }
  }
  return success();
}

Value LayerOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output);
      result && result.getOwner() == getOperation()) {
    return getQubitsIn()[result.getResultNumber()];
  }
  llvm::reportFatalUsageError("Given qubit is not an output of the operation");
}

Value LayerOp::getOutputForInput(Value input) {
  for (auto [in, out] : llvm::zip_equal(getQubitsIn(), getQubitsOut())) {
    if (in == input) {
      return out;
    }
  }
  llvm::reportFatalUsageError("Given qubit is not an input of the operation");
}

iterator_range<Block::op_iterator<PPROp>> LayerOp::getMembers() {
  return getBody()->getOps<PPROp>();
}

size_t LayerOp::getNumMembers() { return llvm::range_size(getMembers()); }

size_t LayerOp::getNumMembersWithExponent(uint64_t exponent) {
  return llvm::count_if(getMembers(), [&](PPROp member) {
    return member.getAngleExponent() == exponent;
  });
}

DenseMap<Value, size_t> LayerOp::getQubitIndices() {
  DenseMap<Value, size_t> indices;
  for (auto [i, argument] : llvm::enumerate(getBody()->getArguments())) {
    indices[argument] = i;
  }
  for (PPROp member : getMembers()) {
    for (auto [in, out] :
         llvm::zip_equal(member.getQubitsIn(), member.getQubitsOut())) {
      indices[out] = indices.at(in);
    }
  }
  return indices;
}

SmallVector<size_t> LayerOp::getSupport() {
  const DenseMap<Value, size_t> indices = getQubitIndices();
  SmallVector<bool> used(getQubitsIn().size(), false);
  for (PPROp member : getMembers()) {
    for (auto [qubit, pauli] : llvm::zip_equal(
             member.getQubitsIn(),
             member.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
      if (pauli != Pauli::I) {
        used[indices.at(qubit)] = true;
      }
    }
  }
  SmallVector<size_t> support;
  for (auto [i, isUsed] : llvm::enumerate(used)) {
    if (isUsed) {
      support.push_back(i);
    }
  }
  return support;
}

qco::DynamicMatrix LayerOp::getUnitaryMatrix() {
  const size_t numQubits = getQubitsIn().size();
  const DenseMap<Value, size_t> indices = getQubitIndices();
  qco::DynamicMatrix matrix = identityOn(numQubits);
  // A later member multiplies from the left.
  for (PPROp member : getMembers()) {
    PauliMasks masks;
    for (auto [qubit, pauli] : llvm::zip_equal(
             member.getQubitsIn(),
             member.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
      masks.add(pauli, numQubits, indices.at(qubit));
    }
    matrix = applyRotation(matrix, masks, member.getAngle());
  }
  return matrix;
}
