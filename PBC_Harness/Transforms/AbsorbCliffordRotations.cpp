/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir::pbc {

#define GEN_PASS_DEF_ABSORBCLIFFORDROTATIONS
#include "Transforms/Passes.h.inc"

//===----------------------------------------------------------------------===//
// Pauli algebra
//===----------------------------------------------------------------------===//

namespace {

/// The product of two letters: a letter times the factor `i^phase`.
struct LetterProduct {
  Pauli letter;
  unsigned phase;
};

} // namespace

/// Returns the letter after @p letter in the cyclic order X, Y, Z.
static Pauli nextInCycle(Pauli letter) {
  switch (letter) {
  case Pauli::X:
    return Pauli::Y;
  case Pauli::Y:
    return Pauli::Z;
  case Pauli::Z:
    return Pauli::X;
  case Pauli::I:
    llvm_unreachable("I has no successor");
  }
}

/// Returns the product `a·b` of two single-qubit Pauli operators.
static LetterProduct multiply(Pauli a, Pauli b) {
  if (a == Pauli::I) {
    return {.letter = b, .phase = 0};
  }
  if (b == Pauli::I) {
    return {.letter = a, .phase = 0};
  }
  if (a == b) {
    return {.letter = Pauli::I, .phase = 0};
  }
  // XY = iZ, YZ = iX, and ZX = iY. The reverse order gives −i.
  if (nextInCycle(a) == b) {
    return {.letter = nextInCycle(b), .phase = 1};
  }
  return {.letter = nextInCycle(a), .phase = 3};
}

/// Returns true if two single-qubit Pauli operators anticommute.
static bool anticommute(Pauli a, Pauli b) {
  return a != Pauli::I && b != Pauli::I && a != b;
}

/// Returns the product of two signs.
static Sign multiply(Sign a, Sign b) {
  return a == b ? Sign::Plus : Sign::Minus;
}

static SmallVector<Pauli> lettersOf(ArrayAttr paulis) {
  return llvm::to_vector(paulis.getAsValueRange<PauliAttr, Pauli>());
}

//===----------------------------------------------------------------------===//
// IR queries
//===----------------------------------------------------------------------===//

/// Returns true if @p op is directly in the body of a `func.func` or of a
/// `pbc.layer` there.
static bool isInFunctionOrLayerBody(Operation* op) {
  Operation* parent = op->getParentOp();
  if (isa_and_present<LayerOp>(parent)) {
    parent = parent->getParentOp();
  }
  return isa_and_present<func::FuncOp>(parent);
}

/// Returns true if a Clifford rotation in @p block can move past @p op.
///
/// These are the Pauli product measurements, non-Clifford rotations, and
/// layers in @p block.
static bool canMovePast(Operation* op, Block* block) {
  if (op->getBlock() != block) {
    return false;
  }
  if (isa<PPMOp, LayerOp>(op)) {
    return true;
  }
  auto rotation = dyn_cast<PPROp>(op);
  return rotation && !rotation.isClifford();
}

/// Returns true if the program discards the state of @p qubit at its user.
///
/// The user must be in @p block and be `qco.sink`, `qco.reset`, or a
/// `qtensor.insert` at a constant index whose register reaches
/// `qtensor.dealloc` in @p block through inserts and extracts at other
/// constant indices only.
static bool endsQubit(Value qubit, Block* block) {
  Operation* user = *qubit.user_begin();
  if (user->getBlock() != block) {
    return false;
  }
  if (isa<qco::SinkOp, qco::ResetOp>(user)) {
    return true;
  }
  auto insert = dyn_cast<qtensor::InsertOp>(user);
  if (!insert) {
    return false;
  }
  const auto slot = getConstantIntValue(insert.getIndex());
  if (!slot) {
    return false;
  }
  // Returns true if the register operation @p op accesses another constant
  // slot.
  auto accessesOtherSlot = [&](Value index) {
    const auto other = getConstantIntValue(index);
    return other && *other != *slot;
  };
  // The register chain is linear and acyclic, so the loop ends.
  Value reg = insert.getResult();
  while (true) {
    Operation* next = *reg.user_begin();
    if (next->getBlock() != block) {
      return false;
    }
    if (isa<qtensor::DeallocOp>(next)) {
      return true;
    }
    if (auto nextInsert = dyn_cast<qtensor::InsertOp>(next);
        nextInsert && accessesOtherSlot(nextInsert.getIndex())) {
      reg = nextInsert.getResult();
      continue;
    }
    if (auto extract = dyn_cast<qtensor::ExtractOp>(next);
        extract && accessesOtherSlot(extract.getIndex())) {
      reg = extract.getOutTensor();
      continue;
    }
    return false;
  }
}

/// Returns the next operation of @p rotation.
///
/// This is the first operation in block order that uses a result of
/// @p rotation and that the rotation can move past, or null if there is none.
static Operation* findNextOperation(PPROp rotation) {
  Block* block = rotation->getBlock();
  Operation* first = nullptr;
  for (Value result : rotation.getQubitsOut()) {
    Operation* user = *result.user_begin();
    if (canMovePast(user, block) &&
        (first == nullptr || user->isBeforeInBlock(first))) {
      first = user;
    }
  }
  return first;
}

/// Returns the first user of a result of @p rotation that blocks it.
///
/// A user blocks the rotation if it neither ends its qubit nor is an
/// operation that the rotation can move past.
///
/// \returns The user, or null if every user ends its qubit or can be passed.
static Operation* findFirstBlockingUser(PPROp rotation) {
  Block* block = rotation->getBlock();
  Operation* first = nullptr;
  Operation* firstAncestor = nullptr;
  for (Value result : rotation.getQubitsOut()) {
    Operation* user = *result.user_begin();
    if (endsQubit(result, block) || canMovePast(user, block)) {
      continue;
    }
    // Users in nested regions are ordered by their ancestor in the block.
    // Users outside the block come last.
    Operation* ancestor = block->findAncestorOpInBlock(*user);
    if (first == nullptr ||
        (ancestor != nullptr && (firstAncestor == nullptr ||
                                 ancestor->isBeforeInBlock(firstAncestor)))) {
      first = user;
      firstAncestor = ancestor;
    }
  }
  return first;
}

/// Collects the operations that must move with @p rotation past @p next.
///
/// These are the operations strictly between @p rotation and @p next in
/// block order that use results of @p rotation, directly or through other
/// such operations, including uses in nested regions.
///
/// \param members Receives the operations, for membership tests.
/// \returns The operations in block order.
static SmallVector<Operation*>
collectDependents(PPROp rotation, Operation* next,
                  SmallPtrSetImpl<Operation*>& members) {
  Block* block = rotation->getBlock();
  SmallVector<Operation*> dependents;
  SmallVector<Operation*> worklist{rotation};
  while (!worklist.empty()) {
    Operation* op = worklist.pop_back_val();
    for (Operation* user : op->getUsers()) {
      Operation* ancestor = block->findAncestorOpInBlock(*user);
      if (ancestor != nullptr && ancestor != next &&
          ancestor->isBeforeInBlock(next) && members.insert(ancestor).second) {
        dependents.push_back(ancestor);
        worklist.push_back(ancestor);
      }
    }
  }
  llvm::sort(dependents,
             [](Operation* a, Operation* b) { return a->isBeforeInBlock(b); });
  return dependents;
}

/// Checks that @p rotation and @p dependents can move past @p next.
///
/// Fails if @p next uses a result of a dependent, if a dependent is a
/// Pauli product measurement, a non-Clifford rotation, or a layer, or if a
/// dependent with memory effects would move past an operation with memory
/// effects that stays.
static LogicalResult checkMovable(PPROp rotation, Operation* next,
                                  ArrayRef<Operation*> dependents,
                                  const SmallPtrSetImpl<Operation*>& members) {
  for (Value operand : next->getOperands()) {
    Operation* producer = operand.getDefiningOp();
    if (producer != nullptr && members.contains(producer)) {
      return failure();
    }
  }
  if (llvm::any_of(dependents, [&](Operation* op) {
        return canMovePast(op, rotation->getBlock());
      })) {
    return failure();
  }
  bool effectsMove = false;
  for (Operation* op = rotation->getNextNode(); op != next;
       op = op->getNextNode()) {
    if (isMemoryEffectFree(op)) {
      continue;
    }
    if (members.contains(op)) {
      effectsMove = true;
    } else if (effectsMove) {
      return failure();
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Rewrites
//===----------------------------------------------------------------------===//

/// Replaces @p rotation with a rotation on its qubits whose letter is not `I`.
///
/// Removes @p rotation if all its letters are `I`. That rotation is a global
/// phase.
///
/// \returns Nothing if @p rotation has no letter `I`. Otherwise the new
///          rotation, or null if @p rotation was removed.
static std::optional<PPROp> dropIdentityQubits(PPROp rotation,
                                               RewriterBase& rewriter) {
  SmallVector<Pauli> letters = lettersOf(rotation.getPaulis());
  if (llvm::none_of(letters, [](Pauli p) { return p == Pauli::I; })) {
    return std::nullopt;
  }
  SmallVector<Value> qubits;
  SmallVector<Pauli> kept;
  for (auto [qubit, letter] :
       llvm::zip_equal(rotation.getQubitsIn(), letters)) {
    if (letter != Pauli::I) {
      qubits.push_back(qubit);
      kept.push_back(letter);
    }
  }
  if (kept.empty()) {
    rewriter.replaceOp(rotation, rotation.getQubitsIn());
    return PPROp();
  }
  rewriter.setInsertionPoint(rotation);
  auto reduced = PPROp::create(rewriter, rotation.getLoc(), qubits, kept,
                               rotation.getSign(), rotation.getAngleExponent());
  SmallVector<Value> replacements;
  size_t position = 0;
  for (auto [qubit, letter] :
       llvm::zip_equal(rotation.getQubitsIn(), letters)) {
    replacements.push_back(
        letter == Pauli::I ? qubit : reduced.getQubitsOut()[position++]);
  }
  rewriter.replaceOp(rotation, replacements);
  return reduced;
}

/// Moves @p rotation past @p next, which becomes an operation on `U†QU`.
///
/// Creates the changed operation at the position of @p next and a copy of
/// @p rotation directly after it, then moves @p dependents after the copy.
/// @p rotation has no letter `I`.
///
/// \returns The copy, which replaces @p rotation.
template <typename OpTy>
static PPROp moveRotationPast(PPROp rotation, OpTy next,
                              ArrayRef<Operation*> dependents,
                              RewriterBase& rewriter) {
  SmallVector<Pauli> rotationLetters = lettersOf(rotation.getPaulis());
  const size_t numRotationQubits = rotationLetters.size();

  // The operands and letters of the changed operation, and for each qubit of
  // `next` the rotation qubit that it continues, if any.
  SmallVector<Value> qubits;
  SmallVector<Pauli> letters = lettersOf(next.getPaulis());
  SmallVector<std::optional<size_t>> rotationQubitOf;
  // The operand of the changed operation for each rotation qubit, if any.
  SmallVector<std::optional<size_t>> positionOf(numRotationQubits);
  bool anticommutes = false;
  for (auto [position, qubit] : llvm::enumerate(next.getQubitsIn())) {
    auto result = dyn_cast<OpResult>(qubit);
    if (!result || result.getOwner() != rotation) {
      qubits.push_back(qubit);
      rotationQubitOf.push_back(std::nullopt);
      continue;
    }
    const size_t i = result.getResultNumber();
    qubits.push_back(rotation.getQubitsIn()[i]);
    rotationQubitOf.push_back(i);
    positionOf[i] = position;
    anticommutes ^= anticommute(rotationLetters[i], letters[position]);
  }

  Sign sign = next.getSign();
  if (anticommutes && rotation.isPauli()) {
    // U†QU = −Q.
    sign = multiply(sign, Sign::Minus);
  } else if (anticommutes) {
    // U†QU = i·s·P·Q. The leading i and the letter products give ±1, because
    // P and Q anticommute.
    unsigned phase = 1;
    for (auto [position, i] : llvm::enumerate(rotationQubitOf)) {
      if (i) {
        const auto product = multiply(rotationLetters[*i], letters[position]);
        letters[position] = product.letter;
        phase += product.phase;
      }
    }
    // The other rotation qubits have the letters of P.
    for (size_t i = 0; i < numRotationQubits; ++i) {
      if (!positionOf[i]) {
        positionOf[i] = qubits.size();
        qubits.push_back(rotation.getQubitsIn()[i]);
        letters.push_back(rotationLetters[i]);
      }
    }
    assert(phase % 2 == 0 && "anticommuting products have a real factor");
    sign = multiply(multiply(sign, rotation.getSign()),
                    phase % 4 == 0 ? Sign::Plus : Sign::Minus);
  }

  rewriter.setInsertionPoint(next);
  OpTy changed;
  if constexpr (std::is_same_v<OpTy, PPROp>) {
    changed = PPROp::create(rewriter, next.getLoc(), qubits, letters, sign,
                            next.getAngleExponent());
  } else {
    changed = PPMOp::create(rewriter, next.getLoc(), qubits, letters, sign);
  }
  SmallVector<Value> rotationQubits;
  for (size_t i = 0; i < numRotationQubits; ++i) {
    rotationQubits.push_back(positionOf[i]
                                 ? changed.getQubitsOut()[*positionOf[i]]
                                 : rotation.getQubitsIn()[i]);
  }
  auto moved = PPROp::create(rewriter, rotation.getLoc(), rotationQubits,
                             rotationLetters, rotation.getSign(),
                             rotation.getAngleExponent());
  Operation* last = moved;
  for (Operation* dependent : dependents) {
    rewriter.moveOpAfter(dependent, last);
    last = dependent;
  }

  SmallVector<Value> nextReplacements;
  for (auto [position, i] : llvm::enumerate(rotationQubitOf)) {
    nextReplacements.push_back(i ? moved.getQubitsOut()[*i]
                                 : changed.getQubitsOut()[position]);
  }
  if constexpr (std::is_same_v<OpTy, PPMOp>) {
    nextReplacements.push_back(changed.getResult());
  }
  rewriter.replaceOp(next, nextReplacements);
  // Replacing instead of updating the rotation in place makes the greedy
  // driver retry the operations that define its operands.
  rewriter.replaceOp(rotation, moved.getQubitsOut());
  return moved;
}

/// Replaces @p layer with a layer on @p operands that has the same members.
///
/// The new layer keeps the wires of @p layer that are not in @p removed, in
/// their order, and adds one wire at the end for each further value of
/// @p operands. @p operands starts with the operands of the kept wires. A
/// removed wire must pass its block argument directly to `pbc.yield`, so its
/// result is replaced with its operand. The body moves without a copy.
///
/// \returns The new layer. Its results replace those of the kept wires.
static LayerOp rebuildLayer(LayerOp layer, ValueRange operands,
                            const BitVector& removed, RewriterBase& rewriter) {
  Block* body = layer.getBody();
  Operation* yield = body->getTerminator();
  rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(removed); });
  body->eraseArguments(removed);
  for (Value operand : operands.drop_front(body->getNumArguments())) {
    BlockArgument argument =
        body->addArgument(operand.getType(), operand.getLoc());
    rewriter.modifyOpInPlace(yield, [&] {
      yield->insertOperands(yield->getNumOperands(), argument);
    });
  }

  rewriter.setInsertionPoint(layer);
  auto rebuilt =
      LayerOp::create(rewriter, layer.getLoc(), TypeRange(operands), operands);
  rewriter.inlineRegionBefore(layer.getRegion(), rebuilt.getRegion(),
                              rebuilt.getRegion().end());
  SmallVector<Value> replacements;
  auto result = rebuilt.getQubitsOut().begin();
  for (auto [i, operand] : llvm::enumerate(layer.getQubitsIn())) {
    replacements.push_back(removed.test(i) ? operand : Value(*result++));
  }
  rewriter.replaceOp(layer, replacements);
  return rebuilt;
}

/// Moves @p rotation into @p layer, to the start of its body.
///
/// The layer gains a wire for each qubit of @p rotation that it does not use,
/// so that a member that anticommutes with the rotation can act on it.
/// @p dependents move after the layer. @p rotation has no letter `I`.
///
/// \returns The rotation in the body, which replaces @p rotation.
static PPROp enterLayer(PPROp rotation, LayerOp layer,
                        ArrayRef<Operation*> dependents,
                        RewriterBase& rewriter) {
  // The operands of the new layer, and the wire of each rotation qubit.
  const size_t numWires = layer.getNumQubits();
  SmallVector<Value> operands(layer.getQubitsIn());
  SmallVector<size_t> wireOf;
  for (auto [in, out] :
       llvm::zip_equal(rotation.getQubitsIn(), rotation.getQubitsOut())) {
    OpOperand& use = *out.use_begin();
    if (use.getOwner() == layer) {
      wireOf.push_back(use.getOperandNumber());
      operands[wireOf.back()] = in;
    } else {
      wireOf.push_back(operands.size());
      operands.push_back(in);
    }
  }
  LayerOp rebuilt =
      rebuildLayer(layer, operands, BitVector(numWires), rewriter);
  for (auto [wire, out] : llvm::zip_equal(wireOf, rotation.getQubitsOut())) {
    if (wire >= numWires) {
      rewriter.replaceAllUsesWith(out, rebuilt.getQubitsOut()[wire]);
    }
  }

  Block* body = rebuilt.getBody();
  SmallVector<Value> arguments = llvm::map_to_vector(
      wireOf, [&](size_t wire) -> Value { return body->getArgument(wire); });
  rewriter.setInsertionPointToStart(body);
  auto moved = PPROp::create(rewriter, rotation.getLoc(), arguments,
                             lettersOf(rotation.getPaulis()),
                             rotation.getSign(), rotation.getAngleExponent());
  for (auto [argument, out] :
       llvm::zip_equal(arguments, moved.getQubitsOut())) {
    rewriter.replaceAllUsesExcept(argument, out, moved);
  }
  Operation* last = rebuilt;
  for (Operation* dependent : dependents) {
    rewriter.moveOpAfter(dependent, last);
    last = dependent;
  }
  rewriter.eraseOp(rotation);
  return moved;
}

/// Moves @p rotation, whose results all go to `pbc.yield`, directly after its
/// layer.
///
/// The layer loses the wires on which only the rotation acts.
///
/// \returns The rotation after the layer, which replaces @p rotation.
static PPROp exitLayer(PPROp rotation, RewriterBase& rewriter) {
  auto layer = cast<LayerOp>(rotation->getParentOp());
  BitVector removed(layer.getNumQubits());
  SmallVector<Value> qubits;
  for (auto [in, out] :
       llvm::zip_equal(rotation.getQubitsIn(), rotation.getQubitsOut())) {
    const size_t wire = out.use_begin()->getOperandNumber();
    qubits.push_back(layer.getQubitsOut()[wire]);
    if (isa<BlockArgument>(in) && in.hasOneUse()) {
      removed.set(wire);
    }
  }
  rewriter.setInsertionPointAfter(layer);
  auto moved = PPROp::create(rewriter, rotation.getLoc(), qubits,
                             lettersOf(rotation.getPaulis()),
                             rotation.getSign(), rotation.getAngleExponent());
  for (auto [qubit, out] : llvm::zip_equal(qubits, moved.getQubitsOut())) {
    rewriter.replaceAllUsesExcept(qubit, out, moved);
  }
  rewriter.replaceOp(rotation, rotation.getQubitsIn());
  if (removed.any()) {
    SmallVector<Value> operands;
    for (auto [i, operand] : llvm::enumerate(layer.getQubitsIn())) {
      if (!removed.test(i)) {
        operands.push_back(operand);
      }
    }
    rebuildLayer(layer, operands, removed, rewriter);
  }
  return moved;
}

//===----------------------------------------------------------------------===//
// Absorption
//===----------------------------------------------------------------------===//

/// Returns true if @p rotation is a Pauli or Clifford rotation directly in the
/// body of a `func.func` or of a `pbc.layer` there.
static bool isSupported(PPROp rotation) {
  return rotation.isClifford() && isInFunctionOrLayerBody(rotation);
}

FailureOr<PPROp> advanceCliffordRotation(PPROp rotation,
                                         RewriterBase& rewriter) {
  if (!isSupported(rotation)) {
    return failure();
  }
  if (auto reduced = dropIdentityQubits(rotation, rewriter)) {
    return *reduced;
  }
  Block* block = rotation->getBlock();
  if (llvm::all_of(rotation.getQubitsOut(),
                   [&](Value qubit) { return endsQubit(qubit, block); })) {
    rewriter.replaceOp(rotation, rotation.getQubitsIn());
    return PPROp();
  }
  // Only a rotation in a layer body can have pbc.yield as user.
  if (llvm::all_of(rotation.getQubitsOut(), [](Value qubit) {
        return isa<YieldOp>(*qubit.user_begin());
      })) {
    return exitLayer(rotation, rewriter);
  }
  Operation* next = findNextOperation(rotation);
  if (next == nullptr) {
    return failure();
  }
  SmallPtrSet<Operation*, 8> members;
  SmallVector<Operation*> dependents =
      collectDependents(rotation, next, members);
  if (failed(checkMovable(rotation, next, dependents, members))) {
    return failure();
  }
  if (auto layer = dyn_cast<LayerOp>(next)) {
    return enterLayer(rotation, layer, dependents, rewriter);
  }
  if (auto measurement = dyn_cast<PPMOp>(next)) {
    return moveRotationPast(rotation, measurement, dependents, rewriter);
  }
  return moveRotationPast(rotation, cast<PPROp>(next), dependents, rewriter);
}

/// Reports that @p rotation is outside the supported input.
static void emitUnsupportedRotation(PPROp rotation) {
  rotation.emitOpError(
      "cannot be absorbed: the pass supports Pauli and Clifford rotations "
      "only directly in the body of a func.func or of a pbc.layer there");
}

/// Reports that an operation blocks @p rotation.
static void emitBlockedRotation(PPROp rotation) {
  auto diagnostic = rotation.emitOpError(
      "could not be absorbed: an operation that the rotation cannot move "
      "past, or that cannot be reordered, uses one of its qubits");
  if (Operation* blocker = findFirstBlockingUser(rotation)) {
    diagnostic.attachNote(blocker->getLoc())
        << "this user neither ends the qubit nor is a Pauli product "
           "measurement, non-Clifford rotation, or layer in the same block";
  }
}

LogicalResult absorbCliffordRotation(PPROp rotation, RewriterBase& rewriter) {
  if (!isSupported(rotation)) {
    emitUnsupportedRotation(rotation);
    return failure();
  }
  while (rotation) {
    auto next = advanceCliffordRotation(rotation, rewriter);
    if (failed(next)) {
      emitBlockedRotation(rotation);
      return failure();
    }
    rotation = *next;
  }
  return success();
}

/// Returns the operation in the body of a `func.func` that is @p rotation or
/// the layer that contains it.
static Operation* getFunctionLevelOp(PPROp rotation) {
  Operation* parent = rotation->getParentOp();
  return isa<LayerOp>(parent) ? parent : rotation.getOperation();
}

/// Returns true if @p a comes before @p b in program order.
///
/// Both rotations are supported and in the same function. Program order is
/// the order of the function-level operations, and the block order of the
/// layer body for two members of the same layer.
static bool isBeforeInProgram(PPROp a, PPROp b) {
  Operation* outerA = getFunctionLevelOp(a);
  Operation* outerB = getFunctionLevelOp(b);
  if (outerA == outerB) {
    return a != b && a->isBeforeInBlock(b);
  }
  Block* blockA = outerA->getBlock();
  Block* blockB = outerB->getBlock();
  if (blockA == blockB) {
    return outerA->isBeforeInBlock(outerB);
  }
  // The function body has several blocks.
  for (Block& block : *blockA->getParent()) {
    if (&block == blockA) {
      return true;
    }
    if (&block == blockB) {
      return false;
    }
  }
  llvm_unreachable("both blocks are in the function body");
}

LogicalResult absorbCliffordRotations(ArrayRef<PPROp> seeds,
                                      RewriterBase& rewriter) {
  // The supported seeds of each function, in the order of the first seed of
  // each function.
  llvm::MapVector<func::FuncOp, SmallVector<PPROp>> seedsOf;
  bool absorbedAll = true;
  for (PPROp seed : seeds) {
    if (!isSupported(seed)) {
      emitUnsupportedRotation(seed);
      absorbedAll = false;
      continue;
    }
    seedsOf[seed->getParentOfType<func::FuncOp>()].push_back(seed);
  }
  for (auto& [func, functionSeeds] : seedsOf) {
    llvm::sort(functionSeeds, isBeforeInProgram);
    functionSeeds.erase(llvm::unique(functionSeeds), functionSeeds.end());
    // A rotation moves only later and never past another Clifford rotation,
    // so it never replaces a seed that waits.
    for (PPROp seed : llvm::reverse(functionSeeds)) {
      if (failed(absorbCliffordRotation(seed, rewriter))) {
        absorbedAll = false;
      }
    }
  }
  return success(absorbedAll);
}

namespace {

/// Does one `advanceCliffordRotation` step: moves a Clifford rotation one
/// operation later, into or out of a layer, or removes it.
struct AbsorbCliffordRotation final : OpRewritePattern<PPROp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PPROp rotation,
                                PatternRewriter& rewriter) const override {
    if (failed(advanceCliffordRotation(rotation, rewriter))) {
      return rewriter.notifyMatchFailure(
          rotation, "not a Clifford rotation in a function or layer body, or "
                    "an operation blocks it");
    }
    return success();
  }
};

} // namespace

void populateAbsorbCliffordRotationPatterns(RewritePatternSet& patterns) {
  patterns.add<AbsorbCliffordRotation>(patterns.getContext());
}

bool reachesQubitEnd(Value qubit) {
  while (qubit.hasOneUse()) {
    OpOperand& use = *qubit.use_begin();
    Operation* user = use.getOwner();
    if (isa<YieldOp>(user)) {
      // The qubit leaves the layer body at the result of the same index.
      qubit = user->getParentOp()->getResult(use.getOperandNumber());
      continue;
    }
    Block* block = qubit.getParentBlock();
    if (!canMovePast(user, block)) {
      return endsQubit(qubit, block);
    }
    qubit = cast<qco::WireOpInterface>(user).getOutputForInput(qubit);
  }
  return false;
}

namespace {

struct AbsorbCliffordRotations final
    : impl::AbsorbCliffordRotationsBase<AbsorbCliffordRotations> {
  using AbsorbCliffordRotationsBase::AbsorbCliffordRotationsBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    if (failed(qco::verifyLinearity(moduleOp))) {
      signalPassFailure();
      return;
    }

    // Report every unsupported rotation before any change.
    SmallVector<PPROp> rotations;
    bool supported = true;
    moduleOp.walk([&](PPROp rotation) {
      if (!rotation.isClifford()) {
        return;
      }
      if (!isInFunctionOrLayerBody(rotation)) {
        emitUnsupportedRotation(rotation);
        supported = false;
        return;
      }
      rotations.push_back(rotation);
    });
    if (!supported) {
      signalPassFailure();
      return;
    }
    if (rotations.empty()) {
      markAllAnalysesPreserved();
      return;
    }
    IRRewriter rewriter(moduleOp.getContext());
    if (failed(absorbCliffordRotations(rotations, rewriter))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
