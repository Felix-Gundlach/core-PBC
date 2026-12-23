/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/CliffordAbsorption.h"

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "Analysis/Layering.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir::pbc {
#define GEN_PASS_DEF_ABSORBCLIFFORDROTATIONS
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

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

//===----------------------------------------------------------------------===//
// IR queries
//===----------------------------------------------------------------------===//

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

/// Replaces @p op with an operation that has the product @p letters and
/// @p sign, and that also acts on @p added, after the qubits of @p op.
///
/// The later uses of @p added continue at the results of the new operation.
template <typename OpTy>
static OpTy addQubits(OpTy op, ArrayRef<Value> added, ArrayRef<Pauli> letters,
                      Sign sign, RewriterBase& rewriter) {
  SmallVector<Value> qubits = llvm::to_vector_of<Value>(op.getQubitsIn());
  const size_t numKept = qubits.size();
  llvm::append_range(qubits, added);
  rewriter.setInsertionPoint(op);
  OpTy wider;
  if constexpr (std::is_same_v<OpTy, PPROp>) {
    wider = PPROp::create(rewriter, op.getLoc(), qubits, letters, sign,
                          op.getAngleExponent());
  } else {
    wider = PPMOp::create(rewriter, op.getLoc(), qubits, letters, sign);
  }
  for (auto [qubit, out] :
       llvm::zip_equal(added, wider.getQubitsOut().drop_front(numKept))) {
    rewriter.replaceAllUsesExcept(qubit, out, wider);
  }
  SmallVector<Value> replacements =
      llvm::to_vector_of<Value>(wider.getQubitsOut().take_front(numKept));
  if constexpr (std::is_same_v<OpTy, PPMOp>) {
    replacements.push_back(wider.getResult());
  }
  rewriter.replaceOp(op, replacements);
  return wider;
}

namespace {

/// A Pauli or Clifford rotation `U` that is not in the IR while it moves.
///
/// Only this class may change the IR between the construction and `insert`,
/// because it keeps values and a position in the IR.
class MovingRotation {
public:
  /// Takes @p rotation out of the IR, and drops its qubits with the letter
  /// `I`.
  MovingRotation(PPROp rotation, RewriterBase& rewriter);

  /// Returns true if `U` has no qubit left. It is then a global phase.
  [[nodiscard]] bool isIdentity() const { return qubits_.empty(); }

  /// Moves `U` past @p next, or into it if it is a layer.
  ///
  /// @p next is an operation that `U` can move past (`canMovePast`), and no
  /// operation between `U` and @p next uses a qubit of `U`, except those that
  /// the caller moves after `U`.
  void advance(Operation* next);

  /// Moves `U` out of its layer. No member after `U` uses a qubit of `U`.
  ///
  /// The layer loses the wires of `U` on which no member acts.
  void leaveLayer();

  /// Moves `U` until dependent operations must move with it or an operation
  /// blocks it.
  ///
  /// \returns The rotation in the IR, or null if `U` is absorbed.
  PPROp moveFreely();

  /// Puts `U` into the IR at its position.
  PPROp insert();

private:
  /// Returns the layer around `U`, or null.
  [[nodiscard]] LayerOp getLayer() const {
    return dyn_cast<LayerOp>(position_.getBlock()->getParentOp());
  }
  /// Returns true if `U` is in a layer that has no wire for @p qubit.
  [[nodiscard]] bool isOutsideLayer(Value qubit) const {
    return getLayer() && qubit.getParentBlock() != position_.getBlock();
  }
  /// Returns the first user of a qubit of `U` in block order, or null if a
  /// user is in another block.
  [[nodiscard]] Operation* findFirstUser() const;
  /// Adds a wire to the layer around `U` for each qubit that has none.
  void addMissingWires();
  /// Moves `U` past the measurement or non-Clifford rotation @p next, which
  /// becomes an operation on `U†QU`.
  template <typename OpTy> void movePast(OpTy next);

  RewriterBase& rewriter_;
  Location loc_;
  Sign sign_;
  uint64_t angleExponent_;
  /// The letters of the product. None of them is `I`.
  SmallVector<Pauli> letters_;
  /// The qubit of each letter at the position of `U`. A qubit without a wire
  /// of the layer around `U` has its value before the layer.
  SmallVector<Value> qubits_;
  /// The position in the IR.
  OpBuilder::InsertPoint position_;
};

} // namespace

/// Returns the position directly after @p op.
static OpBuilder::InsertPoint getPositionAfter(Operation* op) {
  return {op->getBlock(), std::next(op->getIterator())};
}

MovingRotation::MovingRotation(PPROp rotation, RewriterBase& rewriter)
    : rewriter_(rewriter), loc_(rotation.getLoc()), sign_(rotation.getSign()),
      angleExponent_(rotation.getAngleExponent()),
      position_(getPositionAfter(rotation)) {
  for (auto [qubit, letter] :
       llvm::zip_equal(rotation.getQubitsIn(), rotation.getLetters())) {
    if (letter != Pauli::I) {
      qubits_.push_back(qubit);
      letters_.push_back(letter);
    }
  }
  // Erasing the rotation instead of updating it in place makes the greedy
  // driver retry the operations that define its operands.
  rewriter.replaceOp(rotation, rotation.getQubitsIn());
}

PPROp MovingRotation::insert() {
  addMissingWires();
  rewriter_.restoreInsertionPoint(position_);
  auto rotation =
      PPROp::create(rewriter_, loc_, qubits_, letters_, sign_, angleExponent_);
  for (auto [qubit, out] : llvm::zip_equal(qubits_, rotation.getQubitsOut())) {
    rewriter_.replaceAllUsesExcept(qubit, out, rotation);
  }
  return rotation;
}

Operation* MovingRotation::findFirstUser() const {
  Operation* first = nullptr;
  for (Value qubit : qubits_) {
    if (isOutsideLayer(qubit)) {
      continue;
    }
    Operation* user = *qubit.user_begin();
    if (user->getBlock() != position_.getBlock()) {
      return nullptr;
    }
    if (first == nullptr || user->isBeforeInBlock(first)) {
      first = user;
    }
  }
  return first;
}

void MovingRotation::addMissingWires() {
  SmallVector<size_t> missing;
  SmallVector<Value> added;
  for (auto [i, qubit] : llvm::enumerate(qubits_)) {
    if (isOutsideLayer(qubit)) {
      missing.push_back(i);
      added.push_back(qubit);
    }
  }
  if (added.empty()) {
    return;
  }
  const size_t numWires = getLayer().getNumQubits();
  LayerOp layer =
      rebuildLayer(getLayer(), BitVector(numWires), added, rewriter_);
  for (auto [i, qubit, argument, out] : llvm::zip_equal(
           missing, added, layer.getBody()->getArguments().drop_front(numWires),
           layer.getQubitsOut().drop_front(numWires))) {
    rewriter_.replaceAllUsesExcept(qubit, out, layer);
    qubits_[i] = argument;
  }
}

template <typename OpTy> void MovingRotation::movePast(OpTy next) {
  // The position of each qubit of U among the qubits of `next`, if any.
  SmallVector<std::optional<size_t>> positions;
  SmallVector<Pauli> letters = llvm::to_vector(next.getLetters());
  bool anticommutes = false;
  for (auto [qubit, letter] : llvm::zip_equal(qubits_, letters_)) {
    OpOperand& use = *qubit.use_begin();
    if (use.getOwner() != next) {
      positions.push_back(std::nullopt);
      continue;
    }
    positions.push_back(use.getOperandNumber());
    anticommutes ^= anticommute(letter, letters[use.getOperandNumber()]);
  }

  if (anticommutes && angleExponent_ == 1) {
    // U†QU = −Q.
    rewriter_.modifyOpInPlace(next,
                              [&] { next.setSign(negate(next.getSign())); });
  } else if (anticommutes) {
    // U†QU = i·s·P·Q. The leading i and the letter products give ±1, because
    // P and Q anticommute. The qubits of U that `next` does not use get the
    // letters of P.
    addMissingWires();
    unsigned phase = 1;
    SmallVector<Value> added;
    for (auto [qubit, letter, position] :
         llvm::zip_equal(qubits_, letters_, positions)) {
      if (position) {
        const auto product = multiply(letter, letters[*position]);
        letters[*position] = product.letter;
        phase += product.phase;
      } else {
        position = letters.size();
        letters.push_back(letter);
        added.push_back(qubit);
      }
    }
    assert(phase % 2 == 0 && "anticommuting products have a real factor");
    const Sign sign = multiply(multiply(next.getSign(), sign_),
                               phase % 4 == 0 ? Sign::Plus : Sign::Minus);
    if (added.empty()) {
      rewriter_.modifyOpInPlace(next, [&] {
        next.setPaulisAttr(getPauliProductAttr(next.getContext(), letters));
        next.setSign(sign);
      });
    } else {
      next = addQubits(next, added, letters, sign, rewriter_);
    }
  }

  for (auto [qubit, position] : llvm::zip_equal(qubits_, positions)) {
    if (position) {
      qubit = next.getQubitsOut()[*position];
    }
  }
  position_ = getPositionAfter(next);
}

void MovingRotation::advance(Operation* next) {
  if (auto rotation = dyn_cast<PPROp>(next)) {
    movePast(rotation);
    return;
  }
  if (auto measurement = dyn_cast<PPMOp>(next)) {
    movePast(measurement);
    return;
  }
  // Go to the start of the layer body. The qubits that the layer does not use
  // get a wire only if a member needs it.
  Block* body = cast<LayerOp>(next).getBody();
  for (Value& qubit : qubits_) {
    OpOperand& use = *qubit.use_begin();
    if (use.getOwner() == next) {
      qubit = body->getArgument(use.getOperandNumber());
    }
  }
  position_ = {body, body->begin()};
}

void MovingRotation::leaveLayer() {
  LayerOp layer = getLayer();
  // The use of each qubit after the layer. Rebuilding the layer changes the
  // values of these uses, but not the uses.
  SmallVector<OpOperand*> uses;
  BitVector idle(layer.getNumQubits());
  for (Value qubit : qubits_) {
    if (isOutsideLayer(qubit)) {
      uses.push_back(&*qubit.use_begin());
      continue;
    }
    const size_t wire = qubit.use_begin()->getOperandNumber();
    uses.push_back(&*layer.getQubitsOut()[wire].use_begin());
    if (isa<BlockArgument>(qubit)) {
      idle.set(wire);
    }
  }
  if (idle.any()) {
    layer = rebuildLayer(layer, idle, /*added=*/{}, rewriter_);
  }
  for (auto [qubit, use] : llvm::zip_equal(qubits_, uses)) {
    qubit = use->get();
  }
  position_ = getPositionAfter(layer);
}

PPROp MovingRotation::moveFreely() {
  while (!isIdentity()) {
    Block* block = position_.getBlock();
    Operation* next = findFirstUser();
    if (isa_and_nonnull<YieldOp>(next)) {
      leaveLayer();
    } else if (next != nullptr && canMovePast(next, block)) {
      advance(next);
    } else if (!getLayer() && llvm::all_of(qubits_, [&](Value qubit) {
                 return endsQubit(qubit, block);
               })) {
      return nullptr;
    } else {
      return insert();
    }
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Absorption
//===----------------------------------------------------------------------===//

/// Returns true if @p rotation is a Pauli or Clifford rotation directly in the
/// body of a `func.func` or of a `pbc.layer` there.
static bool isSupported(PPROp rotation) {
  return rotation.isClifford() && getFunctionLevelOp(rotation) != nullptr;
}

FailureOr<PPROp> mlir::pbc::advanceCliffordRotation(PPROp rotation,
                                                    RewriterBase& rewriter) {
  if (!isSupported(rotation)) {
    return failure();
  }
  if (llvm::is_contained(rotation.getLetters(), Pauli::I)) {
    MovingRotation moving(rotation, rewriter);
    return moving.isIdentity() ? PPROp() : moving.insert();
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
    MovingRotation moving(rotation, rewriter);
    moving.leaveLayer();
    return moving.insert();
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
  MovingRotation moving(rotation, rewriter);
  moving.advance(next);
  PPROp moved = moving.insert();
  // The dependents follow the rotation, or the layer that it entered.
  Operation* last = block->findAncestorOpInBlock(*moved);
  for (Operation* dependent : dependents) {
    rewriter.moveOpAfter(dependent, last);
    last = dependent;
  }
  return moved;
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

LogicalResult mlir::pbc::absorbCliffordRotation(PPROp rotation,
                                                RewriterBase& rewriter) {
  if (!isSupported(rotation)) {
    emitUnsupportedRotation(rotation);
    return failure();
  }
  while (rotation) {
    // The step also moves dependents, and fails without a change if an
    // operation blocks the rotation. moveFreely then does the steps without
    // dependents, and does not create the rotation again for each of them.
    auto next = advanceCliffordRotation(rotation, rewriter);
    if (failed(next)) {
      emitBlockedRotation(rotation);
      return failure();
    }
    rotation = *next ? MovingRotation(*next, rewriter).moveFreely() : PPROp();
  }
  return success();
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

LogicalResult mlir::pbc::absorbCliffordRotations(ArrayRef<PPROp> seeds,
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

void mlir::pbc::populateAbsorbCliffordRotationPatterns(
    RewritePatternSet& patterns) {
  patterns.add<AbsorbCliffordRotation>(patterns.getContext());
}

bool mlir::pbc::reachesQubitEnd(Value qubit) {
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
    : pbc::impl::AbsorbCliffordRotationsBase<AbsorbCliffordRotations> {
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
      if (getFunctionLevelOp(rotation) == nullptr) {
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
