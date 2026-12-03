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

#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir::pbc {

/// Checks that the rotations of @p func can be put in a new order.
///
/// Let `S` be the operations from the first to the last `pbc.ppr` directly in
/// the body. `reorderRotations` places every other operation of `S` either
/// after all rotations or before them, each group in its old order. An
/// operation goes after the rotations if it uses a value of a rotation or of
/// an operation that goes after them, also in a nested region, or if it has
/// memory effects and follows an operation with memory effects that goes
/// after them. The operations with memory effects therefore keep their order.
///
/// The check fails if a rotation uses a value of an operation that goes after
/// the rotations. Examples are a rotation that depends on another rotation
/// through a register (`pbc.ppr`, `qtensor.insert`, `qtensor.extract`,
/// `pbc.ppr`) and a rotation on a qubit that `qco.alloc` provides after a
/// `qco.sink` of another rotation qubit.
///
/// \returns Failure if the body has more than one block or contains a
///          `pbc.layer`, or if the condition fails, with an error on the
///          dependent rotation. The IR does not change.
[[nodiscard]] LogicalResult checkReorderable(func::FuncOp func);

/// Executes the rotations directly in the body of @p func in @p order.
///
/// @p order must list every `pbc.ppr` directly in the body once, and it must
/// keep the relative order of every two rotations that anticommute. Exchanges
/// of commuting rotations reach every such order, so the result applies the
/// same unitary, including global phase.
///
/// The rotations on one qubit form a chain of SSA values. In the new order,
/// the first rotation of a chain takes the value that entered the chain, each
/// later one the previous result, and the user that ended the chain the last
/// result. The other operations between the first and the last rotation move
/// before or after all rotations, as `checkReorderable` describes. The
/// rotations are then contiguous in block order. A qubit whose last rotation
/// was early in the old order can therefore live longer. The cost is that of
/// `computeRotationLayering`.
///
/// \returns Failure with a diagnostic, and without a change, if @p order is
///          not a permutation of the rotations, if it exchanges two rotations
///          that anticommute (an error on the later one in the old order),
///          if `checkReorderable` fails, or if `computeRotationLayering`
///          fails.
[[nodiscard]] LogicalResult reorderRotations(func::FuncOp func,
                                             ArrayRef<PPROp> order,
                                             RewriterBase& rewriter);

/// Wraps @p members in a new `pbc.layer` at their position.
///
/// @p members must not be empty, and each member must directly follow the
/// previous one in block order, as `reorderRotations` leaves the rotations of
/// one layer. The layer acts on the qubits that enter the members, in order of
/// first use, and its results replace the uses of the last member results
/// outside the members. The members must commute in pairs; the function does
/// not check this (see `pbc::verifyLayers`).
///
/// \returns The layer, or failure with a diagnostic, and without a change, if
///          the members are not contiguous or one of them is a Clifford
///          rotation.
[[nodiscard]] FailureOr<LayerOp> groupLayer(ArrayRef<PPROp> members,
                                            RewriterBase& rewriter);

/// Replaces @p layer with its members.
///
/// \returns The members, in body order. They are contiguous in block order.
SmallVector<PPROp> inlineLayer(LayerOp layer, RewriterBase& rewriter);

/// Replaces every `pbc.layer` under @p root with its members.
///
/// \returns True if @p root contained a layer.
bool inlineLayers(Operation* root, RewriterBase& rewriter);

/// Applies @p transform to a copy of @p func and moves the result into
/// @p func if @p transform succeeds.
///
/// Passes whose steps can fail after a partial rewrite use this to change a
/// function only on success, at the cost of one copy. A declaration or a
/// function without `pbc.ppr` and `pbc.layer` stays unchanged, and
/// @p transform does not run.
///
/// \returns The result of @p transform, which reports its own diagnostics.
[[nodiscard]] LogicalResult
transformRotationsOnCopy(func::FuncOp func,
                         function_ref<LogicalResult(func::FuncOp)> transform);

/// Replaces @p layer with consecutive layers, one for each part.
///
/// Member `i` of @p layer, in body order, goes to part `partOf[i]`. The new
/// layers follow in part order, and each keeps the body order of its members.
/// A part without members has no layer. Any split is valid, because the
/// members commute.
///
/// \returns The new layers, or failure with a diagnostic, and without a
///          change, if @p partOf does not have one entry for each member.
[[nodiscard]] FailureOr<SmallVector<LayerOp>>
splitLayer(LayerOp layer, ArrayRef<unsigned> partOf, RewriterBase& rewriter);

} // namespace mlir::pbc
