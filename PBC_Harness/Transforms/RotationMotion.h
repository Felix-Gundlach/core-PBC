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
/// With @p layersAsRotations, a `pbc.layer` counts as one rotation on its
/// qubits. The check then rejects every function whose inlined form it
/// rejects, so a caller can check a function before it inlines the layers.
///
/// \returns Failure if the body has more than one block, if it contains a
///          `pbc.layer` and @p layersAsRotations is false, or if the
///          condition fails, with an error on the dependent rotation. The IR
///          does not change.
[[nodiscard]] LogicalResult checkReorderable(func::FuncOp func,
                                             bool layersAsRotations = false);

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
/// was early in the old order can therefore live longer.
///
/// If the fixed-point layers of `computeRotationLayering` never decrease along
/// @p order, as in the order that `regroupLayers` uses, the cost is that of
/// `computeRotationLayering`. For any other order, the function also compares
/// the rotations in pairs, which costs at most `O(Σ_w m_w² · W/64)`, with `m_w`
/// and `W` as in `computeRotationLayering`.
///
/// \returns Failure with a diagnostic, and without a change, if @p order is
///          not a permutation of the rotations, if it exchanges two rotations
///          that anticommute (an error on the later one in the old order),
///          if `checkReorderable` fails, or if `computeRotationLayering`
///          fails.
[[nodiscard]] LogicalResult reorderRotations(func::FuncOp func,
                                             ArrayRef<PPROp> order,
                                             RewriterBase& rewriter);

/// Puts the contiguous rotations @p rotations into the order @p order.
///
/// @p rotations lists rotations that are contiguous in block order, in that
/// order, and @p order is a permutation of them that keeps the relative order
/// of every two rotations that anticommute. The function does not check
/// these conditions. It rewires the chains of SSA values on each qubit as
/// `reorderRotations` does, and moves the rotations in @p order to the place
/// of @p rotations, so they stay contiguous. The result applies the same
/// unitary, including global phase.
void permuteRotations(ArrayRef<PPROp> rotations, ArrayRef<PPROp> order,
                      RewriterBase& rewriter);

} // namespace mlir::pbc
