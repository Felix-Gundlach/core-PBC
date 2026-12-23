/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file LayerEditing.h
/// Declares the changes of the `pbc.layer` operations of a function and of a
/// layering that a pass keeps outside the IR.
///
/// Between passes, the `pbc.layer` operations of a function hold its layers. A
/// layer optimization reads them into a `RotationLayering`, inlines them before
/// its first change (`inlineLayers`), works on rotations that lie directly in
/// the function body, and writes the layers back at its end (`writeLayers`).
/// `RotationLayering` describes the two states of the layering, with the layers
/// in the IR and inlined. Every function here that takes a layering and changes
/// the rotations also updates the layering.

#pragma once

#include "Analysis/Layering.h"
#include "Analysis/PauliString.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>

namespace mlir::pbc {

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

/// Replaces @p layer with a layer that has the same members, without the wires
/// @p removed and with a new wire for each value of @p added.
///
/// The new layer keeps the wires of @p layer that are not in @p removed, with
/// their operands, in their order, and then has one wire for each value of
/// @p added, in order. A removed wire must pass its block argument directly to
/// `pbc.yield`, so its result is replaced with its operand. The body moves
/// without a copy, so the members keep their handles.
///
/// \param removed One bit for each wire of @p layer.
/// \param added The operands of the new wires.
/// \returns The new layer. Its results replace those of the kept wires.
LayerOp rebuildLayer(LayerOp layer, const BitVector& removed, ValueRange added,
                     RewriterBase& rewriter);

/// Removes the layers of @p func that have no members, and from the other
/// layers the wires on which no member acts.
///
/// Such a wire passes its block argument directly to `pbc.yield`. Afterwards,
/// each layer acts on the qubits of its members, as the layers of `groupLayer`
/// do. Merges that remove members and Clifford absorption can leave empty
/// layers and such wires. The members keep their handles; other layers whose
/// wires change are replaced (`rebuildLayer`).
void pruneLayers(func::FuncOp func, RewriterBase& rewriter);

/// Prunes only @p layers, as `pruneLayers` does for all layers of a function.
///
/// The handles in @p layers are not valid afterwards, because the function can
/// remove or replace each of these layers. All other layers keep their
/// operations.
void pruneLayers(ArrayRef<LayerOp> layers, RewriterBase& rewriter);

/// Replaces the layers of @p func with the fixed-point layering of its
/// rotations, as `pbc-group-layers` does.
///
/// If the `pbc.layer` operations of @p func already hold the fixed point of
/// `computeRotationLayering`, the function changes nothing. This is the case
/// if every rotation is a member of a layer, no operation lies between two
/// layers, no layer is empty, and the layer of each rotation in block order is
/// its fixed-point layer. Otherwise it inlines the layers, reorders the
/// rotations by layer, keeping program order within a layer
/// (`reorderRotations`), and wraps each layer in a `pbc.layer` (`groupLayer`).
/// The result passes `verifyLayers` and `verifyLayeredNormalForm` if @p func
/// is in PBC normal form, and it keeps the unitary, including global phase.
///
/// The cost is that of two `computeRotationLayering` calls.
///
/// \returns True if the function changed the IR. Failure with a diagnostic,
///          and without a change, if `computeRotationLayering` fails, if a
///          rotation is a Pauli or Clifford rotation, or if the function fails
///          the condition of `checkReorderable` with each layer counted as a
///          rotation on its qubits. This rejects every function whose
///          inlined form `checkReorderable` rejects. For a function in
///          layered normal form, and for a flat function in PBC normal form
///          that passes `checkReorderable`, the function cannot fail.
[[nodiscard]] FailureOr<bool> regroupLayers(func::FuncOp func,
                                            RewriterBase& rewriter);

/// Brings @p func into layered normal form (`verifyLayeredNormalForm`), the
/// input of the passes that work on layers.
///
/// A function with a `pbc.layer` directly in its body must be in layered
/// normal form and does not change. A function without one must be in PBC
/// normal form and pass `checkReorderable`; the function then groups it with
/// `regroupLayers`. A declaration does not change.
///
/// \returns True if the function grouped the rotations. Failure with a
///          diagnostic, and without a change, for other input, for example
///          for layers with an operation between them.
[[nodiscard]] FailureOr<bool> ensureLayeredNormalForm(func::FuncOp func,
                                                      RewriterBase& rewriter);

/// Replaces the layers of the IR that @p layering describes with their members.
///
/// Afterwards, the layering is inlined (see `RotationLayering`). The rotations
/// keep their handles, and all indices and layer numbers stay valid. An inlined
/// layering does not change, so a function can call this before its first
/// change without a check.
///
/// \param layering The layering of a function whose `pbc.layer` operations
///                 directly follow each other, or an inlined layering.
/// \param rewriter The rewriter that makes and reports every change.
void inlineLayers(RotationLayering& layering, RewriterBase& rewriter);

/// Wraps each layer of the inlined layering @p layering in a `pbc.layer`.
///
/// Afterwards, `layerOps` holds the new operations. Each acts on the qubits of
/// its members only and has their fused location (`groupLayer`). A layering
/// whose layers are in the IR does not change.
///
/// The function does not check that the members of a layer commute (see
/// `pbc::verifyLayers`).
///
/// \returns Failure with a diagnostic, and with the layering still inlined, if
///          a layer has no members, if a member is a Clifford rotation, or if
///          the members do not directly follow each other in the IR. Each of
///          these means that the layering does not describe the function.
[[nodiscard]] LogicalResult writeLayers(RotationLayering& layering,
                                        RewriterBase& rewriter);

/// Removes the layers without members from the inlined layering @p layering and
/// numbers the other layers again.
///
/// The IR does not change. The cost is linear in the number of layers, plus the
/// number of rotations if a layer is empty.
void dropEmptyLayers(RotationLayering& layering);

/// Moves the rotations of @p layering into their fixed-point layers and updates
/// the layering.
///
/// The fixed point comes from the products of the layering
/// (`computeFixedPointLayers`). If the layering is already the fixed point, the
/// function changes neither the IR nor the layering. A layering with an empty
/// layer is not. Otherwise the function inlines the layers and moves the
/// rotations into layer order, keeping their order within a layer
/// (`permuteRotations`). The layering is then inlined. The result applies the
/// same unitary, including global phase.
///
/// The function does not check its input and cannot fail: no other operation
/// lies between the rotations of a layering, so every order that keeps the
/// anticommuting pairs in order is possible.
///
/// \param layering A layering in one of the two states of `RotationLayering`.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns True if the layering was not the fixed point.
bool regroupLayers(RotationLayering& layering, RewriterBase& rewriter);

/// Moves the rotations of the flat function @p func into their fixed-point
/// layers and returns these layers as an inlined layering.
///
/// The function must be in PBC normal form (`verifyNormalForm`) and pass
/// `checkReorderable`. Operations between the rotations move before or after
/// all rotations (`reorderRotations`), so the rotations are then contiguous.
/// The result applies the same unitary, including global phase.
///
/// \param func A function with a body and without a `pbc.layer`.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns The layering, or failure with a diagnostic, and without a change,
///          for other input.
[[nodiscard]] FailureOr<RotationLayering>
reorderIntoFixedPointLayers(func::FuncOp func, RewriterBase& rewriter);

/// A Clifford rotation that a rewrite put between the rotations of an inlined
/// layering, and that is not in the layering.
struct PendingClifford {
  /// The Clifford rotation, directly in the function body.
  PPROp rotation;
  /// Its Pauli product over the wires of the layering, without its sign.
  PauliString product;
  /// The number of rotations of the layering before it, which is the index of
  /// the first rotation after it.
  size_t index;
};

/// Absorbs the Clifford rotations @p cliffords and updates @p layering.
///
/// Call this after a rewrite that created rotations, also without a Clifford
/// rotation: the function reads the handles of all rotations from @p func.
/// Absorption (`absorbCliffordRotations`) conjugates the rotations after a
/// Clifford rotation. It keeps their number, their order, and their layers,
/// because all members of a layer are conjugated by the same rotations.
///
/// The cost is that of the absorption, plus a traversal of the function body.
///
/// \param func The function of the layering.
/// \param layering An inlined layering. All its fields must describe the
///                 function without @p cliffords, except `rotations`, which can
///                 have handles of erased rotations.
/// \param cliffords The Clifford rotations of the function, in program order.
///                  Each must commute with the later members of its layer if it
///                  lies between two members.
/// \param rewriter The rewriter that makes and reports every change.
/// \returns Failure, after a partial rewrite and with a diagnostic, if a
///          Clifford rotation cannot be absorbed. The layering is then not
///          valid, and the Clifford rotation stays in the function.
[[nodiscard]] LogicalResult
absorbPendingCliffords(func::FuncOp func, RotationLayering& layering,
                       ArrayRef<PendingClifford> cliffords,
                       RewriterBase& rewriter);

/// Applies @p transform to a copy of @p func and moves the result into
/// @p func if @p transform succeeds and keeps the copy.
///
/// Passes whose steps can fail after a partial rewrite use this to change a
/// function only on success, at the cost of one copy. A transform can also
/// try an optimization on the copy and discard it without an error, for
/// example the padding trials of `pbc-mcr-sweep`. A declaration or a function
/// without `pbc.ppr` and `pbc.layer` stays unchanged, and @p transform does
/// not run.
///
/// \param transform Changes the copy. It returns true to move the copy into
///                  @p func, false to discard it, or failure, which also
///                  discards it.
/// \returns True if the copy replaced the body of @p func, false if @p func
///          did not change, or failure if @p transform failed. The transform
///          reports its own diagnostics.
[[nodiscard]] FailureOr<bool>
transformRotationsOnCopy(func::FuncOp func,
                         function_ref<FailureOr<bool>(func::FuncOp)> transform);

} // namespace mlir::pbc
