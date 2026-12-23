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

#include "Analysis/PauliString.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <map>

namespace mlir::pbc {

/// Returns the operation directly in the body of a `func.func` that is @p op or
/// the `pbc.layer` whose body directly contains @p op.
///
/// The PBC transformations support rotations only in these two places.
///
/// \returns The operation, or null if @p op is neither directly in the body of
///          a `func.func` nor directly in the body of a `pbc.layer` there.
[[nodiscard]] Operation* getFunctionLevelOp(Operation* op);

/// The layers of the rotations of one function.
///
/// A layering gives each rotation a layer number. Rotations in one layer
/// commute in pairs, and of two rotations that anticommute, the earlier one
/// has the smaller layer number. Executing the layers in order is then a valid
/// order of the rotations. This is the partition of Litinski's "A Game of
/// Surface Codes" (arXiv:1808.02892, Sec. 1).
///
/// `computeRotationLayering` computes one of two layerings (`LayeringKind`):
/// the fixed point of Litinski's greedy algorithm, or the layers that the
/// `pbc.layer` operations of the function hold. `rotations`, `products`, and
/// `numWires` do not depend on the kind. The fixed point also has the naive
/// partition and the rotations on each wire, and the explicit layering has the
/// layer operations.
///
/// The layer optimizations keep one layering in the form of the explicit one
/// while they change the function: `rotations` lists the rotations in program
/// order, `layerOf` never decreases, and each layer is a run of consecutive
/// indices, so program order and layer order are the same. `layerOps` tells
/// where these layers are:
///
/// - If it is not empty, the IR holds the layers, one operation for each.
/// - If it is empty, the layering is _inlined_: the rotations are directly in
///   the function body, in the order of `rotations`, without another operation
///   between them. Only the layering knows the layers.
///
/// A layering without layers is in both states.
///
/// Layer numbers count from 0. Rotation indices refer to `rotations`.
struct RotationLayering {
  /// The rotations in program order: the rotations directly in the function
  /// body in block order, with the members of each `pbc.layer` in body order
  /// at the position of the layer.
  SmallVector<PPROp> rotations;
  /// The Pauli product of each rotation over the wires of `WireNumbering`,
  /// without its sign. Every product has `numWires` wires.
  SmallVector<PauliString> products;
  /// For each wire, the rotations with a letter other than I on it, in
  /// ascending order. Empty for the explicit layering.
  SmallVector<SmallVector<unsigned>> rotationsOnWire;
  /// The layer of each rotation in Litinski's naive partition of the current
  /// order. A rotation joins the current layer if it commutes with every
  /// rotation in it, and otherwise starts a new layer. Empty for the explicit
  /// layering.
  SmallVector<unsigned> naiveLayerOf;
  /// The layer of each rotation. At the fixed point of Litinski's greedy
  /// algorithm, this is the number of rotations in the longest chain of
  /// anticommuting rotations that ends at the rotation, minus one. In the
  /// explicit layering, it is the index of the `pbc.layer` of the rotation in
  /// block order.
  SmallVector<unsigned> layerOf;
  /// The rotations of each layer, in program order. An explicit layer without
  /// members is empty.
  SmallVector<SmallVector<unsigned>> layers;
  /// The `pbc.layer` operation of each explicit layer, in block order. Empty
  /// for the fixed point and for an inlined layering.
  SmallVector<LayerOp> layerOps;
  /// The number of naive layers. 0 for the explicit layering.
  unsigned numNaiveLayers = 0;
  /// The number of wires. A layer optimization keeps the wire numbers that it
  /// starts with, so wires on which no rotation acts any more also count.
  unsigned numWires = 0;
};

/// The layering that `computeRotationLayering` computes.
enum class LayeringKind : uint8_t {
  /// The fixed point of Litinski's greedy algorithm, which has the fewest
  /// layers of any layering of the rotations.
  FixedPoint,
  /// The layers that the `pbc.layer` operations of the function hold.
  Explicit,
};

/// Computes a layering of the rotations of @p func.
///
/// With `LayeringKind::FixedPoint`, the layering is the fixed point of
/// Litinski's greedy algorithm. It has the fewest layers of any layering of
/// the given rotations, and it depends only on which pairs anticommute and on
/// their order, not on the order of commuting rotations. One pass in program
/// order computes it: the layer of a rotation is one more than the largest
/// layer of an earlier rotation that anticommutes with it, or 0 if there is
/// none. The same pass computes the naive partition of the current order.
///
/// With `LayeringKind::Explicit`, every rotation must be a member of a
/// `pbc.layer`. The layers are the `pbc.layer` operations in block order,
/// each with its members in body order, and `layerOps` holds the operations.
/// The function does not check that the members commute; the result is a
/// valid layering if the layers pass `pbc::verifyLayers`, as in layered
/// normal form (`pbc::verifyLayeredNormalForm`). The layer optimizations read
/// the layers of their input in this way.
///
/// Every `pbc.ppr` counts, whatever its angle exponent. Measurements and other
/// operations do not constrain the layering. The layering is therefore a valid
/// execution order only if no measurement precedes a rotation on its qubits,
/// as in PBC normal form (`pbc::verifyNormalForm`).
///
/// The explicit layering reads each operation of the body once, so its cost
/// grows linearly with the size of the function. The fixed point also compares
/// rotations in pairs. For each rotation, it tests the current naive layer and
/// then the layers from the last one down, each until a member anticommutes
/// with the rotation. About half of the pairs of dense products anticommute, so
/// such products need only a few tests for each rotation. The cost is at most
/// `O(Σ_w m_w² · W/64)`, where `m_w` is the number of rotations with a letter
/// other than I on wire `w` and `W` is the number of wires. Programs with many
/// commuting rotations reach this bound.
///
/// \returns The layering, which is empty for a declaration. Fails with a
///          diagnostic if the body has more than one block, if a rotation is
///          in a region other than the body or a `pbc.layer` in the body, if
///          a wire cannot be tracked (see `WireNumbering`), or, for the
///          explicit layering, if a rotation is not a member of a
///          `pbc.layer`.
[[nodiscard]] FailureOr<RotationLayering>
computeRotationLayering(func::FuncOp func,
                        LayeringKind kind = LayeringKind::FixedPoint);

/// Computes the fixed-point layers of @p layering from its products.
///
/// The function reads `rotations`, `products`, and `numWires`, which it keeps
/// in their order, and replaces all other fields with those of the fixed point
/// of `computeRotationLayering`. It does not read the IR and clears `layerOps`.
/// Only `products` decide the layers; of `rotations`, only the number counts.
/// The cost is that of the fixed point in `computeRotationLayering` without the
/// traversal of the function.
///
/// \param layering A layering with one product for each rotation, each with
///                 `numWires` wires.
void computeFixedPointLayers(RotationLayering& layering);

/// Returns the groups of rotations that share a layer and an axis.
///
/// Two rotations have the same axis if they have equal letters on equal
/// wires, ignoring the letter I, their signs, and their angles. Rotations of
/// one group can be combined into one rotation by the sum of their angles,
/// because every rotation between them in program order is in the same layer
/// and commutes with the axis. At the fixed point, two rotations with the same
/// axis share a layer exactly when no rotation between them anticommutes with
/// the axis, so the groups are all groups that TMerge can merge. In the
/// explicit layering, the groups are those within one `pbc.layer`.
///
/// \returns The groups of at least two rotations, ordered by layer and then by
///          their first rotation. Each group lists its rotations in program
///          order.
[[nodiscard]] SmallVector<SmallVector<unsigned>>
findMergeGroups(const RotationLayering& layering);

/// Resource counts of the rotations of one function.
struct LayerSummary {
  /// The number of rotations for each angle exponent `k`. For a Clifford+T
  /// program in normal form, the count for `k = 3` is the T count.
  std::map<uint64_t, size_t> rotationsPerExponent;
  /// The number of layers in Litinski's naive partition of the current order.
  size_t numNaiveLayers = 0;
  /// The number of fixed-point layers. For a Clifford+T program in normal
  /// form, this is the T depth.
  size_t numLayers = 0;
  /// The number of rotations in each fixed-point layer.
  SmallVector<size_t> rotationsPerLayer;
  /// The number of `pbc.layer` operations. A schedule that splits layers can
  /// have more of them than `numLayers`.
  size_t numLayerOps = 0;

  /// Returns the total number of rotations.
  [[nodiscard]] size_t getNumRotations() const;

  /// Prints the counts, one per line.
  void print(raw_ostream& os) const;
};

/// Computes the resource counts of @p func, with or without `pbc.layer`.
///
/// The layer counts come from `computeRotationLayering`, so they describe the
/// rotations and not the `pbc.layer` operations.
///
/// \returns The counts, or failure under the conditions of
///          `computeRotationLayering`.
[[nodiscard]] FailureOr<LayerSummary> summarizeLayers(func::FuncOp func);

/// Checks that every `pbc.layer` under @p root is a valid layer: its members
/// are non-Clifford rotations (`k ≥ 3`) that commute in pairs.
///
/// The `pbc.layer` verifier checks only the structure of the body. It allows
/// Clifford members, because Clifford absorption moves Clifford rotations
/// through the body in several rewrites. It does not check commutation,
/// because this check costs `O(m² · w/64)` for `m` members on `w` qubits.
///
/// \returns Failure with an error on the first Clifford member of a layer, or
///          on the later member of the first anticommuting pair, with a note
///          at the earlier member.
[[nodiscard]] LogicalResult verifyLayers(Operation* root);

} // namespace mlir::pbc
