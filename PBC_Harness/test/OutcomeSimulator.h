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

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <map>
#include <optional>

namespace mlir::pbc::test {

/// Probability of each combination of the `i1` results of `@main`.
///
/// Bit `i` of a key is result `i`.
using Distribution = std::map<uint64_t, double>;

/// Returns the distribution of the results of `@main` in @p moduleOp.
///
/// The oracle simulates a state vector. Each `pbc.ppm` splits a branch into
/// one branch for each outcome, and each `qco.reset` into the branches of the
/// Kraus operators `|0⟩⟨0|` and `|0⟩⟨1|`, which record no outcome. It applies
/// a Pauli product directly as `P|x⟩ = i^{#Y}·(−1)^{|x ∧ z|}·|x ⊕ f⟩`, where
/// `f` marks the letters X and Y and `z` the letters Y and Z. It is
/// independent of the unitary matrices of the dialect and of the Pauli
/// algebra of the passes.
///
/// Supported operations: `qco.alloc`, `qco.sink`, `qco.reset`, `qtensor`
/// alloc, extract, insert, and dealloc at constant indices, `arith.constant`,
/// `qco.gphase`, `pbc.ppr`, `pbc.layer`, `pbc.ppm`, and `func.return` of
/// measurement outcomes, in a function without arguments with at most five
/// qubits.
///
/// \returns The distribution, or std::nullopt after a test failure if
///          `@main` is missing or not supported.
[[nodiscard]] std::optional<Distribution> simulateOutcomes(ModuleOp moduleOp);

/// Expects that the two distributions agree within 10⁻¹² for every outcome.
void expectSameDistribution(const Distribution& expected,
                            const Distribution& actual);

} // namespace mlir::pbc::test
