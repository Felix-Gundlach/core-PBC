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

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h" // IWYU pragma: keep

#include <memory>

namespace mlir::pbc {
#define GEN_PASS_DECL_PBCTOQCO
#define GEN_PASS_REGISTRATION
#include "Conversion/PBCToQCO.h.inc" // IWYU pragma: export
} // namespace mlir::pbc
