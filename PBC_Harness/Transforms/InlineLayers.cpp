/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "IR/PBCDialect.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/Passes.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"

namespace mlir::pbc {
#define GEN_PASS_DEF_INLINELAYERS
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

namespace {

struct InlineLayers final : pbc::impl::InlineLayersBase<InlineLayers> {
  using InlineLayersBase::InlineLayersBase;

protected:
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    if (!inlineLayers(getOperation(), rewriter)) {
      markAllAnalysesPreserved();
    }
  }
};

} // namespace
