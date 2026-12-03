# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name PBCTransforms)
add_public_tablegen_target(PBCHarnessTransformsIncGen)

add_library(PBCHarnessTransforms STATIC AbsorbCliffordRotations.cpp)
add_dependencies(PBCHarnessTransforms PBCHarnessTransformsIncGen)
target_link_libraries(
  PBCHarnessTransforms
  PUBLIC MLIRPass
  PRIVATE
    PBCHarnessDialect
    MLIRDialectUtils
    MLIRFuncDialect
    MLIRQCOUtils
    MLIRQTensorDialect
    MLIRSideEffectInterfaces
    MLIRTransformUtils)
mqt_mlir_target_use_project_options(PBCHarnessTransforms)
