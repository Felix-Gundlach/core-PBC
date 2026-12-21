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

add_library(
  PBCHarnessTransforms
  STATIC
    AbsorbCliffordRotations.cpp
    GroupLayers.cpp
    InlineLayers.cpp
    MCRMerge.cpp
    MCRSweep.cpp
    MultiProductCommutation.cpp
    ReduceLayers.cpp
    RotationMotion.cpp)
add_dependencies(PBCHarnessTransforms PBCHarnessTransformsIncGen)
target_link_libraries(
  PBCHarnessTransforms
  PUBLIC MLIRPass
  PRIVATE
    PBCHarnessAnalysis
    PBCHarnessDialect
    MLIRArithDialect
    MLIRDialectUtils
    MLIRFuncDialect
    MLIRMQTUtils
    MLIRQCOUtils
    MLIRQTensorDialect
    MLIRSideEffectInterfaces)
mqt_mlir_target_use_project_options(PBCHarnessTransforms)
