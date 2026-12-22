# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(pbc_test_target pbc-harness-unittests)
add_executable(
  ${pbc_test_target}
  OutcomeSimulator.cpp
  PBCTestSupport.cpp
  test_pbc_circuit_json.cpp
  test_pbc_clifford_absorption.cpp
  test_pbc_ir.cpp
  test_pbc_layer_reduction.cpp
  test_pbc_layers.cpp
  test_pbc_mcr_merge.cpp
  test_pbc_mcr_rewrites.cpp
  test_pbc_mcr_sweep.cpp
  test_pbc_normal_form.cpp
  test_pbc_to_qco.cpp
  test_qco_to_pbc.cpp)
target_link_libraries(
  ${pbc_test_target}
  PRIVATE
    PBCHarnessAnalysis
    PBCHarnessDialect
    PBCHarnessExport
    PBCHarnessPBCToQCO
    PBCHarnessQCOToPBC
    PBCHarnessTransforms
    GTest::gtest_main
    MLIRArithDialect
    MLIRCBitDialect
    MLIRDialectUtils
    MLIRExactUnitaryTest
    MLIRFuncDialect
    MLIRMQTTransforms
    MLIRParser
    MLIRPass
    MLIRQCOUtils
    MLIRQTensorDialect
    MLIRSCFDialect
    MLIRSupportMQT
    MLIRTransformUtils)
mqt_mlir_configure_unittest_target(${pbc_test_target} REQUIRES_EH)

add_test(
  NAME ${pbc_test_target}
  COMMAND ${pbc_test_target} --gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/${pbc_test_target}.xml)
set_tests_properties(${pbc_test_target} PROPERTIES LABELS pbc-harness)
