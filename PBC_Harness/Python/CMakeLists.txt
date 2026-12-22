# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# The Python module _pbc_harness, for PBC_Harness/Verification. Enable with
# -DMQT_BUILD_PBC_HARNESS_PYTHON=ON. The module stays in this build directory.

# A shared library can contain only position-independent code, and the module links the static
# MLIR libraries of this build.
if(NOT CMAKE_POSITION_INDEPENDENT_CODE)
  message(
    FATAL_ERROR
      "MQT_BUILD_PBC_HARNESS_PYTHON needs -DCMAKE_POSITION_INDEPENDENT_CODE=ON, because the module "
      "links the static MLIR libraries of this build")
endif()

# Find Python and nanobind as cmake/ExternalDependencies.cmake does, unless the MQT Core bindings
# already did. Set Python_EXECUTABLE to the interpreter that imports the module.
if(NOT BUILD_MQT_CORE_BINDINGS)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
endif()

# NOSTRIP keeps the symbols, which nanobind removes from release modules, so that profilers can name
# the functions of the harness.
nanobind_add_module(pbc-harness-python NB_STATIC NOSTRIP module.cpp)
set_target_properties(pbc-harness-python PROPERTIES OUTPUT_NAME _pbc_harness)
target_link_libraries(pbc-harness-python PRIVATE PBCHarnessRuntime MQT::ProjectOptions)

# Hide the symbols of the static libraries, as the MQT Core bindings do, so that the module can
# share a process with mqt.core._core without merging their LLVM globals.
if(UNIX AND NOT APPLE)
  target_link_options(pbc-harness-python PRIVATE "LINKER:--exclude-libs,ALL")
endif()
