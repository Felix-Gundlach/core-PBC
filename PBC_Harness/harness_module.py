# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- the harness scripts are no package; run them with python -m

"""Import the Python module ``_pbc_harness`` of the PBC harness from a build directory.

The module is a build product of the target ``pbc-harness-python`` (see
``PBC_Harness/LOCAL_BUILD.md``), not an installed package. The scripts of the
harness import it from the build directory of the ``release`` preset or from
the directory that their option ``--module-dir`` names.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

# The build directory of the module _pbc_harness in the release preset.
DEFAULT_MODULE_DIR = Path(__file__).resolve().parents[1] / "build" / "release" / "PBC_Harness" / "Python"


def import_harness(module_dir: Path = DEFAULT_MODULE_DIR) -> ModuleType:
    """Import ``_pbc_harness`` from a build directory.

    The function puts ``module_dir`` at the start of ``sys.path``, so the module
    of that directory takes precedence over any other module of the same name.

    Args:
        module_dir: The directory that contains the built module.

    Returns:
        The module.

    Raises:
        ImportError: If the module cannot be imported, for example because it
            is not built or was built for another Python. The message names
            the directory and the build target.
    """
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    try:
        return importlib.import_module("_pbc_harness")
    except ImportError as error:
        msg = (
            f"Cannot import _pbc_harness from {module_dir}: {error}\n"
            "Build the target pbc-harness-python; see PBC_Harness/LOCAL_BUILD.md."
        )
        raise ImportError(msg) from error
