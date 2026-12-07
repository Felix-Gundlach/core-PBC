# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- tests of standalone scripts, not part of a package

"""Make the scripts in ``PBC_Harness`` importable in its tests.

The scripts are importable by their file names, such as ``pbc_to_qiskit``. The
verification scripts import the scripts as ``PBC_Harness.<name>``, as
``python -m`` from the repository root does, so the repository root is on the
path too.
"""

from __future__ import annotations

import sys
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HARNESS_DIR), str(HARNESS_DIR.parent)]
