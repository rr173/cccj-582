#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Stdlib-only runner for tests/test_acceptance.py.

Pytest is unavailable in some delivery environments; this harness
discovers the same ``test_*`` functions, supplies a ``tmp_path`` object
with the small ``path / name`` interface the tests use, and reports any
failures with a non-zero exit code.
"""

from __future__ import annotations

import inspect
import os
import pathlib
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import tests.test_acceptance as test_module  # noqa: E402


class _TmpPath:
    """Minimal tmp_path stand-in supporting the / operator used by tests."""

    def __init__(self, path: str):
        self._path = pathlib.Path(path)

    def __truediv__(self, name: str) -> str:
        return str(self._path / name)

    def __str__(self) -> str:
        return str(self._path)


def main() -> int:
    functions = [
        (name, obj)
        for name, obj in inspect.getmembers(test_module, inspect.isfunction)
        if name.startswith("test_") and obj.__module__ == test_module.__name__
    ]
    failures = []
    for name, func in sorted(functions):
        params = inspect.signature(func).parameters
        work = tempfile.mkdtemp(prefix=f"{name}-")
        kwargs = {"tmp_path": _TmpPath(work)} if "tmp_path" in params else {}
        try:
            func(**kwargs)
        except Exception:  # noqa: BLE001 - report every test failure
            failures.append((name, traceback.format_exc()))
            print(f"FAIL {name}")
        else:
            print(f"PASS {name}")
    print(f"\n{len(functions) - len(failures)}/{len(functions)} tests passed")
    for name, tb in failures:
        print(f"\n=== {name} ===\n{tb}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
