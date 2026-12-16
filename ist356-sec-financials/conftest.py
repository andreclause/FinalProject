"""pytest configuration shared by every test in tests/.

1. Make the modules in code/ importable from the tests (`import project`).
2. Run every test from the repository root, so relative paths such as
   `cache/...` mean the same thing in your tests as in your programs.
"""

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "code"))


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
