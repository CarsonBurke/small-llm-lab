"""Root pytest configuration: auto-mark *_gpu.py and *_cuda.py tests as gpu."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    gpu_marker = pytest.mark.gpu
    for item in items:
        stem = item.path.stem
        if stem.endswith(("_gpu", "_cuda")):
            item.add_marker(gpu_marker)
