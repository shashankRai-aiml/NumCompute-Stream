"""Smoke test: the streaming package imports."""

import numcompute_stream


def test_package_imports():
    assert numcompute_stream.__version__ == "0.1.0"
