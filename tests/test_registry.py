"""The counting-engine registry — the extensibility contract."""

from __future__ import annotations

import numpy as np
import pytest

from bacounter.counting import base
from bacounter.counting.base import (
    CountingMethod,
    Param,
    available_methods,
    get_method,
    register_method,
)
from bacounter.model import CountResult


@pytest.fixture(autouse=True)
def isolate_registry():
    """Each test gets a clean registry (Phase 0 has no engines yet)."""
    saved = dict(base._REGISTRY)
    base._REGISTRY.clear()
    try:
        yield
    finally:
        base._REGISTRY.clear()
        base._REGISTRY.update(saved)


def test_register_and_lookup():
    @register_method
    class Dummy(CountingMethod):
        name = "dummy"
        description = "counts nothing"

        def parameter_schema(self):
            return [Param("threshold", "Threshold", "float", 0.5, min=0.0, max=1.0)]

        def count(self, spot_image, mask=None, params=None):
            p = self.merged_params(params)
            return CountResult(count=0, method=self.name, params=p)

    assert available_methods() == ["dummy"]
    method = get_method("dummy")
    assert method.default_params() == {"threshold": 0.5}
    # user params overlay on defaults
    res = method.count(np.zeros((4, 4, 3), np.uint8), params={"threshold": 0.9})
    assert res.params == {"threshold": 0.9}
    assert res.method == "dummy"


def test_duplicate_name_rejected():
    @register_method
    class A(CountingMethod):
        name = "same"

        def count(self, spot_image, mask=None, params=None):
            return CountResult()

    with pytest.raises(ValueError, match="Duplicate"):

        @register_method
        class B(CountingMethod):
            name = "same"

            def count(self, spot_image, mask=None, params=None):
                return CountResult()


def test_empty_name_rejected():
    with pytest.raises(ValueError, match="non-empty"):

        @register_method
        class NoName(CountingMethod):
            def count(self, spot_image, mask=None, params=None):
                return CountResult()


def test_unknown_method_raises():
    with pytest.raises(KeyError, match="Unknown counting method"):
        get_method("does-not-exist")
