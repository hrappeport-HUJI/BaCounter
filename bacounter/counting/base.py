"""The counting-engine interface, parameter schema, and registry.

This is the extensibility boundary of BaCounter. A counting engine receives a
single spot crop (plus an optional precomputed foreground mask) and returns a
:class:`~bacounter.model.CountResult`. Nothing about the GUI or the rest of the
pipeline needs to change to add a new engine — implement ``count`` and decorate
the class with ``@register_method``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from bacounter.model import CountResult


@dataclass
class Param:
    """One tunable parameter, used to auto-generate GUI controls."""

    name: str
    label: str
    kind: str  # "int" | "float" | "bool" | "choice"
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[list] = None
    help: str = ""


class CountingMethod(ABC):
    """Base class for all counting engines (Strategy pattern).

    Subclasses set ``name``/``description`` and implement ``count``. Override
    ``parameter_schema`` to expose tunable parameters; ``default_params`` is
    derived from it automatically.
    """

    name: str = ""
    description: str = ""

    def parameter_schema(self) -> list[Param]:
        """Return the tunable parameters this method exposes (default: none)."""
        return []

    def default_params(self) -> dict:
        """Default parameter dict derived from the schema."""
        return {p.name: p.default for p in self.parameter_schema()}

    def merged_params(self, params: Optional[dict]) -> dict:
        """Overlay user-supplied ``params`` on top of the defaults."""
        merged = self.default_params()
        if params:
            merged.update(params)
        return merged

    @abstractmethod
    def count(
        self,
        spot_image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        params: Optional[dict] = None,
    ) -> CountResult:
        """Count colonies in one spot crop.

        Parameters
        ----------
        spot_image:
            The cropped spot as an ``(H, W[, C])`` array.
        mask:
            Optional precomputed foreground (``bool``/``0..1``) array, same HxW,
            shared across methods to avoid recomputing segmentation.
        params:
            Method parameters; missing keys fall back to ``default_params``.

        Returns
        -------
        CountResult
            With ``points`` in **spot-local** pixel coordinates. Callers are
            responsible for translating points into image coordinates using the
            spot ROI origin.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, CountingMethod] = {}


def register_method(cls: type[CountingMethod]) -> type[CountingMethod]:
    """Class decorator: instantiate the engine and add it to the registry.

    Engines are stateless (all state flows through ``count`` arguments), so a
    single shared instance per method is sufficient.
    """
    instance = cls()
    if not instance.name:
        raise ValueError(f"{cls.__name__} must define a non-empty 'name'")
    if instance.name in _REGISTRY:
        raise ValueError(f"Duplicate counting method name: {instance.name!r}")
    _REGISTRY[instance.name] = instance
    return cls


def get_method(name: str) -> CountingMethod:
    """Look up a registered engine by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown counting method {name!r}. Available: {available_methods()}"
        ) from None


def available_methods() -> list[str]:
    """Names of all registered engines, sorted."""
    return sorted(_REGISTRY)


def clear_registry() -> None:
    """Empty the registry (test helper)."""
    _REGISTRY.clear()
