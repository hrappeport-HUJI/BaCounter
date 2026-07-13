"""Swappable colony-counting engines.

Every engine implements :class:`bacounter.counting.base.CountingMethod` and
registers itself with :func:`register_method`. The GUI reads the registry to
populate its method dropdown and auto-generate parameter controls, so a new
engine becomes available everywhere just by importing its module.
"""

from .base import (
    CountingMethod,
    Param,
    available_methods,
    get_method,
    register_method,
)

# Importing an engine module triggers its @register_method side effect.
# (More engines are added in later phases; import them here as they land.)
from . import watershed  # noqa: E402,F401  registers "watershed"

__all__ = [
    "CountingMethod",
    "Param",
    "register_method",
    "get_method",
    "available_methods",
]
