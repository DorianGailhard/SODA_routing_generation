"""Available environment implementations."""

from importlib import import_module


__all__ = ["RoutingEnvironment"]


def __getattr__(name):
    if name in __all__:
        return getattr(import_module(".routing", __name__), name)
    raise AttributeError(name)
