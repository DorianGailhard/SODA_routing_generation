"""Routing environment, data contract, state, objective, and model."""

from importlib import import_module


__all__ = [
    "RoutingDataset",
    "RoutingEnvironment",
    "load_routing_dataset",
]


def __getattr__(name):
    if name == "RoutingEnvironment":
        return import_module(".environment", __name__).RoutingEnvironment
    if name in {"RoutingDataset", "load_routing_dataset"}:
        return getattr(import_module(".data", __name__), name)
    raise AttributeError(name)
