"""Public package API.

Imports are lazy so dataset and geometry tools do not initialize the training
stack, CUDA, Matplotlib, or optional logging dependencies.
"""

from importlib import import_module


__all__ = [
    "MCTS",
    "PPO",
    "Classical",
    "Trainer",
]


def __getattr__(name):
    if name in {"MCTS", "PPO", "Classical"}:
        return getattr(import_module(".algorithms", __name__), name)
    if name == "Trainer":
        return import_module(".training", __name__).Trainer
    raise AttributeError(name)
