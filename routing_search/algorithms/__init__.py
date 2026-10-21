"""Available search and reinforcement-learning algorithms."""

from importlib import import_module


__all__ = ["MCTS", "PPO", "Classical"]


def __getattr__(name):
    modules = {"MCTS": "mcts", "PPO": "ppo", "Classical": "classical"}
    if name in modules:
        return getattr(import_module(f".{modules[name]}.algorithm", __name__), name)
    raise AttributeError(name)
