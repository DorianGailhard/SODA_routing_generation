from abc import ABC, abstractmethod

from torch.nn import Module


class Optimizer(ABC):
    """Interface for graph generation methods."""

    def __init__(self):
        pass

    @abstractmethod
    def __call__(self, model: Module, optimizer, reward_each_step, probs, **kwargs):
        pass