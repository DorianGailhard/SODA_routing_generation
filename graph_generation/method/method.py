from abc import ABC, abstractmethod

from torch.nn import Module


class Method(ABC):
    """Interface for graph generation methods."""

    def __init__(self):
        pass

    @abstractmethod
    def run_episode(self, routings, model: Module, sign_net: Module, placement):
        pass
    
    @abstractmethod
    def run_test(self, routings, model: Module, sign_net: Module, placement):
        pass

    @property
    def device(self):
        return self._device

    def to(self, device):
        self._device = device
        return self
