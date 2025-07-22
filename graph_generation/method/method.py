from abc import ABC, abstractmethod

from torch.nn import Module


class Method(ABC):
    """Interface for graph generation methods."""

    def __init__(self):
        pass

    @abstractmethod
    def evaluate_sample(self, routing, batch, actor_model: Module, critic_model: Module, sign_net: Module):
        pass
    
    @abstractmethod
    def collect_trajectory(self, routing, actor_model: Module, critic_model: Module, sign_net: Module, placement, depth_episode, test=False):
        pass

    @property
    def device(self):
        return self._device

    def to(self, device):
        self._device = device
        return self
