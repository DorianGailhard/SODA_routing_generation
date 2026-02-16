from abc import ABC, abstractmethod


class Optimizer(ABC):
    """Interface for RL optimization methods."""

    def __init__(self):
        pass

    @abstractmethod
    def __call__(self, step, returns, log_probs, switch_logits, grouped_logits, placement_logits, **kwargs):
        pass