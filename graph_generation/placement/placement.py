from abc import ABC, abstractmethod

import torch as th

class Placement(ABC):
    """Interface for placement methods."""

    def __init__(self):
        pass

    @abstractmethod
    def __call__(self, edge_index, node_type, floorplan_dim, blockages_pos, blockages_size, init_positions, target_positions):
        pass
    
    @property
    def device(self):
        return self._device

    def to(self, device):
        self._device = device
        for attr_name in dir(self):
            if attr_name.startswith('_') or attr_name == 'to':
                continue
            attr = getattr(self, attr_name)
            if isinstance(attr, th.Tensor):
                setattr(self, attr_name, attr.to(device))
        return self