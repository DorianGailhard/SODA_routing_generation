from abc import ABC, abstractmethod
from dataclasses import dataclass

import networkx as nx
import numpy as np

@dataclass
class Metric(ABC):
    @abstractmethod
    def __str__(self) -> str:
        pass

    @abstractmethod
    def __call__(
        self,
        predicted_routings: list[nx.Graph]
    ) -> float:
        pass
    

"""class Spectral(Metric):
    # Eigenvalues of normalized Laplacian
    def __str__(self):
        return "Spectral"

    def __call__(self, predicted_routings):
        return spectral_stats(reference_routings, predicted_routings)"""