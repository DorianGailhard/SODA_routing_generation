"""Spatial and global features for a routing floorplan."""

import torch as th
import torch.nn as nn
from torch.nn import Module

from routing_search.models.layers import MLP


# ===========================================================================
# Floorplan encoder
# ===========================================================================

class FloorplanEncoder(Module):
    """Encode one static blockage/candidate raster at spatial and global scales."""

    def __init__(
        self,
        in_channels: int,
        spatial_features: int,
        global_features: int,
    ):
        super().__init__()
        layers = []
        for index, stride in enumerate((2, 2, 2, 1)):
            kernel_size = 5 if index == 0 else 3
            layers.extend(
                [
                    nn.Conv2d(
                        in_channels if index == 0 else spatial_features,
                        spatial_features,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=kernel_size // 2,
                    ),
                    nn.GroupNorm(1, spatial_features),
                    nn.ReLU(),
                ]
            )
        self.spatial = nn.Sequential(*layers)
        self.global_projection = MLP(
            2 * spatial_features,
            [global_features],
            global_features,
        )


    def forward(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        spatial = self.spatial(image.float())
        pooled = th.cat(
            [spatial.mean(dim=(-2, -1)), spatial.amax(dim=(-2, -1))],
            dim=-1,
        )
        return spatial, self.global_projection(pooled)
