"""PyTorch Geometric compatibility helpers with a pure-PyTorch fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

try:
    from torch_geometric.data import Data as PyGData
    from torch_geometric.nn import SAGEConv as PyGSAGEConv

    Data = PyGData
    SAGEConv = PyGSAGEConv
    PYG_AVAILABLE = True
except ModuleNotFoundError:
    PYG_AVAILABLE = False

    @dataclass
    class Data:  # type: ignore[override]
        """Minimal PyG-like container used when torch_geometric is unavailable."""

        x: torch.Tensor
        y: torch.Tensor
        edge_index: torch.Tensor
        edge_attr: torch.Tensor | None = None
        edge_y: torch.Tensor | None = None
        train_mask: torch.Tensor | None = None
        val_mask: torch.Tensor | None = None
        test_mask: torch.Tensor | None = None

        @property
        def num_nodes(self) -> int:
            return int(self.x.shape[0]) if self.x is not None else 0

        @property
        def num_edges(self) -> int:
            return int(self.edge_index.shape[1]) if self.edge_index is not None else 0

        def to(self, device: torch.device | str) -> "Data":
            moved: dict[str, Any] = {}
            for key, value in self.__dict__.items():
                moved[key] = value.to(device) if torch.is_tensor(value) else value
            return Data(**moved)

    class SAGEConv(nn.Module):  # type: ignore[override]
        """Mean-aggregation GraphSAGE fallback implemented with native PyTorch."""

        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.lin_self = nn.Linear(in_channels, out_channels)
            self.lin_neigh = nn.Linear(in_channels, out_channels)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            if edge_index.numel() == 0:
                neigh = torch.zeros_like(x)
            else:
                src, dst = edge_index
                neigh = torch.zeros_like(x)
                neigh.index_add_(0, dst, x[src])
                degree = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
                degree.index_add_(0, dst, torch.ones(dst.shape[0], device=x.device, dtype=x.dtype))
                neigh = neigh / degree.clamp_min(1.0).unsqueeze(-1)
            return self.lin_self(x) + self.lin_neigh(neigh)
