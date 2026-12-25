# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import torch
from torch import nn


class LowRankSpectralUpdate(nn.Module):
    def __init__(self, convolution: nn.Module, rank: int) -> None:
        super().__init__()
        if getattr(convolution, "operator_type", None) != "driscoll-healy":
            raise ValueError("SDC requires a Driscoll-Healy SHNet spectral kernel")
        channels = int(convolution.weight.shape[0])
        modes = int(convolution.weight.shape[-1])
        scale = 1.0 / math.sqrt(channels)
        self.down = nn.Parameter(
            scale * torch.randn(channels, rank, modes, dtype=torch.cfloat)
        )
        self.up = nn.Parameter(torch.zeros(rank, channels, modes, dtype=torch.cfloat))
        self.output_scale = 1.0 / rank

    def delta_weight(self) -> torch.Tensor:
        return self.output_scale * torch.einsum("irl,rol->oil", self.down, self.up)
