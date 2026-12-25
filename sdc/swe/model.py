# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from sdc.spectral import LowRankSpectralUpdate

from ._layers import batched_spherical_average
from .backbone import SHNet
from .training import RESOLUTION


def fused_spherical_convolution(
    convolution: nn.Module, update: LowRankSpectralUpdate, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = values.dtype
    values = values.float()
    residual = values
    batch = values.shape[0]
    integral = batched_spherical_average(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        coefficients = convolution.forward_transform(values)
        if convolution.scale_residual:
            residual = convolution.inverse_transform(coefficients)
    integral_weight = convolution.weight1.unsqueeze(0).expand(batch, -1, -1, -1)
    coefficients = coefficients + integral * integral_weight
    coefficients = torch.einsum(
        convolution.contract_func,
        coefficients,
        convolution.weight + update.delta_weight(),
    )
    with torch.autocast(device_type=values.device.type, enabled=False):
        output = convolution.inverse_transform(coefficients)
    if hasattr(convolution, "bias"):
        output = output + convolution.bias
    return (output.to(dtype), residual.to(dtype))


class SDC(nn.Module):
    def __init__(
        self, base_core: SHNet, current_rank: int = 4, spectral_rank: int = 4
    ) -> None:
        super().__init__()
        self.base_core = base_core
        self.core = base_core
        for parameter in self.base_core.parameters():
            parameter.requires_grad_(False)
        self.base_core.eval()
        self.adapter_scale = 1.0
        self.blocks = nn.ModuleList(
            [
                base_core.dblk1,
                base_core.dblk2,
                base_core.upblk1,
                base_core.upblk2,
                base_core.outblk,
            ]
        )
        widths = [16, 32, 32, 16, 8]
        self.current_down = nn.ModuleList(
            (nn.Conv2d(width, current_rank, 1, bias=False) for width in widths)
        )
        self.current_up = nn.ModuleList(
            (nn.Conv2d(current_rank, width, 1, bias=False) for width in widths)
        )
        self.spectral_lora = nn.ModuleList(
            (
                LowRankSpectralUpdate(block.global_conv, spectral_rank)
                for block in self.blocks
            )
        )
        for down, up in zip(self.current_down, self.current_up):
            nn.init.kaiming_uniform_(down.weight, nonlinearity="linear")
            nn.init.zeros_(up.weight)

    def train(self, mode: bool = True) -> "SDC":
        super().train(mode)
        self.base_core.eval()
        return self

    def set_adapter_scale(self, scale: float) -> None:
        if not 0.0 <= float(scale) <= 1.0:
            raise ValueError(f"adapter scale must be in [0, 1], got {scale}")
        self.adapter_scale = float(scale)

    class _ScaledSpectralUpdate:
        def __init__(self, update: "LowRankSpectralUpdate", scale: float) -> None:
            self.update = update
            self.scale = float(scale)

        def delta_weight(self) -> torch.Tensor:
            return self.scale * self.update.delta_weight()

    @staticmethod
    def adapted_block(
        block: nn.Module, update: LowRankSpectralUpdate, values: torch.Tensor
    ) -> torch.Tensor:
        transformed, residual = fused_spherical_convolution(
            block.global_conv, update, values
        )
        transformed = block.norm0(transformed)
        if hasattr(block, "inner_skip"):
            transformed = transformed + block.inner_skip(residual)
        if hasattr(block, "mlp"):
            transformed = block.mlp(transformed)
        transformed = block.norm1(transformed)
        transformed = block.drop_path(transformed)
        if hasattr(block, "outer_skip"):
            transformed = transformed + block.outer_skip(residual)
        return transformed

    def _corrected_block(self, index: int, values: torch.Tensor) -> torch.Tensor:
        spectral_update = self._ScaledSpectralUpdate(
            self.spectral_lora[index], self.adapter_scale
        )
        base = self.adapted_block(self.blocks[index], spectral_update, values)
        correction = self.current_up[index](F.gelu(self.current_down[index](base)))
        return base + self.adapter_scale * correction

    def prediction(self, current: torch.Tensor) -> torch.Tensor:
        core = self.core
        residual = current if core.big_skip else None
        hidden = core.encoder(current)
        if core.pos_embed is not None:
            hidden = hidden + core.pos_embed
        hidden = core.pos_drop(hidden)
        residual1 = hidden
        hidden = self._corrected_block(0, hidden)
        residual1 = core.mlp1(residual1)
        residual2 = core.mlp2(hidden)
        hidden = self._corrected_block(1, hidden)
        hidden = self._corrected_block(2, hidden)
        hidden = self._corrected_block(3, hidden + residual2)
        hidden = self._corrected_block(4, hidden + residual1)
        if residual is not None:
            hidden = torch.cat((hidden, residual), dim=1)
        return core.decoder(hidden)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        return self.prediction(packed[:, -3:])


def build_base(device: torch.device, checkpoint: Path | None = None) -> SHNet:
    base = SHNet(
        img_size=RESOLUTION,
        grid="equiangular",
        grid_internal="legendre-gauss",
        scale_factor=2,
        in_chans=3,
        out_chans=3,
        embed_dim=8,
        num_layers=4,
        activation_function="gelu",
        encoder_layers=1,
        use_mlp=True,
        mlp_ratio=2.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        normalization_layer="none",
        big_skip=True,
        pos_embed=False,
    ).to(device)
    if checkpoint is None:
        return base
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    base.load_state_dict(payload.get("model_state", payload))
    return base
