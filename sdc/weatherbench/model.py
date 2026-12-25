# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sdc.spectral import LowRankSpectralUpdate

from ._layers import SpectralConv_GSNO, batched_spherical_average
from .backbone import SHNet_GSNO


def fused_spherical_convolution(
    convolution: SpectralConv_GSNO, update: LowRankSpectralUpdate, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    original_dtype = values.dtype
    values = values.float()
    residual = values
    batch = values.shape[0]
    average = batched_spherical_average(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        coefficients = convolution.forward_transform(values)
        if convolution.scale_residual:
            residual = convolution.inverse_transform(coefficients)
        average_weight = convolution.weight1.unsqueeze(0).expand(batch, -1, -1, -1)
        coefficients = coefficients + average * average_weight
        coefficients = torch.einsum(
            convolution.contract_func,
            coefficients,
            convolution.weight + update.delta_weight(),
        )
        output = convolution.inverse_transform(coefficients)
    if hasattr(convolution, "bias"):
        output = output + convolution.bias
    return (output.to(original_dtype), residual.to(original_dtype))


class SDC(nn.Module):
    block_names = ("dblk", "mblk", "mblk2", "mblk3", "upblk")

    def __init__(
        self, base_model: SHNet_GSNO, current_rank: int = 4, spectral_rank: int = 4
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        blocks = [getattr(base_model, name) for name in self.block_names]
        output_channels = [block.outer_skip.out_channels for block in blocks]
        self.current_down = nn.ModuleList(
            (
                nn.Conv2d(channels, current_rank, 1, bias=False)
                for channels in output_channels
            )
        )
        self.current_up = nn.ModuleList(
            (
                nn.Conv2d(current_rank, channels, 1, bias=False)
                for channels in output_channels
            )
        )
        for down, up in zip(self.current_down, self.current_up):
            nn.init.kaiming_uniform_(down.weight, nonlinearity="linear")
            nn.init.zeros_(up.weight)
        self.spectral_lora = nn.ModuleList(
            (
                LowRankSpectralUpdate(block.global_conv, spectral_rank)
                for block in blocks
            )
        )

    def adaptation_parameters(self) -> list[nn.Parameter]:
        parameters: list[nn.Parameter] = []
        for module in (self.current_down, self.current_up, self.spectral_lora):
            parameters.extend(module.parameters())
        return parameters

    def train(self, mode: bool = True) -> "SDC":
        super().train(mode)
        self.base_model.eval()
        return self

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
        if not block.last_layer:
            transformed = block.act(transformed)
        return transformed

    def prediction(self, current: torch.Tensor) -> torch.Tensor:
        core = self.base_model
        residual = current if core.big_skip else None
        hidden = core.encoder(current)
        if core.pos_embed is not None:
            hidden = hidden + core.pos_embed
        hidden = core.pos_drop(hidden)
        residual1 = hidden
        hidden = self.adapted_block(core.dblk, self.spectral_lora[0], hidden)
        skip1 = core.mlp1(residual1)
        skip2 = core.mlp2(hidden)
        current_update = self.current_up[0](F.gelu(self.current_down[0](hidden)))
        hidden = hidden + current_update
        hidden = self.adapted_block(core.mblk, self.spectral_lora[1], hidden)
        current_update = self.current_up[1](F.gelu(self.current_down[1](hidden)))
        hidden = hidden + current_update
        hidden = self.adapted_block(core.mblk2, self.spectral_lora[2], hidden)
        current_update = self.current_up[2](F.gelu(self.current_down[2](hidden)))
        hidden = hidden + current_update
        hidden = self.adapted_block(core.mblk3, self.spectral_lora[3], hidden + skip2)
        current_update = self.current_up[3](F.gelu(self.current_down[3](hidden)))
        hidden = hidden + current_update
        hidden = self.adapted_block(core.upblk, self.spectral_lora[4], hidden + skip1)
        current_update = self.current_up[4](F.gelu(self.current_down[4](hidden)))
        hidden = hidden + current_update
        if residual is not None:
            hidden = torch.cat((hidden, residual), dim=1)
        base_prediction = core.decoder(hidden)
        return base_prediction

    def base_prediction(self, current: torch.Tensor) -> torch.Tensor:
        return self.base_model(current)[1]

    def correction(self, current: torch.Tensor) -> torch.Tensor:
        return self.prediction(current) - self.base_prediction(current)

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        return self.prediction(current)
