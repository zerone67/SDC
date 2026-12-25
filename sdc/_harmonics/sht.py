# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import torch.fft
import torch.nn as nn

from .legendre import _precompute_dlegpoly, _precompute_legpoly
from .quadrature import (
    clenshaw_curtiss_weights,
    legendre_gauss_weights,
    lobatto_weights,
)


class RealSHT(nn.Module):
    def __init__(
        self,
        nlat,
        nlon,
        lmax=None,
        mmax=None,
        grid="equiangular",
        norm="ortho",
        csphase=True,
    ):
        super().__init__()
        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.norm = norm
        self.csphase = csphase
        if self.grid == "legendre-gauss":
            cost, weights = legendre_gauss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        elif self.grid == "lobatto":
            cost, weights = lobatto_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat - 1
        elif self.grid == "equiangular":
            cost, weights = clenshaw_curtiss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        else:
            raise ValueError("Unknown quadrature mode")
        tq = torch.flip(torch.arccos(cost), dims=(0,))
        self.mmax = mmax or self.nlon // 2 + 1
        pct = _precompute_legpoly(
            self.mmax, self.lmax, tq, norm=self.norm, csphase=self.csphase
        )
        weights = torch.einsum("mlk,k->mlk", pct, weights).contiguous()
        self.register_buffer("weights", weights, persistent=False)

    def extra_repr(self):
        return f"nlat={self.nlat}, nlon={self.nlon},\n lmax={self.lmax}, mmax={self.mmax},\n grid={self.grid}, csphase={self.csphase}"

    def forward(self, x: torch.Tensor):
        if x.dim() < 2:
            raise ValueError(
                f"Expected tensor with at least 2 dimensions but got {x.dim()} instead"
            )
        assert x.shape[-2] == self.nlat
        assert x.shape[-1] == self.nlon
        x = 2.0 * torch.pi * torch.fft.rfft(x, dim=-1, norm="forward")
        x = torch.view_as_real(x)
        out_shape = list(x.size())
        out_shape[-3] = self.lmax
        out_shape[-2] = self.mmax
        xout = torch.zeros(out_shape, dtype=x.dtype, device=x.device)
        xout[..., 0] = torch.einsum(
            "...km,mlk->...lm", x[..., : self.mmax, 0], self.weights.to(x.dtype)
        )
        xout[..., 1] = torch.einsum(
            "...km,mlk->...lm", x[..., : self.mmax, 1], self.weights.to(x.dtype)
        )
        x = torch.view_as_complex(xout)
        return x


class InverseRealSHT(nn.Module):
    def __init__(
        self,
        nlat,
        nlon,
        lmax=None,
        mmax=None,
        grid="equiangular",
        norm="ortho",
        csphase=True,
    ):
        super().__init__()
        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.norm = norm
        self.csphase = csphase
        if self.grid == "legendre-gauss":
            cost, _ = legendre_gauss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        elif self.grid == "lobatto":
            cost, _ = lobatto_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat - 1
        elif self.grid == "equiangular":
            cost, _ = clenshaw_curtiss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        else:
            raise ValueError("Unknown quadrature mode")
        t = torch.flip(torch.arccos(cost), dims=(0,))
        self.mmax = mmax or self.nlon // 2 + 1
        pct = _precompute_legpoly(
            self.mmax, self.lmax, t, norm=self.norm, inverse=True, csphase=self.csphase
        )
        self.register_buffer("pct", pct, persistent=False)

    def extra_repr(self):
        return f"nlat={self.nlat}, nlon={self.nlon},\n lmax={self.lmax}, mmax={self.mmax},\n grid={self.grid}, csphase={self.csphase}"

    def forward(self, x: torch.Tensor):
        if len(x.shape) < 2:
            raise ValueError(
                f"Expected tensor with at least 2 dimensions but got {len(x.shape)} instead"
            )
        assert x.shape[-2] == self.lmax
        assert x.shape[-1] == self.mmax
        x = torch.view_as_real(x)
        rl = torch.einsum("...lm, mlk->...km", x[..., 0], self.pct.to(x.dtype))
        im = torch.einsum("...lm, mlk->...km", x[..., 1], self.pct.to(x.dtype))
        xs = torch.stack((rl, im), -1)
        x = torch.view_as_complex(xs)
        x = torch.fft.irfft(x, n=self.nlon, dim=-1, norm="forward")
        return x


class RealVectorSHT(nn.Module):
    def __init__(
        self,
        nlat,
        nlon,
        lmax=None,
        mmax=None,
        grid="equiangular",
        norm="ortho",
        csphase=True,
    ):
        super().__init__()
        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.norm = norm
        self.csphase = csphase
        if self.grid == "legendre-gauss":
            cost, weights = legendre_gauss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        elif self.grid == "lobatto":
            cost, weights = lobatto_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat - 1
        elif self.grid == "equiangular":
            cost, weights = clenshaw_curtiss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        else:
            raise ValueError("Unknown quadrature mode")
        tq = torch.flip(torch.arccos(cost), dims=(0,))
        self.mmax = mmax or self.nlon // 2 + 1
        dpct = _precompute_dlegpoly(
            self.mmax, self.lmax, tq, norm=self.norm, csphase=self.csphase
        )
        l = torch.arange(0, self.lmax)
        norm_factor = 1.0 / l / (l + 1)
        norm_factor[0] = 1.0
        weights = torch.einsum(
            "dmlk,k,l->dmlk", dpct, weights, norm_factor
        ).contiguous()
        weights[1] = -1 * weights[1]
        self.register_buffer("weights", weights, persistent=False)

    def extra_repr(self):
        return f"nlat={self.nlat}, nlon={self.nlon},\n lmax={self.lmax}, mmax={self.mmax},\n grid={self.grid}, csphase={self.csphase}"

    def forward(self, x: torch.Tensor):
        if x.dim() < 3:
            raise ValueError(
                f"Expected tensor with at least 3 dimensions but got {x.dim()} instead"
            )
        assert x.shape[-2] == self.nlat
        assert x.shape[-1] == self.nlon
        x = 2.0 * torch.pi * torch.fft.rfft(x, dim=-1, norm="forward")
        x = torch.view_as_real(x)
        out_shape = list(x.size())
        out_shape[-3] = self.lmax
        out_shape[-2] = self.mmax
        xout = torch.zeros(out_shape, dtype=x.dtype, device=x.device)
        xout[..., 0, :, :, 0] = torch.einsum(
            "...km,mlk->...lm",
            x[..., 0, :, : self.mmax, 0],
            self.weights[0].to(x.dtype),
        ) - torch.einsum(
            "...km,mlk->...lm",
            x[..., 1, :, : self.mmax, 1],
            self.weights[1].to(x.dtype),
        )
        xout[..., 0, :, :, 1] = torch.einsum(
            "...km,mlk->...lm",
            x[..., 0, :, : self.mmax, 1],
            self.weights[0].to(x.dtype),
        ) + torch.einsum(
            "...km,mlk->...lm",
            x[..., 1, :, : self.mmax, 0],
            self.weights[1].to(x.dtype),
        )
        xout[..., 1, :, :, 0] = -torch.einsum(
            "...km,mlk->...lm",
            x[..., 0, :, : self.mmax, 1],
            self.weights[1].to(x.dtype),
        ) - torch.einsum(
            "...km,mlk->...lm",
            x[..., 1, :, : self.mmax, 0],
            self.weights[0].to(x.dtype),
        )
        xout[..., 1, :, :, 1] = torch.einsum(
            "...km,mlk->...lm",
            x[..., 0, :, : self.mmax, 0],
            self.weights[1].to(x.dtype),
        ) - torch.einsum(
            "...km,mlk->...lm",
            x[..., 1, :, : self.mmax, 1],
            self.weights[0].to(x.dtype),
        )
        return torch.view_as_complex(xout)


class InverseRealVectorSHT(nn.Module):
    def __init__(
        self,
        nlat,
        nlon,
        lmax=None,
        mmax=None,
        grid="equiangular",
        norm="ortho",
        csphase=True,
    ):
        super().__init__()
        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.norm = norm
        self.csphase = csphase
        if self.grid == "legendre-gauss":
            cost, _ = legendre_gauss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        elif self.grid == "lobatto":
            cost, _ = lobatto_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat - 1
        elif self.grid == "equiangular":
            cost, _ = clenshaw_curtiss_weights(nlat, -1, 1)
            self.lmax = lmax or self.nlat
        else:
            raise ValueError("Unknown quadrature mode")
        t = torch.flip(torch.arccos(cost), dims=(0,))
        self.mmax = mmax or self.nlon // 2 + 1
        dpct = _precompute_dlegpoly(
            self.mmax, self.lmax, t, norm=self.norm, inverse=True, csphase=self.csphase
        )
        self.register_buffer("dpct", dpct, persistent=False)

    def extra_repr(self):
        return f"nlat={self.nlat}, nlon={self.nlon},\n lmax={self.lmax}, mmax={self.mmax},\n grid={self.grid}, csphase={self.csphase}"

    def forward(self, x: torch.Tensor):
        if x.dim() < 3:
            raise ValueError(
                f"Expected tensor with at least 3 dimensions but got {x.dim()} instead"
            )
        assert x.shape[-2] == self.lmax
        assert x.shape[-1] == self.mmax
        x = torch.view_as_real(x)
        srl = torch.einsum(
            "...lm,mlk->...km", x[..., 0, :, :, 0], self.dpct[0].to(x.dtype)
        ) - torch.einsum(
            "...lm,mlk->...km", x[..., 1, :, :, 1], self.dpct[1].to(x.dtype)
        )
        sim = torch.einsum(
            "...lm,mlk->...km", x[..., 0, :, :, 1], self.dpct[0].to(x.dtype)
        ) + torch.einsum(
            "...lm,mlk->...km", x[..., 1, :, :, 0], self.dpct[1].to(x.dtype)
        )
        trl = -torch.einsum(
            "...lm,mlk->...km", x[..., 0, :, :, 1], self.dpct[1].to(x.dtype)
        ) - torch.einsum(
            "...lm,mlk->...km", x[..., 1, :, :, 0], self.dpct[0].to(x.dtype)
        )
        tim = torch.einsum(
            "...lm,mlk->...km", x[..., 0, :, :, 0], self.dpct[1].to(x.dtype)
        ) - torch.einsum(
            "...lm,mlk->...km", x[..., 1, :, :, 1], self.dpct[0].to(x.dtype)
        )
        s = torch.stack((srl, sim), -1)
        t = torch.stack((trl, tim), -1)
        xs = torch.stack((s, t), -4)
        x = torch.view_as_complex(xs)
        x = torch.fft.irfft(x, n=self.nlon, dim=-1, norm="forward")
        return x
