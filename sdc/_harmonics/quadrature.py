# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
from typing import Optional, Tuple

import numpy as np
import torch

from .cache import lru_cache


def _precompute_grid(
    n: int,
    grid: Optional[str] = "equidistant",
    a: Optional[float] = 0.0,
    b: Optional[float] = 1.0,
    periodic: Optional[bool] = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if grid != "equidistant" and periodic:
        raise ValueError("Periodic grid is only supported on equidistant grids.")
    if grid == "equidistant":
        xlg, wlg = trapezoidal_weights(n, a=a, b=b, periodic=periodic)
    elif grid == "legendre-gauss":
        xlg, wlg = legendre_gauss_weights(n, a=a, b=b)
    elif grid == "lobatto":
        xlg, wlg = lobatto_weights(n, a=a, b=b)
    elif grid == "equiangular":
        xlg, wlg = clenshaw_curtiss_weights(n, a=a, b=b)
    else:
        raise ValueError(f"Unknown grid type {grid}")
    return (xlg, wlg)


@lru_cache(typed=True, copy=True)
def _precompute_longitudes(nlon: int):
    lons = torch.linspace(
        0, 2 * math.pi, nlon + 1, dtype=torch.float64, requires_grad=False
    )[:-1]
    return lons


@lru_cache(typed=True, copy=True)
def _precompute_latitudes(
    nlat: int, grid: Optional[str] = "equiangular"
) -> Tuple[torch.Tensor, torch.Tensor]:
    xlg, wlg = _precompute_grid(nlat, grid=grid, a=-1.0, b=1.0, periodic=False)
    lats = torch.flip(torch.arccos(xlg), dims=(0,)).clone()
    wlg = torch.flip(wlg, dims=(0,)).clone()
    return (lats, wlg)


def trapezoidal_weights(
    n: int,
    a: Optional[float] = -1.0,
    b: Optional[float] = 1.0,
    periodic: Optional[bool] = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xlg = torch.from_numpy(np.linspace(a, b, n, endpoint=periodic))
    wlg = (b - a) / (n - periodic * 1) * torch.ones(n, requires_grad=False)
    if not periodic:
        wlg[0] *= 0.5
        wlg[-1] *= 0.5
    return (xlg, wlg)


def legendre_gauss_weights(
    n: int, a: Optional[float] = -1.0, b: Optional[float] = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    xlg, wlg = np.polynomial.legendre.leggauss(n)
    xlg = torch.from_numpy(xlg).clone()
    wlg = torch.from_numpy(wlg).clone()
    xlg = (b - a) * 0.5 * xlg + (b + a) * 0.5
    wlg = wlg * (b - a) * 0.5
    return (xlg, wlg)


def lobatto_weights(
    n: int,
    a: Optional[float] = -1.0,
    b: Optional[float] = 1.0,
    tol: Optional[float] = 1e-16,
    maxiter: Optional[int] = 100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    wlg = torch.zeros((n,), dtype=torch.float64, requires_grad=False)
    tlg = torch.zeros((n,), dtype=torch.float64, requires_grad=False)
    tmp = torch.zeros((n,), dtype=torch.float64, requires_grad=False)
    vdm = torch.zeros((n, n), dtype=torch.float64, requires_grad=False)
    for i in range(n):
        tlg[i] = -math.cos(math.pi * i / (n - 1))
    tmp = 2.0
    for i in range(maxiter):
        tmp = tlg
        vdm[:, 0] = 1.0
        vdm[:, 1] = tlg
        for k in range(2, n):
            vdm[:, k] = (
                (2 * k - 1) * tlg * vdm[:, k - 1] - (k - 1) * vdm[:, k - 2]
            ) / k
        tlg = tmp - (tlg * vdm[:, n - 1] - vdm[:, n - 2]) / (n * vdm[:, n - 1])
        if max(abs(tlg - tmp).flatten()) < tol:
            break
    wlg = 2.0 / (n * (n - 1) * vdm[:, n - 1] ** 2)
    tlg = (b - a) * 0.5 * tlg + (b + a) * 0.5
    wlg = wlg * (b - a) * 0.5
    return (tlg, wlg)


def clenshaw_curtiss_weights(
    n: int, a: Optional[float] = -1.0, b: Optional[float] = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert n > 1
    tcc = torch.cos(
        torch.linspace(math.pi, 0, n, dtype=torch.float64, requires_grad=False)
    )
    if n == 2:
        wcc = torch.tensor([1.0, 1.0], dtype=torch.float64)
    else:
        n1 = n - 1
        N = torch.arange(1, n1, 2, dtype=torch.float64)
        l = len(N)
        m = n1 - l
        v = torch.cat(
            [
                2 / N / (N - 2),
                1 / N[-1:],
                torch.zeros(m, dtype=torch.float64, requires_grad=False),
            ]
        )
        v = 0 - v[:-1] - torch.flip(v[1:], dims=(0,))
        g0 = -torch.ones(n1, dtype=torch.float64, requires_grad=False)
        g0[l] = g0[l] + n1
        g0[m] = g0[m] + n1
        g = g0 / (n1**2 - 1 + n1 % 2)
        wcc = torch.fft.ifft(v + g).real
        wcc = torch.cat((wcc, wcc[:1]))
    tcc = (b - a) * 0.5 * tcc + (b + a) * 0.5
    wcc = wcc * (b - a) * 0.5
    return (tcc, wcc)


def fejer2_weights(
    n: int, a: Optional[float] = -1.0, b: Optional[float] = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert n > 2
    tcc = torch.cos(
        torch.linspace(math.pi, 0, n, dtype=torch.float64, requires_grad=False)
    )
    n1 = n - 1
    N = torch.arange(1, n1, 2, dtype=torch.float64)
    l = len(N)
    m = n1 - l
    v = torch.cat(
        [
            2 / N / (N - 2),
            1 / N[-1:],
            torch.zeros(m, dtype=torch.float64, requires_grad=False),
        ]
    )
    v = 0 - v[:-1] - torch.flip(v[1:], dims=(0,))
    wcc = torch.fft.ifft(v).real
    wcc = torch.cat((wcc, wcc[:1]))
    tcc = (b - a) * 0.5 * tcc + (b + a) * 0.5
    wcc = wcc * (b - a) * 0.5
    return (tcc, wcc)
