# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math
from typing import Optional

import torch

from .cache import lru_cache


def clm(l: int, m: int) -> float:
    return math.sqrt((2 * l + 1) / 4 / math.pi) * math.sqrt(
        math.factorial(l - m) / math.factorial(l + m)
    )


def legpoly(
    mmax: int,
    lmax: int,
    x: torch.Tensor,
    norm: Optional[str] = "ortho",
    inverse: Optional[bool] = False,
    csphase: Optional[bool] = True,
) -> torch.Tensor:
    nmax = max(mmax, lmax)
    vdm = torch.zeros((nmax, nmax, len(x)), dtype=torch.float64, requires_grad=False)
    norm_factor = 1.0 if norm == "ortho" else math.sqrt(4 * math.pi)
    norm_factor = 1.0 / norm_factor if inverse else norm_factor
    vdm[0, 0, :] = norm_factor / math.sqrt(4 * math.pi)
    for l in range(1, nmax):
        vdm[l - 1, l, :] = math.sqrt(2 * l + 1) * x * vdm[l - 1, l - 1, :]
        vdm[l, l, :] = (
            torch.sqrt((2 * l + 1) * (1 + x) * (1 - x) / 2 / l) * vdm[l - 1, l - 1, :]
        )
    for l in range(2, nmax):
        for m in range(0, l - 1):
            vdm[m, l, :] = (
                x
                * math.sqrt((2 * l - 1) / (l - m) * (2 * l + 1) / (l + m))
                * vdm[m, l - 1, :]
                - math.sqrt(
                    (l + m - 1)
                    / (l - m)
                    * (2 * l + 1)
                    / (2 * l - 3)
                    * (l - m - 1)
                    / (l + m)
                )
                * vdm[m, l - 2, :]
            )
    if norm == "schmidt":
        for l in range(0, nmax):
            if inverse:
                vdm[:, l, :] = vdm[:, l, :] * math.sqrt(2 * l + 1)
            else:
                vdm[:, l, :] = vdm[:, l, :] / math.sqrt(2 * l + 1)
    vdm = vdm[:mmax, :lmax]
    if csphase:
        for m in range(1, mmax, 2):
            vdm[m] *= -1
    return vdm


@lru_cache(typed=True, copy=True)
def _precompute_legpoly(
    mmax: int,
    lmax: int,
    t: torch.Tensor,
    norm: Optional[str] = "ortho",
    inverse: Optional[bool] = False,
    csphase: Optional[bool] = True,
) -> torch.Tensor:
    return legpoly(
        mmax, lmax, torch.cos(t), norm=norm, inverse=inverse, csphase=csphase
    )


@lru_cache(typed=True, copy=True)
def _precompute_dlegpoly(
    mmax: int,
    lmax: int,
    t: torch.Tensor,
    norm: Optional[str] = "ortho",
    inverse: Optional[bool] = False,
    csphase: Optional[bool] = True,
) -> torch.Tensor:
    pct = _precompute_legpoly(
        mmax + 1, lmax + 1, t, norm=norm, inverse=inverse, csphase=False
    )
    dpct = torch.zeros(
        (2, mmax, lmax, len(t)), dtype=torch.float64, requires_grad=False
    )
    for l in range(0, lmax):
        dpct[0, 0, l] = -math.sqrt(l * (l + 1)) * pct[1, l]
        for m in range(1, min(l, mmax)):
            dpct[0, m, l] = 0.5 * (
                math.sqrt((l + m) * (l - m + 1)) * pct[m - 1, l]
                - math.sqrt((l - m) * (l + m + 1)) * pct[m + 1, l]
            )
        if mmax > l:
            dpct[0, l, l] = math.sqrt(l / 2) * pct[l - 1, l]
        for m in range(1, min(l + 1, mmax)):
            dpct[1, m, l] = (
                0.5
                * math.sqrt((2 * l + 1) / (2 * l + 3))
                * (
                    math.sqrt((l - m + 1) * (l - m + 2)) * pct[m - 1, l + 1]
                    + math.sqrt((l + m + 1) * (l + m + 2)) * pct[m + 1, l + 1]
                )
            )
    if csphase:
        for m in range(1, mmax, 2):
            dpct[:, m] *= -1
    return dpct
