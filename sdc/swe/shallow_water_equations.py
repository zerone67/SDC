# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import torch
import torch.nn as nn

from sdc import _harmonics as harmonics
from sdc._harmonics.quadrature import _precompute_longitudes


class ShallowWaterSolver(nn.Module):
    def __init__(
        self,
        nlat,
        nlon,
        dt,
        lmax=None,
        mmax=None,
        grid="equiangular",
        radius=6371220.0,
        omega=7.292e-05,
        gravity=9.80616,
        havg=10000.0,
        hamp=120.0,
    ):
        super().__init__()
        self.dt = dt
        self.nlat = nlat
        self.nlon = nlon
        self.grid = grid
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float64))
        self.register_buffer("omega", torch.as_tensor(omega, dtype=torch.float64))
        self.register_buffer("gravity", torch.as_tensor(gravity, dtype=torch.float64))
        self.register_buffer("havg", torch.as_tensor(havg, dtype=torch.float64))
        self.register_buffer("hamp", torch.as_tensor(hamp, dtype=torch.float64))
        self.sht = harmonics.RealSHT(
            nlat, nlon, lmax=lmax, mmax=mmax, grid=grid, csphase=False
        )
        self.isht = harmonics.InverseRealSHT(
            nlat, nlon, lmax=lmax, mmax=mmax, grid=grid, csphase=False
        )
        self.vsht = harmonics.RealVectorSHT(
            nlat, nlon, lmax=lmax, mmax=mmax, grid=grid, csphase=False
        )
        self.ivsht = harmonics.InverseRealVectorSHT(
            nlat, nlon, lmax=lmax, mmax=mmax, grid=grid, csphase=False
        )
        self.lmax = lmax or self.sht.lmax
        self.mmax = lmax or self.sht.mmax
        if self.grid == "legendre-gauss":
            cost, quad_weights = harmonics.quadrature.legendre_gauss_weights(
                self.nlat, -1, 1
            )
        elif self.grid == "lobatto":
            cost, quad_weights = harmonics.quadrature.lobatto_weights(self.nlat, -1, 1)
        elif self.grid == "equiangular":
            cost, quad_weights = harmonics.quadrature.clenshaw_curtiss_weights(
                self.nlat, -1, 1
            )
        quad_weights = quad_weights.reshape(-1, 1)
        lats = -torch.arcsin(cost)
        lons = _precompute_longitudes(self.nlon)
        self.lmax = self.sht.lmax
        self.mmax = self.sht.mmax
        l = torch.arange(0, self.lmax).reshape(self.lmax, 1).double()
        l = l.expand(self.lmax, self.mmax)
        lap = -l * (l + 1) / self.radius**2
        invlap = -(self.radius**2) / l / (l + 1)
        invlap[0] = 0.0
        coriolis = 2 * self.omega * torch.sin(lats).reshape(self.nlat, 1)
        hyperdiff = torch.exp(
            torch.asarray(-self.dt / 2 / 3600.0 * (lap / lap[-1, 0]) ** 4)
        )
        self.register_buffer("lats", lats)
        self.register_buffer("lons", lons)
        self.register_buffer("l", l)
        self.register_buffer("lap", lap)
        self.register_buffer("invlap", invlap)
        self.register_buffer("coriolis", coriolis)
        self.register_buffer("hyperdiff", hyperdiff)
        self.register_buffer("quad_weights", quad_weights)

    def grid2spec(self, ugrid):
        return self.sht(ugrid)

    def spec2grid(self, uspec):
        return self.isht(uspec)

    def vrtdivspec(self, ugrid):
        vrtdivspec = self.lap * self.radius * self.vsht(ugrid)
        return vrtdivspec

    def getuv(self, vrtdivspec):
        return self.ivsht(self.invlap * vrtdivspec / self.radius)

    def gethuv(self, uspec):
        hgrid = self.spec2grid(uspec[:1])
        uvgrid = self.getuv(uspec[1:])
        return torch.cat((hgrid, uvgrid), dim=-3)

    def potential_vorticity(self, uspec):
        ugrid = self.spec2grid(uspec)
        pvrt = (
            0.5
            * self.havg
            * self.gravity
            / self.omega
            * (ugrid[1] + self.coriolis)
            / ugrid[0]
        )
        return pvrt

    def dimensionless(self, uspec):
        uspec[0] = (uspec[0] - self.havg * self.gravity) / self.hamp / self.gravity
        uspec[1:] = uspec[1:] * self.radius / torch.sqrt(self.gravity * self.havg)
        return uspec

    def dudtspec(self, uspec):
        dudtspec = torch.zeros_like(uspec)
        ugrid = self.spec2grid(uspec)
        uvgrid = self.getuv(uspec[1:])
        tmp = uvgrid * (ugrid[1] + self.coriolis)
        tmpspec = self.vrtdivspec(tmp)
        dudtspec[2] = tmpspec[0]
        dudtspec[1] = -1 * tmpspec[1]
        tmp = uvgrid * ugrid[0]
        tmp = self.vrtdivspec(tmp)
        dudtspec[0] = -1 * tmp[1]
        tmpspec = self.grid2spec(ugrid[0] + 0.5 * (uvgrid[0] ** 2 + uvgrid[1] ** 2))
        dudtspec[2] = dudtspec[2] - self.lap * tmpspec
        return dudtspec

    def galewsky_initial_condition(self):
        device = self.lap.device
        umax = 80.0
        phi0 = torch.asarray(torch.pi / 7.0, device=device)
        phi1 = torch.asarray(0.5 * torch.pi - phi0, device=device)
        phi2 = 0.25 * torch.pi
        en = torch.exp(torch.asarray(-4.0 / (phi1 - phi0) ** 2, device=device))
        alpha = 1.0 / 3.0
        beta = 1.0 / 15.0
        lats, lons = torch.meshgrid(self.lats, self.lons)
        u1 = umax / en * torch.exp(1.0 / ((lats - phi0) * (lats - phi1)))
        ugrid = torch.where(
            torch.logical_and(lats < phi1, lats > phi0),
            u1,
            torch.zeros(self.nlat, self.nlon, device=device),
        )
        vgrid = torch.zeros((self.nlat, self.nlon), device=device)
        hbump = (
            self.hamp
            * torch.cos(lats)
            * torch.exp(-(((lons - torch.pi) / alpha) ** 2))
            * torch.exp(-((phi2 - lats) ** 2) / beta)
        )
        ugrid = torch.stack((ugrid, vgrid))
        vrtdivspec = self.vrtdivspec(ugrid)
        vrtdivgrid = self.spec2grid(vrtdivspec)
        tmp = ugrid * (vrtdivgrid + self.coriolis)
        tmpspec = self.vrtdivspec(tmp)
        tmpspec[1] = self.grid2spec(0.5 * torch.sum(ugrid**2, dim=0))
        phispec = (
            self.invlap * tmpspec[0]
            - tmpspec[1]
            + self.grid2spec(self.gravity * (self.havg + hbump))
        )
        uspec = torch.zeros(
            3, self.lmax, self.mmax, dtype=vrtdivspec.dtype, device=device
        )
        uspec[0] = phispec
        uspec[1:] = vrtdivspec
        return torch.tril(uspec)

    def random_initial_condition(self, mach=0.1) -> torch.Tensor:
        device = self.lap.device
        ctype = torch.complex128 if self.lap.dtype == torch.float64 else torch.complex64
        llimit = mlimit = 120
        uspec = torch.zeros(
            3, self.lmax, self.mmax, dtype=ctype, device=self.lap.device
        )
        uspec[:, :llimit, :mlimit] = torch.sqrt(
            torch.tensor(
                4 * torch.pi / llimit / (llimit + 1), device=device, dtype=ctype
            )
        ) * torch.randn_like(uspec[:, :llimit, :mlimit])
        uspec[0] = self.gravity * self.hamp * uspec[0]
        uspec[0, 0, 0] += (
            torch.sqrt(torch.tensor(4 * torch.pi, device=device, dtype=ctype))
            * self.havg
            * self.gravity
        )
        uspec[1:] = (
            mach * uspec[1:] * torch.sqrt(self.gravity * self.havg) / self.radius
        )
        return torch.tril(uspec)

    def timestep(self, uspec: torch.Tensor, nsteps: int) -> torch.Tensor:
        dudtspec = torch.zeros(
            3, 3, self.lmax, self.mmax, dtype=uspec.dtype, device=uspec.device
        )
        inew = 0
        inow = 1
        iold = 2
        for iter in range(nsteps):
            dudtspec[inew] = self.dudtspec(uspec)
            if iter == 0:
                dudtspec[inow] = dudtspec[inew]
                dudtspec[iold] = dudtspec[inew]
            elif iter == 1:
                dudtspec[iold] = dudtspec[inew]
            uspec = uspec + self.dt * (
                23.0 / 12.0 * dudtspec[inew]
                - 16.0 / 12.0 * dudtspec[inow]
                + 5.0 / 12.0 * dudtspec[iold]
            )
            uspec[1:] = self.hyperdiff * uspec[1:]
            inew = (inew - 1) % 3
            inow = (inow - 1) % 3
            iold = (iold - 1) % 3
        return uspec

    def integrate_grid(self, ugrid, dimensionless=False, polar_opt=0):
        dlon = 2 * torch.pi / self.nlon
        radius = 1 if dimensionless else self.radius
        if polar_opt > 0:
            out = torch.sum(
                ugrid[..., polar_opt:-polar_opt, :]
                * self.quad_weights[polar_opt:-polar_opt]
                * dlon
                * radius**2,
                dim=(-2, -1),
            )
        else:
            out = torch.sum(ugrid * self.quad_weights * dlon * radius**2, dim=(-2, -1))
        return out
