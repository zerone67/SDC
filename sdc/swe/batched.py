# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any

import torch


def _batched_dudtspec(solver: Any, states: torch.Tensor) -> torch.Tensor:
    derivatives = torch.zeros_like(states)
    grid = solver.spec2grid(states)
    velocity = solver.getuv(states[:, 1:])
    flux = velocity * (grid[:, 1:2] + solver.coriolis)
    flux_spec = solver.vrtdivspec(flux)
    derivatives[:, 2] = flux_spec[:, 0]
    derivatives[:, 1] = -flux_spec[:, 1]
    mass_flux = velocity * grid[:, 0:1]
    mass_flux_spec = solver.vrtdivspec(mass_flux)
    derivatives[:, 0] = -mass_flux_spec[:, 1]
    kinetic = solver.grid2spec(
        grid[:, 0:1] + 0.5 * (velocity[:, 0:1] ** 2 + velocity[:, 1:2] ** 2)
    )
    derivatives[:, 2] = derivatives[:, 2] - solver.lap * kinetic[:, 0]
    return derivatives


@torch.inference_mode()
def batched_timestep(solver: Any, states: torch.Tensor, nsteps: int) -> torch.Tensor:
    if states.ndim != 4 or states.shape[1] != 3:
        raise ValueError(
            f"states must have shape [batch, 3, lmax, mmax], got {tuple(states.shape)}"
        )
    batch_size = states.shape[0]
    derivatives = torch.zeros(
        batch_size,
        3,
        3,
        solver.lmax,
        solver.mmax,
        dtype=states.dtype,
        device=states.device,
    )
    newest, previous, oldest = (0, 1, 2)
    for iteration in range(nsteps):
        derivatives[:, newest] = _batched_dudtspec(solver, states)
        if iteration == 0:
            derivatives[:, previous] = derivatives[:, newest]
            derivatives[:, oldest] = derivatives[:, newest]
        elif iteration == 1:
            derivatives[:, oldest] = derivatives[:, newest]
        states = states + solver.dt * (
            23.0 / 12.0 * derivatives[:, newest]
            - 16.0 / 12.0 * derivatives[:, previous]
            + 5.0 / 12.0 * derivatives[:, oldest]
        )
        states[:, 1:] = solver.hyperdiff * states[:, 1:]
        newest = (newest - 1) % 3
        previous = (previous - 1) % 3
        oldest = (oldest - 1) % 3
    return states


@torch.inference_mode()
def generate_epoch_tensors(
    dataset: Any, num_examples: int, solver_batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if num_examples <= 0:
        raise ValueError("num_examples must be positive")
    if solver_batch_size <= 0:
        raise ValueError("solver_batch_size must be positive")
    solver = dataset.solver
    mean = dataset.inp_mean
    std = torch.sqrt(dataset.inp_var)
    input_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    for start in range(0, num_examples, solver_batch_size):
        count = min(solver_batch_size, num_examples - start)
        states = torch.stack(
            [solver.random_initial_condition(mach=0.2) for _ in range(count)], dim=0
        )
        targets = batched_timestep(solver, states, dataset.nsteps)
        inputs_grid = solver.spec2grid(states).float()
        targets_grid = solver.spec2grid(targets).float()
        input_chunks.append(((inputs_grid - mean) / std).cpu())
        target_chunks.append(((targets_grid - mean) / std).cpu())
    inputs = torch.cat(input_chunks, dim=0).contiguous()
    targets = torch.cat(target_chunks, dim=0).contiguous()
    if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise FloatingPointError("batched solver generated a non-finite sample")
    return (inputs, targets)


def verify_against_single_step(
    solver: Any,
    batch_size: int = 2,
    nsteps: int = 2,
    atol: float = 0.01,
    rtol: float = 1e-06,
) -> float:
    states = torch.stack(
        [solver.random_initial_condition(mach=0.2) for _ in range(batch_size)], dim=0
    )
    expected = torch.stack(
        [solver.timestep(state.clone(), nsteps) for state in states], dim=0
    )
    actual = batched_timestep(solver, states.clone(), nsteps)
    difference = float((actual - expected).abs().max().detach().cpu())
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(
            f"batched solver does not match single-state solver: max_abs_difference={difference:.3e}"
        )
    return difference
