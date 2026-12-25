# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import random
import statistics
from pathlib import Path

import numpy as np
import torch

from .training import DYNAMIC_FIELDS, GRID, INPUT_FIELDS, STATIC_FIELDS, physical_fields


def lat_weights(data_root: Path, device: torch.device) -> torch.Tensor:
    lat = np.load(data_root / "lat.npy", allow_pickle=False)
    return (
        torch.from_numpy(np.cos(np.deg2rad(lat)).astype(np.float32))
        .view(1, 1, -1, 1)
        .to(device)
    )


def acc(
    pred: torch.Tensor, truth: torch.Tensor, clim: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    pred = pred - clim
    truth = truth - clim
    pred = pred - pred.mean(dim=(-1, -2), keepdim=True)
    truth = truth - truth.mean(dim=(-1, -2), keepdim=True)
    num = (weights * pred * truth).sum(dim=(-1, -2))
    den = torch.sqrt(
        (weights * pred.square()).sum(dim=(-1, -2))
        * (weights * truth.square()).sum(dim=(-1, -2))
    ).clamp_min(1e-12)
    return num / den


def wrmse(
    pred: torch.Tensor, truth: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    normalized = weights / weights.mean()
    return torch.sqrt((normalized * (pred - truth).square()).mean(dim=(-1, -2)))


def rel_l2(
    pred: torch.Tensor, truth: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    return torch.sqrt(
        (weights * (pred - truth).square()).sum(dim=(-1, -2))
        / (weights * truth.square()).sum(dim=(-1, -2)).clamp_min(1e-08)
    ).mean(dim=1)


def candidates(
    paths: list[Path], max_step: int, count: int, seed: int
) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            n = int(np.asarray(z[DYNAMIC_FIELDS[0]]).shape[0])
        rows.extend(((path, start) for start in range(max(0, n - max_step))))
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:count]


@torch.no_grad()
def evaluate_model(model, starts, means, stds, data_root, device, checkpoints):
    model.eval()
    if hasattr(model, "base_model"):
        model.base_model.eval()
    weights = lat_weights(data_root, device)
    with np.load(data_root / "test" / "climatology.npz", allow_pickle=False) as z:
        clim = np.concatenate(
            [
                np.asarray(z[name], dtype=np.float32).reshape(1, *GRID)
                for name in DYNAMIC_FIELDS
            ],
            axis=0,
        )
    clim = torch.from_numpy(clim).to(device).view(1, -1, *GRID)
    means_d = means[len(STATIC_FIELDS) :].to(device).view(1, -1, 1, 1)
    stds_d = stds[len(STATIC_FIELDS) :].to(device).view(1, -1, 1, 1)
    out = {str(k): {"relative_l2": [], "wrmse": [], "acc": []} for k in checkpoints}
    for path, start in starts:
        with np.load(path, allow_pickle=False) as z:
            data = {
                name: np.asarray(z[name], dtype=np.float32) for name in INPUT_FIELDS
            }
        state, _ = physical_fields(data, start, 6, means.numpy(), stds.numpy())
        state = state.unsqueeze(0).to(device)
        for step in range(1, max(checkpoints) + 1):
            pred_norm = (
                model.prediction(state)
                if hasattr(model, "prediction")
                else model(state)[1]
            )
            state = torch.cat((state[:, : len(STATIC_FIELDS)], pred_norm), dim=1)
            if step not in checkpoints:
                continue
            truth = (
                torch.from_numpy(
                    np.concatenate(
                        [data[name][start + step * 6] for name in DYNAMIC_FIELDS],
                        axis=0,
                    )
                )
                .to(device)
                .unsqueeze(0)
            )
            pred = pred_norm * stds_d + means_d
            out[str(step)]["relative_l2"].append(
                float(rel_l2(pred, truth, weights).item())
            )
            out[str(step)]["wrmse"].append(
                wrmse(pred, truth, weights).squeeze(0).detach().cpu().numpy()
            )
            out[str(step)]["acc"].append(
                acc(pred, truth, clim, weights).squeeze(0).detach().cpu().numpy()
            )
    for key in out:
        out[key]["relative_l2"] = np.asarray(out[key]["relative_l2"], dtype=np.float64)
        out[key]["wrmse"] = np.asarray(out[key]["wrmse"], dtype=np.float64)
        out[key]["acc"] = np.asarray(out[key]["acc"], dtype=np.float64)
    return out


def family_acc(values: list[float]) -> dict[str, float]:
    if len(values) != 24:
        raise ValueError(f"expected 24 ACC channels, found {len(values)}")
    families = {
        "2T": values[0],
        "10U": values[1],
        "10V": values[2],
        "U-Avg": statistics.fmean(values[3:10]),
        "V-Avg": statistics.fmean(values[10:17]),
        "T-Avg": statistics.fmean(values[17:24]),
    }
    families["Average"] = statistics.fmean(families.values())
    return families
