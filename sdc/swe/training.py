# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .pde_dataset import PdeDataset

RESOLUTION = (128, 256)


def spherical_relative_mre(
    solver: Any, prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    integrated_error = solver.integrate_grid(
        (prediction - target) ** 2, dimensionless=True
    )
    integrated_target = solver.integrate_grid(target**2, dimensionless=True)
    relative = integrated_error / integrated_target.clamp_min(1e-12)
    return torch.sqrt(relative.clamp_min(0.0)).mean()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_manifest(cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"fixed cache manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"fixed cache is not marked complete: {path}")
    protocol = manifest.get("protocol", {})
    if tuple(protocol.get("resolution", ())) != RESOLUTION:
        raise ValueError("fixed cache resolution is not 128x256")
    if int(protocol.get("solver_substeps", -1)) != 60:
        raise ValueError("fixed cache is not the 60-substep protocol")
    if int(protocol.get("train_examples_per_epoch", -1)) != 256:
        raise ValueError("fixed cache does not contain 256 training examples per epoch")
    return manifest


def make_loss_solver(device: torch.device) -> PdeDataset:
    return PdeDataset(
        dt=3600,
        nsteps=60,
        dims=RESOLUTION,
        grid="equiangular",
        num_examples=1,
        device=device,
        normalize=False,
    )


def load_normalization(manifest: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    values = manifest["normalization"]
    mean = torch.tensor(values["mean"], dtype=torch.float32)
    std = torch.tensor(values["std"], dtype=torch.float32)
    return (mean, std)


def load_epoch_loader(
    cache_dir: Path, split: str, epoch: int, batch_size: int, seed: int, shuffle: bool
) -> DataLoader:
    path = cache_dir / split / f"{split}_epoch_{epoch:03d}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing fixed-cache shard: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    inputs = payload["inputs"].contiguous()
    targets = payload["targets"].contiguous()
    if inputs.ndim != 4 or targets.shape != inputs.shape:
        raise ValueError(f"invalid {split} shard shape in {path}")
    generator = torch.Generator().manual_seed(seed + epoch)
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


def check_batch_shape(loader: DataLoader) -> None:
    inputs, targets = next(iter(loader))
    expected = (3, *RESOLUTION)
    if tuple(inputs.shape[1:]) != expected or targets.shape != inputs.shape:
        raise ValueError(
            f"cache batch has inputs={tuple(inputs.shape)}, targets={tuple(targets.shape)}, expected [B,{expected[0]},{expected[1]},{expected[2]}]"
        )


def train_cached(
    model: nn.Module,
    model_name: str,
    cache_dir: Path,
    output_dir: Path,
    epochs: int,
    train_examples: int,
    val_examples: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    solver: PdeDataset,
    cache_epochs: int,
    resume: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = solver.device
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise ValueError(f"{model_name} has no trainable parameters")
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    history: dict[str, Any] = {
        "train_mre": [],
        "val_mre": [],
        "epoch_seconds": [],
        "data_load_seconds": [],
        "optimization_seconds": [],
        "cache_epoch_used": [],
    }
    best_val = float("inf")
    best_epoch = -1
    start_epoch = 1
    latest_path = output_dir / "training_latest.pt"
    if resume and latest_path.is_file():
        payload = torch.load(latest_path, map_location=device, weights_only=True)
        if payload.get("model_name") != model_name:
            raise ValueError("resume checkpoint belongs to another model")
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        history = payload["history"]
        best_val = float(payload["best_val"])
        best_epoch = int(payload["best_epoch"])
        start_epoch = int(payload["epoch"]) + 1
        print(f"[{model_name}] resuming at epoch {start_epoch}", flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        cache_epoch = (epoch - 1) % cache_epochs + 1
        load_started = time.perf_counter()
        train_loader = load_epoch_loader(
            cache_dir, "train", cache_epoch, batch_size, seed + 10000, shuffle=True
        )
        val_loader = load_epoch_loader(
            cache_dir,
            "validation",
            cache_epoch,
            min(batch_size, val_examples),
            seed + 20000,
            shuffle=False,
        )
        load_seconds = time.perf_counter() - load_started
        check_batch_shape(train_loader)
        model.train()
        train_sum = 0.0
        train_count = 0
        optimization_started = time.perf_counter()
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = spherical_relative_mre(solver.solver, prediction, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{model_name} training loss is non-finite")
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach()) * inputs.shape[0]
            train_count += inputs.shape[0]
        optimization_seconds = time.perf_counter() - optimization_started
        model.eval()
        val_sum = 0.0
        val_count = 0
        with torch.inference_mode():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                loss = spherical_relative_mre(solver.solver, model(inputs), targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"{model_name} validation loss is non-finite"
                    )
                val_sum += float(loss) * inputs.shape[0]
                val_count += inputs.shape[0]
        train_value = train_sum / train_count
        val_value = val_sum / val_count
        epoch_seconds = time.perf_counter() - epoch_started
        history["train_mre"].append(train_value)
        history["val_mre"].append(val_value)
        history["epoch_seconds"].append(epoch_seconds)
        history["data_load_seconds"].append(load_seconds)
        history["optimization_seconds"].append(optimization_seconds)
        history["cache_epoch_used"].append(cache_epoch)
        if val_value < best_val:
            best_val = val_value
            best_epoch = epoch
        payload = {
            "epoch": epoch,
            "model_name": model_name,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_val": best_val,
            "best_epoch": best_epoch,
        }
        atomic_torch_save(payload, latest_path)
        if best_epoch == epoch:
            atomic_torch_save(payload, output_dir / "best.pt")
        print(
            f"[{model_name}] epoch {epoch:03d}/{epochs}: train={train_value:.6e}; val={val_value:.6e}; optimization_s={optimization_seconds:.2f}; epoch_s={epoch_seconds:.2f}",
            flush=True,
        )
    history["wall_seconds_this_invocation"] = time.perf_counter() - started
    history["best_epoch"] = best_epoch
    history["best_val_mre"] = best_val
    history["parameter_count"] = sum(
        (parameter.numel() for parameter in model.parameters())
    )
    history["trainable_parameter_count"] = sum(
        (
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )
    history["cache_epochs"] = cache_epochs
    history["effective_batch_size"] = batch_size
    return history


@torch.inference_mode()
def evaluate_cached(
    model: nn.Module,
    test_path: Path,
    solver: PdeDataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    rollout_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(test_path, map_location="cpu", weights_only=True)
    truth = payload["trajectories"]
    if truth.ndim != 5 or truth.shape[2:] != (3, *RESOLUTION):
        raise ValueError(f"invalid cached test shape: {tuple(truth.shape)}")
    if rollout_steps >= truth.shape[1]:
        raise ValueError("test cache does not contain enough rollout steps")
    model.eval()
    all_values: list[list[torch.Tensor]] = [[] for _ in range(rollout_steps)]
    all_channels: list[list[torch.Tensor]] = [[] for _ in range(rollout_steps)]
    batch_size = 8
    for start in range(0, truth.shape[0], batch_size):
        target_sequence = truth[start : start + batch_size].to(device)
        prediction = target_sequence[:, 0]
        for lead in range(1, rollout_steps + 1):
            prediction = model(prediction)
            target = target_sequence[:, lead]
            physical_prediction = prediction * std.to(device) + mean.to(device)
            physical_target = target * std.to(device) + mean.to(device)
            integrated_error = solver.solver.integrate_grid(
                (physical_prediction - physical_target).square(), dimensionless=True
            )
            integrated_target = solver.solver.integrate_grid(
                physical_target.square(), dimensionless=True
            )
            channels = torch.sqrt(
                (integrated_error / integrated_target.clamp_min(1e-12)).clamp_min(0.0)
            )
            all_channels[lead - 1].append(channels.cpu())
            all_values[lead - 1].append(channels.mean(dim=1).cpu())
    rows = []
    for lead in range(rollout_steps):
        lead_values = torch.cat(all_values[lead], dim=0)
        lead_channels = torch.cat(all_channels[lead], dim=0)
        rows.append(
            {
                "hour": lead + 1,
                "mre_mean": float(lead_values.mean()),
                "mre_std": float(lead_values.std(unbiased=True)),
                "H_mre_mean": float(lead_channels[:, 0].mean()),
                "V_mre_mean": float(lead_channels[:, 1].mean()),
                "D_mre_mean": float(lead_channels[:, 2].mean()),
            }
        )
    return {
        "horizons": rows,
        "mre_5h": rows[4] if rollout_steps >= 5 else None,
        "mre_10h": rows[9] if rollout_steps >= 10 else None,
        "mean_step_mre": float(sum((row["mre_mean"] for row in rows)) / len(rows)),
        "per_example_mre_by_hour": [
            torch.cat(values, dim=0).tolist() for values in all_values
        ],
        "test_examples": int(truth.shape[0]),
        "rollout_steps": rollout_steps,
        "test_source": str(test_path),
    }


def write_stage_result(
    output_dir: Path,
    model_name: str,
    training: dict[str, Any],
    evaluation: dict[str, Any],
    base_checkpoint: str | None,
) -> None:
    payload = {
        "model": model_name,
        "training": training,
        "evaluation": evaluation,
        "base_checkpoint": base_checkpoint,
    }
    (output_dir / "result.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
