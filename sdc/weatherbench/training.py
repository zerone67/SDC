# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import multiprocessing as mp
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from sdc._harmonics import quadrature as harmonics

from .backbone import SHNet_GSNO

STATIC_FIELDS = ("land_sea_mask", "orography", "lattitude")
SURFACE_FIELDS = (
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)
LEVELS = (50, 250, 500, 600, 700, 850, 925)
DYNAMIC_FIELDS = SURFACE_FIELDS + tuple(
    (
        f"{kind}_{level}"
        for kind in ("u_component_of_wind", "v_component_of_wind", "temperature")
        for level in LEVELS
    )
)
INPUT_FIELDS = STATIC_FIELDS + DYNAMIC_FIELDS
GRID = (32, 64)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def shard_paths(root: Path, split: str, limit: int) -> list[Path]:
    paths = sorted(
        (
            path
            for path in (root / split).glob("*.npz")
            if "climatology" not in path.name
        )
    )
    if not paths:
        raise FileNotFoundError(f"no NPZ shards found in {root / split}")
    if limit <= 0 or limit >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, num=limit, dtype=np.int64)
    return [paths[int(index)] for index in np.unique(indices)]


def load_stats(root: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(root / "normalize_mean.npz", allow_pickle=False) as mean_file:
        with np.load(root / "normalize_std.npz", allow_pickle=False) as std_file:
            mean = np.concatenate(
                [np.asarray(mean_file[name]).reshape(-1) for name in INPUT_FIELDS]
            )
            std = np.concatenate(
                [np.asarray(std_file[name]).reshape(-1) for name in INPUT_FIELDS]
            )
    if mean.size != len(INPUT_FIELDS) or std.size != len(INPUT_FIELDS):
        raise ValueError(
            f"unexpected normalization sizes: mean={mean.size}, std={std.size}"
        )
    std = np.maximum(std, 1e-06)
    return (
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(std.astype(np.float32)),
    )


class ShardWindowDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        paths: list[Path],
        means: torch.Tensor,
        stds: torch.Tensor,
        step: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.paths = paths
        self.dynamic_means = means[len(STATIC_FIELDS) :].numpy().reshape(1, -1, 1, 1)
        self.dynamic_stds = stds[len(STATIC_FIELDS) :].numpy().reshape(1, -1, 1, 1)
        self.step = step
        self.seed = seed
        self.shuffle = shuffle
        self.lengths: dict[Path, int] = {}
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                length = int(np.asarray(data[DYNAMIC_FIELDS[0]]).shape[0])
            self.lengths[path] = length
        with np.load(paths[0], allow_pickle=False) as data:
            static = np.concatenate(
                [np.asarray(data[name][0], dtype=np.float32) for name in STATIC_FIELDS]
            )
        static_means = means[: len(STATIC_FIELDS)].numpy().reshape(-1, 1, 1)
        static_stds = stds[: len(STATIC_FIELDS)].numpy().reshape(-1, 1, 1)
        self.static = torch.from_numpy((static - static_means) / static_stds)
        self._epoch = mp.Value("q", 0)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return sum((length - self.step for length in self.lengths.values()))

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        worker_count = worker.num_workers if worker is not None else 1
        paths = list(self.paths[worker_id::worker_count])
        rng = np.random.default_rng(
            self.seed + 1009 * worker_id + 1000003 * self._epoch.value
        )
        if self.shuffle:
            rng.shuffle(paths)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                dynamic = np.concatenate(
                    [
                        np.asarray(data[name], dtype=np.float32)
                        for name in DYNAMIC_FIELDS
                    ],
                    axis=1,
                )
            dynamic = (dynamic - self.dynamic_means) / self.dynamic_stds
            dynamic = torch.from_numpy(dynamic)
            starts = np.arange(dynamic.shape[0] - self.step)
            if self.shuffle:
                rng.shuffle(starts)
            for start in starts:
                current = torch.cat((self.static, dynamic[int(start)]), dim=0)
                target = dynamic[int(start) + self.step]
                yield (current, target)


def build_model() -> SHNet_GSNO:
    return SHNet_GSNO(
        img_size=GRID,
        scale_factor=2,
        in_chans=len(INPUT_FIELDS),
        out_chans=len(DYNAMIC_FIELDS),
    )


_SPHERE_WEIGHT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def loss_fn(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    key = (str(prediction.device), prediction.dtype)
    weights = _SPHERE_WEIGHT_CACHE.get(key)
    if weights is None:
        height = prediction.shape[-2]
        quadrature = torch.as_tensor(
            harmonics.legendre_gauss_weights(height, -1, 1)[1],
            device=prediction.device,
            dtype=prediction.dtype,
        )
        jacobian = torch.cos(
            torch.linspace(
                -torch.pi / 2,
                torch.pi / 2,
                height,
                device=prediction.device,
                dtype=prediction.dtype,
            )
        )
        weights = torch.abs(quadrature * jacobian).view(1, 1, height, 1)
        _SPHERE_WEIGHT_CACHE[key] = weights
    numerator = (weights * (prediction - target).square()).sum(dim=(-1, -2))
    denominator = (weights * target.square()).sum(dim=(-1, -2)).clamp_min(1e-08)
    return torch.sqrt(numerator / denominator).mean()


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16-mixed":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    precision: str,
    label: str,
    log_every: int,
) -> float:
    training = optimizer is not None
    model.train(training)
    if hasattr(model, "base_model"):
        model.base_model.eval()
    total = 0.0
    count = 0
    started = time.perf_counter()
    for batch_index, (current, target) in enumerate(loader, start=1):
        current = current.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with autocast_context(device, precision):
                if hasattr(model, "prediction"):
                    prediction = model.prediction(current)
                else:
                    prediction = model(current)[1]
                loss = loss_fn(prediction, target)
            if training:
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * current.shape[0]
        count += current.shape[0]
        if log_every > 0 and batch_index % log_every == 0:
            elapsed = time.perf_counter() - started
            print(
                f"{label} batch={batch_index} samples={count} loss={total / count:.6f} samples_per_second={count / elapsed:.1f}",
                flush=True,
            )
    return total / max(count, 1)


def make_loader(dataset: IterableDataset, batch_size: int, workers: int) -> DataLoader:
    options = {}
    if workers > 0:
        options = {"persistent_workers": True, "prefetch_factor": 2}
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        **options,
    )


def set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)


def physical_fields(
    data: dict[str, np.ndarray],
    start: int,
    step: int,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    current = np.concatenate([data[name][start] for name in INPUT_FIELDS], axis=0)
    target = np.concatenate(
        [data[name][start + step] for name in DYNAMIC_FIELDS], axis=0
    )
    current = (current - means[:, None, None]) / stds[:, None, None]
    target = target.astype(np.float32, copy=False)
    return (torch.from_numpy(current.astype(np.float32)), torch.from_numpy(target))
