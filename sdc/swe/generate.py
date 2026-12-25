# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import batched
from .pde_dataset import PdeDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    cpu_state = state["torch"]
    if not isinstance(cpu_state, torch.Tensor):
        cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8)
    torch.set_rng_state(cpu_state.detach().cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(
            [
                value.detach().cpu()
                if isinstance(value, torch.Tensor)
                else torch.as_tensor(value, dtype=torch.uint8)
                for value in state["cuda"]
            ]
        )


def atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def expected_bytes(args: argparse.Namespace) -> dict[str, int]:
    points = 3 * args.resolution[0] * args.resolution[1]
    pair_bytes = 2 * points * 4
    train = args.epochs * args.train_examples * pair_bytes
    validation = args.epochs * args.val_examples * pair_bytes
    test = args.test_examples * (args.test_hours + 1) * points * 4
    return {
        "train": train,
        "validation": validation,
        "test": test,
        "total": train + validation + test,
    }


def make_dataset(args: argparse.Namespace, device: torch.device) -> PdeDataset:
    return PdeDataset(
        dt=args.model_step_seconds,
        nsteps=args.solver_substeps,
        dims=tuple(args.resolution),
        grid="equiangular",
        num_examples=args.train_examples,
        device=device,
        normalize=True,
    )


@torch.inference_mode()
def generate_test_trajectories(
    dataset: PdeDataset, count: int, hours: int, solver_batch_size: int
) -> torch.Tensor:
    if count <= 0 or hours <= 0:
        raise ValueError("test count and hours must be positive")
    solver = dataset.solver
    mean = dataset.inp_mean
    std = torch.sqrt(dataset.inp_var)
    steps = dataset.nsteps
    chunks: list[torch.Tensor] = []
    for start in range(0, count, solver_batch_size):
        batch = min(solver_batch_size, count - start)
        spectral = torch.stack(
            [solver.random_initial_condition(mach=0.2) for _ in range(batch)], dim=0
        )
        states = [((solver.spec2grid(spectral).float() - mean) / std).cpu()]
        for _ in range(hours):
            spectral = batched.batched_timestep(solver, spectral, steps)
            if not torch.isfinite(spectral).all():
                raise FloatingPointError("test trajectory became non-finite")
            state = (solver.spec2grid(spectral).float() - mean) / std
            states.append(state.cpu())
        chunks.append(torch.stack(states, dim=1).contiguous())
        print(
            f"test trajectories: {min(start + batch, count):03d}/{count:03d}",
            flush=True,
        )
    return torch.cat(chunks, dim=0).contiguous()


def shard_path(root: Path, split: str, epoch: int) -> Path:
    return root / split / f"{split}_epoch_{epoch:03d}.pt"


def epoch_seed(data_seed: int, epoch: int, split: str) -> int:
    split_offset = 0 if split == "train" else 500000000
    return int((data_seed + split_offset + epoch * 1000003) % (2**32 - 1))


def generate(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train").mkdir(exist_ok=True)
    (args.output_dir / "validation").mkdir(exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    print(f"device={device}; output={args.output_dir}", flush=True)
    print(f"expected raw tensor bytes={expected_bytes(args)}", flush=True)
    seed_everything(args.data_seed)
    dataset = make_dataset(args, device)
    mean = dataset.inp_mean.detach().cpu().float().contiguous()
    std = torch.sqrt(dataset.inp_var).detach().cpu().float().contiguous()
    print(f"normalization mean={mean.flatten().tolist()}", flush=True)
    print(f"normalization std={std.flatten().tolist()}", flush=True)
    saved_rng = capture_rng_state()
    difference = batched.verify_against_single_step(
        dataset.solver, batch_size=min(2, args.solver_batch_size), nsteps=2
    )
    restore_rng_state(saved_rng)
    print(f"batched solver preflight max_abs_difference={difference:.3e}", flush=True)
    started = time.perf_counter()
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        train_path = shard_path(args.output_dir, "train", epoch)
        val_path = shard_path(args.output_dir, "validation", epoch)
        if not (args.resume and train_path.is_file()):
            seed_everything(epoch_seed(args.data_seed, epoch, "train"))
            train_inputs, train_targets = batched.generate_epoch_tensors(
                dataset, args.train_examples, args.solver_batch_size
            )
            atomic_torch_save(
                {
                    "inputs": train_inputs,
                    "targets": train_targets,
                    "epoch": epoch,
                    "split": "train",
                },
                train_path,
            )
            print(
                f"saved train epoch {epoch:03d}/{args.epochs}: {train_path.stat().st_size / 1024**3:.3f} GiB",
                flush=True,
            )
        else:
            print(f"reusing {train_path}", flush=True)
        if not (args.resume and val_path.is_file()):
            seed_everything(epoch_seed(args.data_seed, epoch, "validation"))
            val_inputs, val_targets = batched.generate_epoch_tensors(
                dataset, args.val_examples, args.solver_batch_size
            )
            atomic_torch_save(
                {
                    "inputs": val_inputs,
                    "targets": val_targets,
                    "epoch": epoch,
                    "split": "validation",
                },
                val_path,
            )
            print(
                f"saved validation epoch {epoch:03d}/{args.epochs}: {val_path.stat().st_size / 1024**2:.1f} MiB",
                flush=True,
            )
        else:
            print(f"reusing {val_path}", flush=True)
        train_records.append(
            {"epoch": epoch, "path": str(train_path.relative_to(args.output_dir))}
        )
        val_records.append(
            {"epoch": epoch, "path": str(val_path.relative_to(args.output_dir))}
        )
    test_path = args.output_dir / "test_trajectories.pt"
    if not (args.resume and test_path.is_file()):
        seed_everything(args.test_seed)
        test = generate_test_trajectories(
            dataset, args.test_examples, args.test_hours, args.solver_batch_size
        )
        atomic_torch_save(
            {"trajectories": test, "split": "test", "hours": args.test_hours}, test_path
        )
        print(
            f"saved test trajectories: {test_path.stat().st_size / 1024**3:.3f} GiB",
            flush=True,
        )
    else:
        print(f"reusing {test_path}", flush=True)
    manifest = {
        "status": "complete",
        "scope": "fixed SWE cache",
        "protocol": {
            "resolution": list(args.resolution),
            "train_grid": "equiangular",
            "model_step_seconds": args.model_step_seconds,
            "solver_substeps": args.solver_substeps,
            "solver_step_seconds": args.model_step_seconds / args.solver_substeps,
            "epochs": args.epochs,
            "train_examples_per_epoch": args.train_examples,
            "validation_examples_per_epoch": args.val_examples,
            "test_examples": args.test_examples,
            "test_hours": args.test_hours,
            "initial_condition": "random, mach=0.2",
            "normalization": "PdeDataset inp_mean and sqrt(inp_var), one shared training seed",
            "data_seed": args.data_seed,
            "epoch_seed_scheme": "(data_seed + split_offset + epoch*1000003) mod (2^32-1)",
            "test_seed": args.test_seed,
            "solver_batch_size": args.solver_batch_size,
            "dtype": "float32 normalized grid tensors",
        },
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "preflight": {"batched_vs_single_max_abs_difference": difference},
        "expected_raw_tensor_bytes": expected_bytes(args),
        "train_shards": train_records,
        "validation_shards": val_records,
        "test_file": "test_trajectories.pt",
        "generation_seconds": time.perf_counter() - started,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    hashes: dict[str, str] = {}
    for record in train_records + val_records:
        path = args.output_dir / record["path"]
        hashes[record["path"]] = sha256(path)
    hashes["test_trajectories.pt"] = sha256(test_path)
    manifest["sha256"] = hashes
    manifest["total_bytes_on_disk"] = sum(
        ((args.output_dir / relative).stat().st_size for relative in hashes)
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"complete manifest: {manifest_path}", flush=True)
    print(f"total bytes on disk: {manifest['total_bytes_on_disk']}", flush=True)
    return manifest_path
