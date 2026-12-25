# SPDX-License-Identifier: BSD-3-Clause

import argparse
import json
from pathlib import Path

import torch

from . import training
from .generate import generate
from .model import SDC, build_base


def validate_cache(cache, data):
    manifest = training.read_manifest(cache)
    protocol = manifest["protocol"]
    aliases = {
        "train_examples": "train_examples_per_epoch",
        "val_examples": "validation_examples_per_epoch",
    }
    for key, value in data.items():
        if protocol.get(aliases.get(key, key)) != value:
            raise ValueError(f"Cache protocol mismatch for {key}")
    return manifest


def prepare(cache, data, resume):
    if (cache / "manifest.json").exists():
        validate_cache(cache, data)
        print(f"Using completed cache at {cache}")
        return
    spec = cache / "settings.json"
    if cache.exists() and any(cache.iterdir()):
        if not resume or not spec.exists() or json.loads(spec.read_text()) != data:
            raise ValueError(
                "Choose an empty cache directory or resume the same configuration."
            )
    cache.mkdir(parents=True, exist_ok=True)
    spec.write_text(json.dumps(data, indent=2))
    generate(argparse.Namespace(**data, output_dir=cache, resume=resume))


def run(args, cfg):
    manifest = validate_cache(args.cache, cfg["data"])
    if not torch.cuda.is_available():
        raise RuntimeError("SWE training and evaluation require a CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    mean, std = training.load_normalization(manifest)
    solver = training.make_loss_solver(device)
    base_path = args.output / "gsno" / "best.pt"
    stages = {"gsno": cfg["gsno_epochs"], "sdc": cfg["sdc_epochs"]}
    if args.extended:
        stages["gsno_60e"] = cfg["gsno_extended_epochs"]
    args.output.mkdir(parents=True, exist_ok=True)
    settings = args.output / "settings.json"
    if settings.exists() and json.loads(settings.read_text()) != cfg:
        raise ValueError("Configuration changed. Use a fresh output directory.")
    if args.action == "train":
        settings.write_text(json.dumps(cfg, indent=2))
    lines = ["| Model | Best epoch | 5 h MRE | 10 h MRE |", "|---|---:|---:|---:|"]
    data = cfg["data"]
    for name, epochs in stages.items():
        output = args.output / name
        seed = cfg["sdc_seed"] if name == "sdc" else cfg["gsno_seed"]
        training.seed_everything(seed)
        model = build_base(device, base_path if name == "sdc" else None)
        if name == "sdc":
            model = SDC(
                model,
                current_rank=cfg["current_rank"],
                spectral_rank=cfg["spectral_rank"],
            ).to(device)
        if args.action == "train":
            history = training.train_cached(
                model,
                name,
                args.cache,
                output,
                epochs,
                data["train_examples"],
                data["val_examples"],
                cfg["batch_size"],
                cfg["learning_rate"],
                seed,
                solver,
                data["epochs"],
                True,
            )
            history.update(seed=seed, data_protocol="fixed epoch shards")
        else:
            result = output / "result.json"
            history = (
                json.loads(result.read_text())["training"]
                if result.exists()
                else {"seed": seed}
            )
        payload = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model_state"])
        history["best_epoch"] = payload["best_epoch"]
        metrics = training.evaluate_cached(
            model,
            args.cache / "test_trajectories.pt",
            solver,
            mean,
            std,
            data["test_hours"],
            device,
        )
        if metrics["test_examples"] != data["test_examples"]:
            raise ValueError("Test trajectory count differs from the cache manifest")
        training.write_stage_result(
            output, name, history, metrics, str(base_path) if name == "sdc" else None
        )
        lines.append(
            f"| {name} | {history['best_epoch']} | {metrics['mre_5h']['mre_mean']:.6f} | {metrics['mre_10h']['mre_mean']:.6f} |"
        )
        del model, payload
        torch.cuda.empty_cache()
    summary = "\n".join(lines) + "\n"
    (args.output / "summary.md").write_text(summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(
        description="SWE calibration with a fixed trajectory cache."
    )
    parser.add_argument("action", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/swe.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/swe"))
    parser.add_argument("--output", type=Path, default=Path("runs/swe"))
    parser.add_argument(
        "--extended", action="store_true", help="Include the 60-epoch GSNO comparison."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue an incomplete cache build."
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    data = cfg["data"]
    if (
        data["train_examples"] != 256
        or data["resolution"] != [128, 256]
        or data["model_step_seconds"] != 3600
        or data["solver_substeps"] != 60
        or data["test_hours"] != 10
    ):
        raise ValueError(
            "Use 256 training examples per epoch and the 128 x 256, 60-substep, 10-hour SWE protocol"
        )
    if args.action == "prepare":
        prepare(args.cache, data, args.resume)
    else:
        run(args, cfg)


if __name__ == "__main__":
    main()
