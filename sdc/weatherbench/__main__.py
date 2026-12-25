# SPDX-License-Identifier: BSD-3-Clause

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from . import training as train
from .metrics import candidates, evaluate_model, family_acc
from .model import SDC


def fit(model, name, loaders, device, cfg, output):
    params = model.adaptation_parameters() if name == "sdc" else model.parameters()
    optimizer = torch.optim.Adam(
        params, lr=cfg["learning_rate"], betas=tuple(cfg["betas"])
    )
    best, best_epoch = math.inf, 0
    path = output / f"{name}.pt"
    history = []
    for epoch in range(1, cfg[f"{name}_epochs"] + 1):
        train.set_loader_epoch(
            loaders["train"], epoch + (1_000_000 if name == "sdc" else 0)
        )
        loss = train.run_epoch(
            model, loaders["train"], device, optimizer, "32", name, 200
        )
        val = train.run_epoch(model, loaders["val"], device, None, "32", name, 0)
        if not (math.isfinite(loss) and math.isfinite(val)):
            raise FloatingPointError(f"{name} loss is non-finite at epoch {epoch}")
        print(f"{name} epoch={epoch} train={loss:.6f} val={val:.6f}", flush=True)
        history.append({"epoch": epoch, "train": loss, "val": val})
        if val < best:
            best, best_epoch = val, epoch
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    (output / f"{name}.json").write_text(
        json.dumps({"best_epoch": best_epoch, "history": history}, indent=2)
    )


def run_seed(root, output, seed, cfg, starts, device, evaluate_only):
    train.seed_everything(seed)
    means, stds = train.load_stats(root)
    output.mkdir(parents=True, exist_ok=True)
    if not evaluate_only:
        loaders = {}
        for split in ("train", "val"):
            dataset = train.ShardWindowDataset(
                train.shard_paths(root, split, 0),
                means,
                stds,
                cfg["step_hours"],
                seed + int(split == "val"),
                shuffle=split == "train",
            )
            loaders[split] = train.make_loader(
                dataset, cfg["batch_size"], cfg["workers"]
            )
    base = train.build_model().to(device)
    if evaluate_only:
        base.load_state_dict(
            torch.load(output / "gsno.pt", map_location=device, weights_only=True)
        )
    else:
        fit(base, "gsno", loaders, device, cfg, output)
    model = SDC(base, cfg["current_rank"], cfg["spectral_rank"]).to(device)
    if evaluate_only:
        state = torch.load(output / "sdc.pt", map_location="cpu", weights_only=True)
        for key, value in base.state_dict().items():
            if not torch.equal(value.cpu(), state[f"base_model.{key}"]):
                raise ValueError("SDC and GSNO checkpoints use different backbones")
        model.load_state_dict(state)
        del state
    else:
        sample = next(iter(loaders["val"]))[0].to(device)
        with torch.no_grad():
            torch.testing.assert_close(
                model.prediction(sample),
                model.base_prediction(sample),
                atol=1e-5,
                rtol=0,
            )
        if any(p.requires_grad for p in base.parameters()):
            raise RuntimeError("Expected a frozen GSNO backbone")
        fit(model, "sdc", loaders, device, cfg, output)
        del loaders
    steps = [h // cfg["step_hours"] for h in cfg["lead_hours"]]
    result = {}
    for name, net in (("gsno", base), ("sdc", model)):
        metrics = evaluate_model(net, starts, means, stds, root, device, steps)
        result[name] = {}
        for h, step in zip(cfg["lead_hours"], steps):
            row = metrics[str(step)]
            scores = family_acc(row["acc"].mean(axis=0).tolist())
            result[name][str(h)] = {
                "relative_l2": float(row["relative_l2"].mean()),
                "acc_percent": {key: 100 * v for key, v in scores.items()},
                "wrmse": row["wrmse"].mean(axis=0).tolist(),
            }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def summarize(results, leads):
    rows = []
    for name in ("gsno", "sdc"):
        for h in leads:
            data = [r[name][str(h)] for r in results]
            series = {"relative_l2": [r["relative_l2"] for r in data]}
            for key in data[0]["acc_percent"]:
                series[f"acc_percent_{key}"] = [r["acc_percent"][key] for r in data]
            row = {"model": name, "hours": h}
            for key, values in series.items():
                row[key] = {
                    "mean": statistics.fmean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else None,
                }
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate GSNO and SDC on WeatherBench v1."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/weatherbench.json")
    )
    parser.add_argument("--data", type=Path, default=Path("data/weatherbench"))
    parser.add_argument("--output", type=Path, default=Path("runs/weatherbench"))
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["step_hours"] != 6 or any(h <= 0 or h % 6 for h in cfg["lead_hours"]):
        raise ValueError("WeatherBench requires a 6-hour step and leads divisible by 6")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Supply distinct training seeds")
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    starts = candidates(
        train.shard_paths(args.data, "test", 0),
        max(cfg["lead_hours"]),
        cfg["trajectories"],
        cfg["test_start_seed"],
    )
    if len(starts) != cfg["trajectories"] or not starts:
        raise ValueError("Insufficient complete test windows")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "config": cfg,
        "starts": [[p.name, i] for p, i in starts],
        "variables": list(train.DYNAMIC_FIELDS),
    }
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Protocol changed. Use a fresh output directory.")
    if not args.evaluate_only:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    results = []
    for seed in cfg["seeds"]:
        print(f"Training seed {seed}", flush=True)
        results.append(
            run_seed(
                args.data,
                args.output / f"seed{seed}",
                seed,
                cfg,
                starts,
                device,
                args.evaluate_only,
            )
        )
    summary = json.dumps(
        summarize(results, cfg["lead_hours"]), indent=2, allow_nan=False
    )
    (args.output / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
