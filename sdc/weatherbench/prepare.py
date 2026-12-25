# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import xarray as xr

HOURS_PER_YEAR = 8760
GRID = (32, 64)
DEFAULT_LEVELS = (50, 250, 500, 600, 700, 850, 925)
STATIC_FIELDS = {"land_sea_mask": "lsm", "orography": "orography", "lattitude": "lat2d"}
SURFACE_FIELDS = {
    "2m_temperature": ("t2m", "2m_temperature_5.625deg.zip"),
    "10m_u_component_of_wind": ("u10", "10m_u_component_of_wind_5.625deg.zip"),
    "10m_v_component_of_wind": ("v10", "10m_v_component_of_wind_5.625deg.zip"),
}
PRESSURE_FIELDS = {
    "u_component_of_wind": ("u", "u_component_of_wind_5.625deg.zip"),
    "v_component_of_wind": ("v", "v_component_of_wind_5.625deg.zip"),
    "temperature": ("t", "temperature_5.625deg.zip"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert WeatherBench v1 yearly archives to hourly NPZ shards."
    )
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--start-train-year", type=int, default=1979)
    parser.add_argument("--start-val-year", type=int, default=2016)
    parser.add_argument("--start-test-year", type=int, default=2017)
    parser.add_argument("--end-year", type=int, default=2019)
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=list(DEFAULT_LEVELS),
        help="Pressure levels to retain; default is the 21 pressure channels used by GSNO.",
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep per-year extracted NetCDF files for debugging.",
    )
    return parser.parse_args()


def _atomic_savez(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    np.savez(temporary, **payload)
    generated = Path(str(temporary) + ".npz")
    if not generated.is_file():
        raise RuntimeError(f"failed to create temporary NPZ: {generated}")
    generated.replace(path)


def _member_index(path: Path) -> dict[int, str]:
    with zipfile.ZipFile(path) as archive:
        result: dict[int, str] = {}
        for name in archive.namelist():
            base = Path(name).name
            for token in Path(base).stem.split("_"):
                if len(token) == 4 and token.isdigit() and (1900 <= int(token) <= 2100):
                    result[int(token)] = name
                    break
    return result


def _extract_member(archive_path: Path, member: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(archive_path) as archive,
        archive.open(member) as src,
        destination.open("wb") as dst,
    ):
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    return destination


def _as_channel_array(value: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim == 3:
        value = value[:, None, :, :]
    if value.ndim != 4:
        raise ValueError(
            f"{name} has shape {value.shape}; expected [time, channel, lat, lon]"
        )
    if value.shape[2:] != GRID:
        raise ValueError(f"{name} has spatial shape {value.shape[2:]}; expected {GRID}")
    if value.shape[0] < HOURS_PER_YEAR:
        raise ValueError(
            f"{name} has only {value.shape[0]} time steps; expected at least {HOURS_PER_YEAR}"
        )
    return value[:HOURS_PER_YEAR].astype(np.float32, copy=False)


def _year_stats(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (array.mean(axis=(0, 2, 3)), array.std(axis=(0, 2, 3)))


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_shards <= 0 or HOURS_PER_YEAR % args.num_shards:
        raise ValueError("--num-shards must be a positive divisor of 8760")
    if (
        not args.start_train_year
        < args.start_val_year
        < args.start_test_year
        < args.end_year
    ):
        raise ValueError("year boundaries must satisfy train < val < test < end")
    levels = tuple((int(x) for x in args.levels))
    if len(levels) != len(set(levels)):
        raise ValueError("--levels contains duplicates")
    if any((level <= 0 for level in levels)):
        raise ValueError("pressure levels must be positive")


def main() -> None:
    args = parse_args()
    _validate_args(args)
    archive_dir = args.archive_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    scratch_root = (args.scratch_dir or output_dir / ".scratch").expanduser().resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(tempfile.mkdtemp(prefix="weatherbench_", dir=scratch_root))
    output_dir.mkdir(parents=True, exist_ok=True)
    constants_path = archive_dir / "constants_5.625deg.nc"
    if not constants_path.is_file():
        constants_path = archive_dir / "constants.nc"
    if not constants_path.is_file():
        raise FileNotFoundError("constants_5.625deg.nc (or constants.nc) not found")
    all_archives: dict[str, Path] = {}
    for _, (_, archive_name) in {**SURFACE_FIELDS, **PRESSURE_FIELDS}.items():
        path = archive_dir / archive_name
        if not path.is_file():
            raise FileNotFoundError(path)
        all_archives[archive_name] = path
    print(f"archive source: {archive_dir}")
    print(f"NPZ output:     {output_dir}")
    print(f"scratch:        {scratch_dir}")
    print(f"levels:         {list(args.levels)}")
    print(f"shards/year:    {args.num_shards}")
    member_indices = {name: _member_index(path) for name, path in all_archives.items()}
    years_by_partition = {
        "train": list(range(args.start_train_year, args.start_val_year)),
        "val": list(range(args.start_val_year, args.start_test_year)),
        "test": list(range(args.start_test_year, args.end_year)),
    }
    requested_years = [year for years in years_by_partition.values() for year in years]
    for archive_name, index in member_indices.items():
        missing = [year for year in requested_years if year not in index]
        if missing:
            raise ValueError(f"{archive_name} is missing years: {missing}")
    with xr.open_dataset(constants_path) as constants:
        static_values: dict[str, np.ndarray] = {}
        for output_name, source_name in STATIC_FIELDS.items():
            if source_name not in constants:
                raise KeyError(f"constants file is missing {source_name!r}")
            field = np.asarray(constants[source_name].to_numpy())
            if field.shape != GRID:
                raise ValueError(
                    f"constant {source_name} has shape {field.shape}; expected {GRID}"
                )
            static_values[output_name] = np.broadcast_to(
                field[None, None], (HOURS_PER_YEAR, 1, *GRID)
            ).astype(np.float32, copy=True)
        lat = (
            np.asarray(constants.coords["lat"].to_numpy())
            if "lat" in constants.coords
            else None
        )
        lon = (
            np.asarray(constants.coords["lon"].to_numpy())
            if "lon" in constants.coords
            else None
        )
    if lat is None or lon is None:
        lat = lon = None
    else:
        np.save(output_dir / "lat.npy", lat)
        np.save(output_dir / "lon.npy", lon)
    train_means: dict[str, list[np.ndarray]] = defaultdict(list)
    train_stds: dict[str, list[np.ndarray]] = defaultdict(list)
    climatology: dict[str, dict[str, list[np.ndarray]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    num_hrs_per_shard = HOURS_PER_YEAR // args.num_shards
    try:
        for partition, years in years_by_partition.items():
            for year in years:
                print(f"[{partition}] year {year}")
                year_dir = scratch_dir / str(year)
                year_dir.mkdir(parents=True, exist_ok=True)
                np_vars: dict[str, np.ndarray] = dict(static_values)
                for output_name, (source_name, archive_name) in SURFACE_FIELDS.items():
                    member = member_indices[archive_name][year]
                    nc_path = _extract_member(
                        all_archives[archive_name], member, year_dir / Path(member).name
                    )
                    with xr.open_dataset(nc_path) as dataset:
                        if source_name not in dataset:
                            raise KeyError(f"{nc_path} is missing {source_name!r}")
                        np_vars[output_name] = _as_channel_array(
                            dataset[source_name].to_numpy(), output_name
                        )
                for output_name, (source_name, archive_name) in PRESSURE_FIELDS.items():
                    member = member_indices[archive_name][year]
                    nc_path = _extract_member(
                        all_archives[archive_name], member, year_dir / Path(member).name
                    )
                    with xr.open_dataset(nc_path) as dataset:
                        if source_name not in dataset or "level" not in dataset:
                            raise KeyError(
                                f"{nc_path} must contain {source_name!r} and a level coordinate"
                            )
                        available = {
                            int(x)
                            for x in np.asarray(dataset["level"].to_numpy()).reshape(-1)
                        }
                        missing = [
                            level for level in args.levels if level not in available
                        ]
                        if missing:
                            raise ValueError(
                                f"{nc_path} is missing pressure levels {missing}"
                            )
                        selected = (
                            dataset[source_name].sel(level=list(args.levels)).to_numpy()
                        )
                    selected = _as_channel_array(selected, output_name)
                    for channel, level in enumerate(args.levels):
                        np_vars[f"{output_name}_{level}"] = selected[
                            :, channel : channel + 1
                        ]
                if lat is None or lon is None:
                    with xr.open_dataset(
                        year_dir
                        / Path(
                            member_indices[next(iter(SURFACE_FIELDS.values()))[1]][year]
                        ).name
                    ) as ds:
                        lat = np.asarray(ds.coords["lat"].to_numpy())
                        lon = np.asarray(ds.coords["lon"].to_numpy())
                    np.save(output_dir / "lat.npy", lat)
                    np.save(output_dir / "lon.npy", lon)
                if partition == "train":
                    for name, array in np_vars.items():
                        mean, std = _year_stats(array)
                        train_means[name].append(mean)
                        train_stds[name].append(std)
                for name, array in np_vars.items():
                    climatology[partition][name].append(array.mean(axis=0))
                for shard_id in range(args.num_shards):
                    start = shard_id * num_hrs_per_shard
                    end = start + num_hrs_per_shard
                    target = output_dir / partition / f"{year}_{shard_id}.npz"
                    if target.is_file() and target.stat().st_size > 0:
                        print(f"  keep existing {target.name}")
                    else:
                        payload = {
                            name: array[start:end] for name, array in np_vars.items()
                        }
                        _atomic_savez(target, payload)
                        print(f"  wrote {target.name}")
                if not args.keep_scratch:
                    shutil.rmtree(year_dir, ignore_errors=True)
        normalize_mean: dict[str, np.ndarray] = {}
        normalize_std: dict[str, np.ndarray] = {}
        for name, values in train_means.items():
            means = np.stack(values, axis=0)
            stds = np.stack(train_stds[name], axis=0)
            mean = means.mean(axis=0)
            variance = (stds**2).mean(axis=0) + (means**2).mean(axis=0) - mean**2
            normalize_mean[name] = mean.astype(np.float32)
            normalize_std[name] = np.sqrt(np.maximum(variance, 0.0)).astype(np.float32)
        _atomic_savez(output_dir / "normalize_mean.npz", normalize_mean)
        _atomic_savez(output_dir / "normalize_std.npz", normalize_std)
        for partition, fields in climatology.items():
            payload = {
                name: np.mean(np.stack(values, axis=0), axis=0).astype(np.float32)
                for name, values in fields.items()
            }
            _atomic_savez(output_dir / partition / "climatology.npz", payload)
    finally:
        if not args.keep_scratch:
            try:
                scratch_dir.rmdir()
            except OSError:
                pass
    print("conversion complete")
    print(
        f"input channels: {len(STATIC_FIELDS) + len(SURFACE_FIELDS) + len(PRESSURE_FIELDS) * len(args.levels)}"
    )
    print(f"train shards: {len(years_by_partition['train']) * args.num_shards}")
    print(f"val shards:   {len(years_by_partition['val']) * args.num_shards}")
    print(f"test shards:  {len(years_by_partition['test']) * args.num_shards}")


if __name__ == "__main__":
    main()
