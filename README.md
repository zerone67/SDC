# SDC · State-Dependent Propagation Defect Correction

**Correcting State-Dependent Propagation Defects for Operator Learning**

Jiayi Lin, Hao Tang, Chao Li and Jun Liang · ICLR 2027

SDC calibrates a frozen neural operator. Each block combines a shared low-rank update to its spherical spectral kernel with a nonlinear bottleneck applied to the current hidden state. Both corrections start at zero. Training uses one-step transitions. Evaluation feeds each prediction back into the same model.

| Task | Configuration | SDC implementation | Evaluation |
| --- | --- | --- | --- |
| Shallow-water equations (SWE) | [swe.json](configs/swe.json) | [SWE model](sdc/swe/model.py) | 5 h and 10 h MRE |
| WeatherBench v1 (WB) | [weatherbench.json](configs/weatherbench.json) | [WB model](sdc/weatherbench/model.py) | 24 h, 72 h and 120 h ACC and relative L2 |

Both examples train GSNO and then calibrate SDC from the best validation checkpoint. The command-line runners cover GSNO and SDC. The [comparison settings](configs/comparisons.json) record hyperparameters for the other four models, whose implementations are outside this release. No checkpoints or datasets are included.

## Repository layout

| Path | Contents |
| --- | --- |
| [sdc/](sdc/) | SDC implementation, backbones, data preparation and evaluation |
| [configs/](configs/) | Experiment configurations and recorded baseline settings |
| [tests/](tests/) | Dataset-free checks |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Source attribution and data notices |

## Setup

Run commands from the repository root in a fresh Python 3.10 environment. The SWE reproduction used PyTorch 2.5.1 with CUDA 12.1, NumPy 2.2.6 and torch-harmonics 0.8.0.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The tests check the cache protocol, zero initialization, gradient flow through both SDC branches and WeatherBench aggregation. They require no datasets.

## SWE

The fixed cache covers 60 epochs on a 128 × 256 equiangular grid. Each epoch has 256 training and 8 validation pairs. A one-hour transition uses 60 numerical substeps. The held-out bank contains 50 ten-hour trajectories. The cache takes about 12 GiB.

With an existing cache, point `--cache` at the directory containing `manifest.json`, `train/`, `validation/` and `test_trajectories.pt`. To build a new cache locally, run the following command once.

```bash
python -m sdc.swe prepare --cache data/swe
```

Use `prepare --resume` to continue an interrupted build. Training and evaluation require CUDA.

```bash
python -m sdc.swe train --cache data/swe --output runs/swe
python -m sdc.swe evaluate --cache data/swe --output runs/swe
```

Training includes evaluation. The second command repeats evaluation from local checkpoints. Use `--extended` on both commands to include the separately trained 60-epoch GSNO comparison. Training resumes from the most recent local checkpoint. Use a new output directory for a fresh run.

The default schedule trains GSNO for 50 epochs and SDC for 50 calibration epochs with Adam, a batch size of 16 and a learning rate of 0.001. Selection uses one-step validation MRE. Each model's `result.json` contains the physical-space errors for H, V and D by forecast hour. The runner averages the three channel errors per trajectory, then averages all trajectories for that hour. See `runs/swe/summary.md` for the two forecast horizons.

### SWE release reproduction run

The following results come from a single NVIDIA V100 run. All models used the same held-out trajectories. GSNO and SDC used the fixed training cache. The four external baselines generated training pairs online. The SDC epoch counts calibration only.

| Model | Best epoch | 5 h MRE | 10 h MRE |
|---|---:|---:|---:|
| GSNO | 50 | 0.147152 | 0.223885 |
| SDC | 50 | 0.104729 | 0.170109 |
| FNO | 50 | 0.505256 | 1.084611 |
| SFNO | 47 | 0.120869 | 0.213636 |
| SineNet | 49 | 0.242540 | 0.877778 |
| Transolver | 40 | 0.492719 | 0.566179 |
| GSNO (60 epochs) | 60 | 0.123140 | 0.189388 |

## WeatherBench v1

Install the conversion dependencies and obtain the [WeatherBench v1](https://github.com/pangeo-data/WeatherBench) 5.625° hourly ERA5 archives. Place these files in `data/archives/`.

```text
constants_5.625deg.nc
2m_temperature_5.625deg.zip
10m_u_component_of_wind_5.625deg.zip
10m_v_component_of_wind_5.625deg.zip
u_component_of_wind_5.625deg.zip
v_component_of_wind_5.625deg.zip
temperature_5.625deg.zip
```

```bash
python -m pip install -r requirements-weatherbench.txt
python -m sdc.weatherbench.prepare --archive-dir data/archives --output-dir data/weatherbench
python -m sdc.weatherbench --data data/weatherbench --output runs/weatherbench
```

Conversion retains the first 8,760 hours of each year and writes eight shards per year. Training covers 1979–2015, validation uses 2016 and testing covers 2017–2018. The expected shard counts are 296, 8 and 16, excluding climatology files. The converter computes normalization statistics from training years. Prepared data needs roughly 73 GiB plus temporary space for extraction.

Each step advances 24 dynamic fields by six hours while retaining three static fields. The model uses seven pressure levels (50, 250, 500, 600, 700, 850 and 925 hPa). The GSNO and SDC stages run for up to 30 and 20 epochs respectively, with validation patience 8. Training seeds 9301, 9302 and 9303 share the same 256 test starts sampled with seed 9303.

The runner writes the selected starts and channel order to `protocol.json`, per-seed scores to `seed*/metrics.json` and means and sample standard deviations to `summary.json`. ACC is reported in percent. Its overall average gives equal weight to the three surface variables and the three pressure-level families. Relative L2 averages channel-wise errors in physical units. Add `--evaluate-only` to evaluate existing local checkpoints.

## Citation

```bibtex
@inproceedings{lin2027correcting,
  title  = {Correcting State-Dependent Propagation Defects for Operator Learning},
  author = {Lin, Jiayi and Tang, Hao and Li, Chao and Liang, Jun},
  booktitle = {International Conference on Learning Representations},
  year   = {2027}
}
```

## License

See the [BSD 3-Clause license](LICENSE) and [third-party notices](THIRD_PARTY.md).
