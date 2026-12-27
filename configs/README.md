# Experiment configurations

Run commands from the repository root. The runners accept the `--config` option.

| File | Scope |
| --- | --- |
| `swe.json` | Fixed-cache SWE data, GSNO training and SDC calibration |
| `weatherbench.json` | WeatherBench training, SDC calibration and evaluation |
| `comparisons.json` | Recorded settings for external comparison models |

The comparisons file records baseline settings and is not consumed by the SDC runners. Use a separate output directory when changing a configuration.
