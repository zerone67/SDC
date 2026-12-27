# SDC implementation

| Path | Contents |
| --- | --- |
| `spectral.py` | Shared low-rank update for the spectral kernel |
| `swe/` | SWE backbone, solver, calibration and rollout evaluation |
| `weatherbench/` | WeatherBench backbone, data preparation, calibration and evaluation |
| `_harmonics/` | Spherical transforms used by the solver and WeatherBench backbone |

The tasks use separate backbone implementations. See the repository README for installation and commands. Upstream attribution is recorded in [`THIRD_PARTY.md`](../THIRD_PARTY.md).
