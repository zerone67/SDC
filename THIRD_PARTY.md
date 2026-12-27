# Third-party notices

The following source files retain their upstream copyright notices. The BSD 3-Clause conditions and disclaimer are reproduced in [LICENSE](LICENSE).

| Source | Files | Changes |
| --- | --- | --- |
| [GSNO](https://openreview.net/forum?id=XkGjzSDTnm) and [torch-harmonics](https://github.com/NVIDIA/torch-harmonics) | `sdc/swe/{backbone,_layers}.py`, `sdc/weatherbench/{backbone,_layers}.py` | Task-specific GSNO backbones and layers, with local imports and unused helpers removed |
| torch-harmonics | `sdc/_harmonics/{cache,legendre,quadrature,sht}.py` | Shared spherical transforms from the GSNO distribution with package-relative imports |
| torch-harmonics | `sdc/swe/{pde_dataset,shallow_water_equations}.py` | SWE dataset and solver with local imports and plotting routines removed |

The SWE backbone uses the installed torch-harmonics package. The numerical solver and WeatherBench backbone use the bundled transforms. Both paths follow the corresponding experiment implementations.

The comparison settings refer to FNO (Li et al.), SFNO (Bonev et al.), SineNet (Zhang et al.) and Transolver (Wu et al.). Their implementations are external to this release.

WeatherBench v1 is described by [Rasp et al.](https://doi.org/10.1029/2020MS002203) and uses [ERA5](https://doi.org/10.1002/qj.3803). Obtain the data from its provider and follow the applicable data license. This distribution contains no WeatherBench or ERA5 data.

The license and copyright notices in the source files apply to the corresponding third-party components. Check the terms of each external baseline implementation before redistributing it.
