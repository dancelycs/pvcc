# Resampling Paired Point Clouds with Per-View Coverage Constraints

The package provides CPU inference, source training, raw-data evaluation and a separate analysis of archived pair scores. All commands run from this directory. The tested environment was Linux, Python 3.10, GNU Make and g++ with C++17 support.

## Reproduce the numerical results without datasets

```bash
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python report.py
python plot.py
make -j4 test
```

`report.py` and `plot.py` need neither native compilation nor a GPU. The test builds the CPU kernels and checks a synthetic pair at all budgets, coverage constraints, scoring and selected published results. Run Python with assertions enabled.

The archive contains 187,674 case–budget–method scores, including ablations. It covers 2,556 sensor pairs and 108 Replica pairs at 400, 800 and 1,600 sites. Each group contributes its average over videos or scenes. The primary estimates weight the three main datasets equally. Simultaneous intervals use 10,000 paired draws within the stated families. Missing regional scores are excluded where a view has no eligible points.

| Output under `results/` | Contents |
| --- | --- |
| `methods.csv`, `means.csv`, `units.csv` | Table I codes, condition means and independent-group scores |
| `medians.csv`, `pooled_means.csv` | Group medians and equal-condition averages |
| `contrasts.csv`, `aggregate.csv`, `summary.csv` | 3,534 condition contrasts, 190 pooled effects and directional counts |
| `ablations.csv`, `ablation_effects.csv` | Cohort B variants, allocation controls and cohort A endpoint comparisons |
| `projection.csv`, `motion.csv`, `violation_counts.csv` | Surface and projection results, partial steps and violations |
| `cost_recall.csv`, `timing.csv`, `examples.csv` | Budget-specific recall, archived median timings and example scores |
| `coverage.pdf`, `projection.pdf` | Quantitative plots of sensor gains and surface tradeoffs |

The two plots summarize the numerical results. The manuscript's typeset figures and qualitative crop layouts are outside this package. The example miss rates come from `data/examples.csv` during archive analysis and from uncapped distances during a full rerun.

For a quick check, primary shifted-grid recall improves in 234/234 direct and 107/108 shared-refinement comparisons. The simultaneous lower bounds are positive in 230 and 103 comparisons, respectively. On Replica at 800 sites, the proposed method gives 70.861% surface recall and 2.384 mm mean distance.

## Run the proposed method

```bash
make -j4
python resample.py input.npy output.npy -k 800
```

The input contains two aligned XYZ clouds in **millimeters**, shaped `(2, 8192, 3)` or `(16384, 3)` with the views stacked in order. An NPZ file with key `x` also works. The output is a new `(K, 3)` NPY file in the input coordinate system. The supported budgets are 400, 800 and 1600. The Python entry point is `resample.predict(x, k)`. The estimator uses only the input pair and the supplied gain regressor. Load joblib files only from trusted sources.

## Evaluate raw data

Install the additional packages with `python -m pip install -r requirements-data.txt`. Set `DATA_ROOT` to the parent of the datasets. The loaders read files in place. Raw data and cached geometries are excluded. The retained case IDs, frame indices, video and group identities are in `data/cases.csv.gz`.

| Dataset key | Pairs | Relative path under `DATA_ROOT` |
| --- | ---: | --- |
| `tum` | 271 | `TUM_RGBD/archives/raw/rgbd_dataset_*.tgz` |
| `sixth` (3RScan) | 324 | `3RScan/<scan>/sequence.zip` |
| `ark` | 969 | `ARKitScenes/raw/Validation/<video>/` |
| `fresh`, `holdout` (cohorts A, B) | 318, 322 | `ARKitScenes/raw/Training/<video>/` |
| `rgbd` | 82 | `RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip` |
| `seven` | 270 | `7Scenes/archives/unicorrn/7Scenes.zip` |
| `mesh` (Replica) | 108 | `Replica-Dateset/<scene>/mesh.ply` |

ARKitScenes requires `lowres_wide.traj`, `lowres_depth.zip` and `lowres_wide_intrinsics.zip`. Replica uses the original quad meshes. The two scene archives use the UniCorrN layout. Keep the dataset versions and file ordering fixed for paired comparisons.

```bash
export DATA_ROOT=/mnt/disk1
python run.py "$DATA_ROOT" --dataset sixth --limit 1 -k 800 --methods ABCDZ --check
python run.py "$DATA_ROOT" --case j17_331_1_1 --save-sites --check --out results/example
python train.py "$DATA_ROOT"
```

`Z` selects the proposed method in the CLI. It is the default. A–S match Table I. A–D and Z need only the standard CPU build. The training command refits the gain regressor on 188 source pairs from 95 3RScan sequences. It saves a new `results/gain.joblib` and compares predictions with the supplied checkpoint. The SampleNet-G adaptations use the supplied budget-specific checkpoints for inference.

## Additional comparisons

Use a CUDA build of PyTorch for H, I and O (tested with PyTorch 2.11.0 and CUDA 12.6). F, G and N require CGAL headers (tested with 5.6). E, J, K, L and P require the upstream checkouts below, PCL, OpenCV development headers, pkg-config, fmt and a C++20 compiler. Q–S use the authors' Python sampler. Consult the upstream licenses before use or redistribution.

```bash
mkdir -p external
git clone https://github.com/vvvwo/Weighted-Poisson-disk-Resampling.git external/wpd
git -C external/wpd checkout 1e7bdce35b4f0b5476feaf4439013ca9ad77cb2d
git clone https://github.com/cnr-isti-vclab/vcglib.git external/vcglib
git -C external/vcglib checkout c3410d88322d43a84b312620bf372f14afaebf86
git clone https://github.com/chaojiale/PointCloudSimplification.git external/PointCloudSimplification
git -C external/PointCloudSimplification checkout 123b0ccb757dbd1239f29f0b6a3ff0703173f03a
git clone https://github.com/Yuening-Ma/LDS-Hilbert-Point-Cloud.git external/lds
git -C external/lds checkout 751f9d2d5518489cd7d1ea13b9d33d454b42980f
export LDS_SOURCE="$PWD/external/lds/code_for_essay/sample_methods_3d.py"
make build/wlop wpd fusion
```

For existing checkouts, `make wpd EXTERNAL=/path/to/parent` reads `wpd/` and `vcglib/`. The Fusion target reads `PointCloudSimplification/` under its own `EXTERNAL` parent. Set `CPPFLAGS=-I/path/to/include` when CGAL is outside the system include path. Generated ports, binaries and the Hilbert cache stay under `build/`. The included cyCodeBase headers and SampleNet-derived inference code retain their notices in `native/cy/LICENSE` and `weights/SampleNet-LICENSE`. The [SampleNet source](https://github.com/itailang/SampleNet/tree/3d20c7a62f6788cc56b68d5367ff25a8a2c13fad/registration/src) defines the network used for the geometry adaptation.

## Full benchmark

```bash
python run.py "$DATA_ROOT" --methods all --ablations --check --resume --out rerun
python report.py --scores rerun/scores.csv.gz --out results/rerun
python plot.py results/rerun
python timing.py "$DATA_ROOT"
```

The full benchmark is a long serial run. Per-pair CSVs allow a restart with the same inputs, options and versions. Use a new output folder after any change. Omit `--resume` to recompute the pairs. `--save-sites` stores per-method coordinates and disables reuse. Pass the complete score file with all ablations to `report.py`. A single-cohort run produces its own scores for inspection with `--check`.

`shift`, `solo`, `raw` and `auc` denote shifted-grid recall, regional recall, raw recall and integrated middle-frame F1. `weak`, `dist` and `p95` denote lower patch recall, mean distance and the within-pair 95th percentile. Scores are percentages and distances are millimeters. Effects are proposed minus comparator. Smaller distances are preferable. Cohort A's intermediate comparison uses the endpoint before projection as its reference.

`--check` uses absolute tolerances of 1e-7 for sensor metrics and 1e-5 for surface metrics. Hardware and library differences can change sampling ties. The timing command repeats the 567 interleaved calls separately and saves new times in `results/timing/`. The report always uses the original measurements in `data/timing.csv`. Wall times depend on hardware and system load.
