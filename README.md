# Tiny Signed-Lag KAN

Isolated sign recognition from landmark tracks. A learned spline scores the signed separation between named movement events in normalized motion progress. The compact KAN shares spline curves, retains selected event pairs, and combines lag evidence with a temporal pose encoder that can model finger articulation and velocity. The deployed model stores weights as INT8 and supports exact accounting of a chosen-versus-rival logit margin.

Open **[results/index.html](results/index.html)** for the experiments, figures, and tables. The [recognition table](results/tables/recognition_main.md) compares the deployed model with seven independently trained baselines. The [paired comparison](results/tables/strongest_baseline.md) reports the clip-level disagreements with the highest-accuracy baseline on each corpus. The ZIP includes the baseline checkpoints, deployable INT8 models, source code, tests, and recorded evaluations.

The two benchmarks are LSA64 for Argentine Sign Language and LIBRAS-UFOP for Brazilian Sign Language. Each uses separate training, validation, and test signers.

| Folder | Contents |
|---|---|
| `datasets_preprocessing/` | Public corpus downloads, split audit, landmark and motion processing, optional video adapter |
| `proposed_model/` | Dense and tiny signed-lag KAN, B-splines, kinematic and temporal pose encoders, and comparison encoders |
| `model_compression/` | Attribution-guided pair ranking, low-rank model support, INT8 export and quantization-aware training |
| `xai/` | Exact contrastive attribution, order-neutral reference, event-to-frame mapping and inference command |
| `experiments/` | Training suites, baselines, ablations, repetitions, curated-pair evaluation, perturbation and fidelity tests |
| `results/` | Model weights, per-run metric files, curve figures in PNG/PDF/SVG, tables in CSV/Markdown/LaTeX |
| `docs/` | Data coverage, method derivation, experimental protocol and reproducibility notes |
| `tests/` | Geometry, spline, model, deployment and XAI tests |
| `configs/` | Command script that reproduces the benchmark schedules |

## Run the tests

Use Python 3.11 or 3.12. Install the CPU PyTorch wheel from its CPU package index first if your environment needs a CPU-only build.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m pytest -q
```

## Reproduce the experiments

```bash
python -m datasets_preprocessing.prepare lsa64 libras_ufop --download
bash configs/benchmarks.sh
```

The download uses the public LSA64 hand landmark archive and three pinned LIBRAS-UFOP MediaPipe Parquet shards totaling 1.41 GB. The full benchmark runs substantially longer than the unit tests. Outputs can be resumed from completed checkpoints. Use `--force` to rerun an existing experiment, or specify a fresh `--results` directory.

With the prepared landmarks and the saved checkpoints in this archive, run `bash configs/strengthen.sh` to reproduce the paired-view fine-tuning, validation calibration, INT8 selection, and evaluation. The per-corpus `pose_calibration.json` records the validation folds' aggregate scores, source checkpoints, and fitted coefficients for the exported candidates.

For a single run, use:

```bash
python -m experiments.run lsa64 --suite all --threads 2 --seed 17
python -m experiments.diagnostics lsa64 --threads 1 --seed 17
```

Run `python -m experiments.baselines libras_ufop` to train all seven comparisons on the prepared LIBRAS-UFOP split. The `--methods` option runs a subset. To reproduce the saved comparisons from their checkpoints, run `python -m experiments.verify_baselines` after preparing both datasets. The full benchmark script trains each dataset independently, selects the compact INT8 checkpoints on validation, and rebuilds the diagnostics and comparison tables.

The full model, quantization, and exhibit contracts are described in [docs/METHOD.md](docs/METHOD.md). The data sources, test definitions, and reported limitations are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Recognize and explain one clip

Use a NumPy archive with `left` and `right` arrays of shape `[frames, 21, 3]`. Optional `pose` is `[frames, 7, 3]` in nose, left shoulder, right shoulder, left elbow, right elbow, left wrist, right wrist order. Optional `mouth` contains mouth keypoints. For LIBRAS-UFOP use `face` with shape `[frames, 468, 3]` in MediaPipe mesh order to supply the expression landmarks. Missing points may be zero or NaN. Use the dataset's coverage JSON from `results/tables` for the correct label order.

```bash
python -m xai.explain_clip \
  --landmarks example.npz \
  --model results/deployment/lsa64/model.int8.npz \
  --labels results/tables/lsa64_coverage.json \
  --hand-only --output explanation.json
```

For a short video of a single sign, install `requirements-video.txt` and replace `--landmarks example.npz` with `--video example.mp4`. The output includes candidates, the exact order contribution, individual signed event-pair contributions, and approximate timestamps for their strongest matching event instances. Set `--pose-progress` if the checkpoint’s training configuration uses the arc-length pose stream. Video extraction is an optional convenience path. Benchmark accuracy uses each corpus’s documented landmark release.

For LIBRAS-UFOP, use `results/deployment/libras_ufop/model.int8.npz` and `results/tables/libras_ufop_coverage.json` and omit `--hand-only`.
