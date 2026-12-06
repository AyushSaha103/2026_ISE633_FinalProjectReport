# ISE 633: Experiment B and Experiment C evaluation

A reviewable Python package for comparing **KKT + eigendecomposition**, **SVD**, and **preconditioned accelerated PGD** on the same unit-sphere least-squares objective:

\[
\min_{\|f\|_2=1}\|Af\|_2^2, \qquad A\in\mathbb{R}^{n\times9}.
\]

**Experiment A is outside this package.** This package assembles the uploaded PGD notebook and pose-geometry code into command-line experiment runners. It preserves PGD's random-unit initialization, normalized Gram preconditioner, momentum, analytic sphere step, objective-based restart, and stopping test. It does not replace PGD with a direct solver. See [provenance](docs/PROVENANCE.md) for the differences from the historical scripts and [validation](docs/VALIDATION.md) for what was tested.

## Install

Use Python 3.10 or newer and a virtual environment. From this package's root:

```bash
python -m venv .venv
```

Activate it on **Windows Command Prompt**:

```bat
.venv\Scripts\activate
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the package and compiled PGD backend:

```bash
python -m pip install -e ".[fast]"
```

For a Python-only installation, use `python -m pip install -e .`. That backend has the same numerical source but substantially different runtimes. Every run records its resolved backend. NumPy/BLAS threads are controlled with `--threads` (default 1). Exact package and thread-pool versions are written to the output manifest; pin your tested environment before a final reproducibility handoff, for example with `python -m pip freeze > requirements-lock.txt`.

## Quick validation

These commands use a synthetic scene, **not** the video's reported results:

```bash
python -m unittest discover -s tests -v
python -m ise633_eval b --min-rows 8 --max-rows 32 --step 8 --repeats 2 --output outputs/B_smoke
python -m ise633_eval demo --frames 6 --output cache/synthetic
python -m ise633_eval c --cache cache/synthetic --repeats 2 --warmups 1 --ransac-iterations 4 --output outputs/C_smoke
```

Use a new output directory for each run. Existing nonempty outputs are never overwritten. Set `--backend numba` to require compilation and fail clearly if Numba is missing; `auto` uses Numba when installed. For a deliberate pure-Python comparison, select `--backend python`.

## Experiment B: all 993 sizes

```bash
python -m ise633_eval b --min-rows 8 --max-rows 1000 --step 1 --repeats 15 --seed 42 --initial-seed 42 --tolerance 1e-10 --max-updates 256 --shift 1e-6 --threads 1 --output outputs/B_full
```

Each size gets one deterministic standard-normal random matrix, shared across methods. Repeats rerun that **same** matrix. PGD uses a fixed seeded random unit vector; no direct solve supplies its initial estimate. Compilation, matrix generation, initialization, quality diagnostics, output, and plotting are outside the measured region. The measured region includes solver validation and numerical rank guards. See [measurement definitions](docs/MEASUREMENT.md).

Outputs:

- `per_size.csv`: runtime median/min/max, tracked-memory peak, objective, signed/absolute/scaled objective gap, stationarity residual, norm error, status, update count, and restart count for every solver/size.
- `timing_samples.csv`: every timed repeat, allowing independent aggregation.
- `summary.csv`: aggregate quality and convergence counts.
- `runtime_memory.png/.pdf`, `convergence_objective.png/.pdf`: figures generated from those CSVs.
- `manifest.json`: settings, environment, profiler probe, scope, and completion status.

The reference is SVD's objective on the **same** matrix. The signed difference is retained rather than clipped; tiny negative values can arise from floating-point rounding. For 8 × 9, a nontrivial nullspace exists and the full right SVD factor is requested. A small residual only establishes stationarity; a fixed update budget never establishes convergence by itself.

## Experiment C: use your actual Geo2Sim recording

The local project contains the recording reader, optical-flow tracker, and frame-resizer. Export their outputs once using the adapter below. This avoids implementing a second tracker or giving different matches to each solver.

```bat
python -m ise633_eval export-geo2sim --repo "C:\Users\sheng\Desktop\2026_Geo2Sim" --recording "C:\path\to\recording_folder" --output cache\video_640x480 --width 640 --height 480
```

The three Geo2Sim modules and their OpenCV dependencies must be installed/importable. The adapter uses the API observed in the uploaded `DroneStatePredictor_Offline(2).py`; the missing host modules and your actual recordings were **not available for integration testing here**. First try `--max-frames 10` and validate the exported cache locally. All other evaluation modules run independently of Geo2Sim.

Then run:

```bash
python -m ise633_eval c --cache cache/video_640x480 --repeats 6 --warmups 1 --seed 7 --tolerance 1e-10 --max-updates 256 --threads 1 --output outputs/C_video
```

The CLI replays the same frame correspondences and recorded depth through each method. RGB tracking happens during export and is not charged to a solver. Design-matrix assembly, RANSAC/refits, model validation, pose recovery, depth-scale estimation, and pose composition **are** charged. Reading/decompressing frame data, input checksums, and trajectory scoring are excluded. Runtime and memory use **separate fresh estimator replays** with the same seed. This is an offline, reproducible evaluation of a video pipeline stage; it does not measure live capture latency or establish real-time application FPS.

Depth must be **optical-axis z in meters**, aligned to the processing pixels. Frame zero provides the initial camera pose. Later ground-truth poses are used only by the evaluator, never by the estimator. Metric mode requires depth on every frame. `--monocular` explicitly disables metric scale and omits trajectory errors; it never silently fits ground-truth scale to make monocular results look metric.

If you want the earlier 480 × 360 trajectory resolution, export a separate cache with `--width 480 --height 360` and evaluate it separately. Do not combine that trajectory evaluation with the 640 × 480 timing run as though they were a single configuration.

Outputs:

- `per_frame.csv`: every method/run/phase/frame's matrix size, status, success flag, runtime **or** tracked memory, and PGD nonconvergence count.
- `runs.csv`: means, p95 times, peak/median memory, success percentage, nonconvergence counts, and trajectory errors per run.
- `comparison_summary.csv`: median of per-run means for runtime; median of per-run peaks for memory; median of per-run trajectory errors and success rates.
- `trajectory_<run>_<solver>.npz`: estimated and reference camera-to-world poses from timing replays (initialization excluded).
- `statuses_*.json`: rejection/failure reasons for inspection.
- `runtime_memory.png/.pdf`, `accuracy.png/.pdf`, and a provenance manifest.

ATE uses one rigid rotation/translation alignment, with **no scale fit**. Translational and rotational RPE compare consecutive processed post-initialization frames. Held poses are included; only initialization is excluded. Success means the pipeline accepted an update, not that the estimate passed a ground-truth error threshold. PGD max-update results are never silently replaced with SVD/KKT: their nonconvergence is recorded separately, even if a pipeline hypothesis is accepted.

For a custom input source, use the portable [cache format](docs/CACHE_FORMAT.md). The exporter does not require committing videos to Git.

## Plot existing measurements

```bash
python -m ise633_eval plot b --results outputs/B_full
python -m ise633_eval plot c --results outputs/C_video
```

These commands read measured CSVs. The historical report summaries in `results/historical/` are labeled separately and are never used by a runner or the plotting commands.

## Share with the team / Git

Commit `src/`, `tests/`, `docs/`, `pyproject.toml`, `.gitignore`, this README, and the CI workflow. Include the relevant measured output CSVs, manifests, plots, and an environment lock under a deliberate `results/<run-name>/` directory. Do not commit `.venv/`, videos, or large depth caches. `.gitignore` excludes `outputs/` and `cache/`; it does **not** exclude the intentional `results/` folder.

Before presenting, run the smoke commands, run the exporter on your recording, inspect rejection/nonconvergence counts, and verify the depth/pose conventions. Historical numerical values cannot be guaranteed on a cleaned implementation, changed libraries, different hardware, or a newly exported cache. No push or remote-repository changes are performed by this package.
