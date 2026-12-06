# Commands and environment

## Reproduce the C table and curves from recovered measurements

From this archive's root:

```bash
python -m pip install -r requirements-postprocessing.txt
python tools/verify_and_replot_c.py
```

## New B measurements with the original standalone scripts

```bash
python -m pip install numpy numba matplotlib threadpoolctl
python original_code/experiment_b/benchmark_runtime_2d.py
python original_code/experiment_b/benchmark_memory_2d.py
```

These scripts preserve their original defaults. Their output directories and settings files identify new runs. For the combined Memray experiment, use the original notebook on Linux/Colab instead; do not call those memory values tracemalloc values.

## New C measurements using the real Geo2Sim checkout

In the actual project, copy only `benchmark_three_solvers_video.py` next to its working offline script and run:

```bat
py benchmark_three_solvers_video.py --repeats 6 --warmups 1 --seed 7 --recording "C:\path\to\original\recording"
```

The combined runner has no `--solvers` option; it always benchmarks all three. Install the project's existing dependencies plus NumPy, pandas, Matplotlib and Numba. The historical environment/settings are preserved in `original_results/experiment_c/final_repeated_run/settings.json` rather than claimed to be an exact, independently validated dependency lock file.

Check configuration before rerunning: recorded depth, process resolution 640 × 480, original tracker/estimator parameters, solver tolerances and recording. A changed Python/OpenCV/NumPy build or source revision can change timing, allocation coverage and numerical decisions. The archived project snapshot is incomplete and is not a replacement checkout.

## Portable alternative

Use the installation and run instructions under `portable_reconstruction/README.md`. Read its `docs/PROVENANCE.md` first. Its new measurements must be stored separately from the recovered historical records; its synthetic C example is a smoke check, not the real recording evaluation.
