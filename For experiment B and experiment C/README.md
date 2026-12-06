# ISE 633 — Experiments B and C: code, measurements and reported results

This archive recovers the available original work behind the presentation. **Experiment A is excluded.** Read `COMPLETENESS.md` before describing this as a complete reproducibility archive: some original files still need to be recovered from the local project/Colab output folders.

## Start here

| Location | What it contains |
|---|---|
| `original_code/experiment_b/` | Recovered three-solver matrix notebook, separate runtime/memory scripts, original PGD notebooks, and an executed notebook with convergence output |
| `original_code/experiment_c/` | Original three-solver video benchmark, earlier benchmark variants, recovered solver/estimator/offline-evaluation source snapshot |
| `original_results/experiment_c/final_repeated_run/` | Original per-frame measurements, 36 run summaries, final comparison table and environment/settings |
| `original_results/experiment_c/earlier_separate_records/` | Earlier timing, memory, matrix-size and single-solver pose-error records, kept separate |
| `reported_tables/` | Numerical values transcribed from the slides, with source-page columns; these are summaries, not recovered raw measurements |
| `reported_figures/` | Original embedded slide images and PDF excerpt for B/C; original additional uploaded plots |
| `derived/experiment_c/` | Tables and plots regenerated from the original raw C logs, plus audit results |
| `tools/` | Recompute/audit C results; collect missing local source/results |
| `provenance/` | Original-file hashes, extraction provenance and source syntax checks |
| `portable_reconstruction/` | Earlier adapted portable runners and their validation results; **not the original measurement-producing implementation** |

## Verified original Experiment C measurements

These values are the median across six measured runs per solver, with runtime and memory measured in separate replay phases. Runtime is the median of the six per-run mean times. Memory below is the median of the six per-run maximum traced peaks.

| Metric | KKT | SVD | PGD |
|---|---:|---:|---:|
| Pose-estimation runtime (ms) | 8.555109 | 18.809773 | 12.168321 |
| Peak additional **traced** memory (KiB) | 64.373047 | 64.361816 | 64.309082 |
| Successful motion updates (%) | 75.542406 | 75.542406 | 75.542406 |
| Median number of frames with PGD nonconvergence status | 0 | 0 | 6 |

Timing covers `get_A_matrix + get_delR_delt`, including RANSAC, refitting and pose validation. It excludes decoding, optical-flow tracking, depth inference, GUI, encoding, hashing and exports. These are not single solver-call timings or whole-application throughput. Traced memory is not total RAM and can omit native allocations.

The logs contain 18,288 frame rows: three solvers × six runs × two phases × 508 frames. Each run summary excludes the initialization frame, leaving 507 evaluated frames. They cover a replay of video-derived inputs, not an acquisition-time benchmark of an uncached live camera. The original settings describe 640 × 480 processing, recorded depth, seed 7, and a 160-point tracking limit. Preserve those distinctions when presenting these results.

The trajectory-accuracy table in `reported_tables/C_trajectory_accuracy.csv` is a separate evaluation. It is preserved from slide 36; it is not recalculated from the timing logs. Its nearly identical errors do not establish an accuracy advantage for PGD.

## Regenerate and verify the recovered C results

```bash
python -m pip install -r requirements-postprocessing.txt
python tools/verify_and_replot_c.py
```

This runs no solvers. It verifies every per-run summary against frame records, status counts/hashes, recorded input-hash agreement, and the final comparison summary. It regenerates the original video plotting function's curves: median across six runs **at each frame**, with no rolling smoothing. Numeric plot-data CSVs are also exported. The bundled audit passed 180 numeric comparisons. Original input arrays are absent, so their recorded hashes cannot be independently recomputed here.

## Run original Experiment B code

Choose the variant matching the historical run; do not mix memory profilers or treat these variants as interchangeable.

* `original_code/experiment_b/benchmark_three_solvers_matrices.ipynb`: Colab/Linux, Numba + Memray, all three methods, sizes 8 × 9 through 1000 × 9. The notebook's setup cell installs its dependencies. It produces timing, native/Python heap memory, convergence and objective-comparison CSVs/plots.
* `original_code/experiment_b/benchmark_runtime_2d.py`: standalone runtime sweep. Dependencies: NumPy, Numba, Matplotlib, threadpoolctl. Defaults include seven repeats, batch size five and one BLAS thread. Use `--help` for options and `--plot-only` to replot an original CSV.
* `original_code/experiment_b/benchmark_memory_2d.py`: standalone **tracemalloc** sweep, three repeats by default. This profiler has different coverage from Memray.
* `original_code/experiment_b/executed_pgd_runtime_and_iterations.ipynb`: original uploaded executed notebook, unchanged internally. Contains the reported convergence output: 993/993 sizes, median 30 updates, range 3–107, tolerance 1e-10. The full sweep CSV is not embedded.

Any run performed now creates new measurements. It cannot restore the exact historical timing samples. The original B runtime/memory figures are provided as images; their coordinates have not been guessed to create fake raw CSVs.

## Run original Experiment C in the actual project

The original runner is `original_code/experiment_c/benchmark_three_solvers_video.py`. Copy it alongside the project's working `DroneStatePredictor_Offline.py`, retain the current `Helpers` modules and original recording, then run:

```bat
py -m pip install numpy pandas matplotlib numba opencv-python
py benchmark_three_solvers_video.py --repeats 6 --warmups 1 --seed 7
```

The runner always benchmarks KKT/SVD/PGD. It uses `--recording`, `--repeats`, `--warmups`, `--seed`, and `--output-dir`; see `RUNNING.md`. The recovered snapshot alone lacks some project dependencies and the recording. Its offline configuration is from another upload and must not silently replace the historical 640 × 480 configuration in `original_results/.../settings.json`. No claim of a full real-video rerun is made here.

## Recover the remaining files

Use the non-destructive collector on the computer containing the project:

```bat
py tools\collect_missing_local_files.py --project "C:\Users\sheng\Desktop\2026_Geo2Sim" --extra "C:\Users\sheng\Downloads" --output local_evidence.zip
```

It copies matching source/results into a ZIP without modifying originals. Large recordings, video and depth arrays are deliberately excluded. Review its file list before sharing; settings may contain local paths. See `COMPLETENESS.md` for exactly what is still needed.

## Source status

Recovered source files are preserved byte for byte (some paths renamed to their module names); hashes and original filenames are recorded. The matching scripts were recovered from prior saved uploads, but the logs do not record a source commit, so exact historical code revision cannot be proven. Older development variants under `original_code/development_history/` use other settings/algorithms and must not be substituted for the final PGD.

The portable reconstruction remains separate because it adapts geometry and packaging; in particular it replaces some OpenCV operations with NumPy. Its validation results and synthetic timings are not original experiments. No license is newly assigned to the recovered project source.
