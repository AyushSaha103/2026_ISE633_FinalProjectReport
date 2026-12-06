# Coverage and remaining recovery work

| Requirement | Status | Evidence / remaining gap |
|---|---|---|
| B original experiment code | Recovered variants | Original notebooks and 2-D scripts preserved; exact historical revision/configuration not recorded |
| B original accuracy/convergence evaluation code | Recovered | Executed PGD notebook contains iteration and three-solver objective evaluation cells |
| B original runtime/memory/iteration curves | Recovered as figures | Slide images and additional original uploaded PNGs preserved |
| B convergence and objective summaries | Preserved | Tables from slides 35/38; notebook stdout supports convergence summary |
| B complete original per-size raw measurements | **Missing** | Need original 993-size timing, memory, iteration and objective CSV exports; original notebook output does not contain all rows |
| C original three-solver benchmark | Recovered | Original combined video runner and earlier separate variants |
| C original PGD/SVD/KKT solver code | Recovered snapshot | All three functions present in recovered EightPointPoseSolver(2).py; byte-preserving rename in snapshot |
| C full historical project and video/depth/calibration inputs | **Incomplete** | Snapshot lacks tracking/recording/shared modules; original recording and source commit are absent |
| C original repeated runtime/memory logs | **Recovered and checked** | 18,288 frame rows, 36 run summaries, six repeats/solver/phase; 180 numeric comparisons passed |
| C runtime/memory tables and plots | **Regenerated from original logs** | Derived CSVs/PNGs, original plot function, raw data and audit all included |
| C reported trajectory accuracy table | Preserved | Exact slide 36 summary, original metric-evaluation function in offline script |
| C all original aligned trajectory inputs/exports | **Missing** | A KKT per-frame error export alone cannot recompute all three aligned trajectory metrics |
| New portable run/evaluation code | Included separately | Adapted package and its own tests; not evidence of original timings or exact historical reproduction |

## Files to look for locally

1. B: `solver_runtime_2d_results/<timestamp>/runtime_results.csv`, `runtime_repeats.csv`, `settings.json`; `solver_memory_2d_results/<timestamp>/memory_results.csv`, repeat CSV and settings.
2. B Colab variants: `pgd_size_benchmark_results/pgd_runtime_vs_matrix_size.csv`, `pgd_memory_vs_matrix_size.csv`, `pgd_iterations_vs_matrix_size.csv`, and `solver_optimization_accuracy.csv` (this last filename is written by the executed notebook's final cell).
3. B combined notebook: `three_solver_matrix_results/<timestamp>/runtime_results.csv`, `memory_results.csv`, `comparison_results.csv`, `comparison_summary.csv`, `settings.json`. These variants are not necessarily the source of every displayed figure: preserve the whole original output folder and settings.
4. C: complete `Helpers/offline_drone_state_estimator/`, required `Helpers/shared/` imports, current `DroneStatePredictor_Offline.py`, and the exact source revision used for the run if available.
5. C trajectory evaluation: camera-to-world ground-truth and estimated poses for each solver, timestamps/frame indices, update statuses, configuration, and summary logs. Rotation/translation matrices are required for independent aligned ATE/RPE recalculation; scalar error columns cannot substitute.
6. C recording: settings identify `Outputs/DataRecordings/2026-11-24_00-46-09_891956-0800`. Retain its RGB/depth/calibration/timestamps or a stable acquisition/download reference. These potentially large assets are not included here.

The collector covers small project source and common CSV/JSON names. It cannot recover unsaved Colab files, omitted pose-array exports, or reconstruct original input recordings. It excludes large data assets; provide those separately if needed. An October Geo2Sim archive was inspected but predates these experiments and does not contain the required offline modules; it was not substituted for the actual project.

## Interpretation limits

* Matching recorded input hashes across runs supports matched upstream inputs, but cannot certify those hashes without the original inputs.
* PGD's small stationarity residual is a stopping criterion, not a general global-optimality guarantee. Reported objective agreement is empirical evidence for the tested matrices.
* All solvers have equal motion-update success rates in the final replay, despite differences in failure-status categories. PGD has six nonconvergence-status frames; do not describe every frame solve as converged.
* Earlier KKT memory export has only 488 rows. Earlier runs are not pooled with the final 508-frame repeated runs.
* Auxiliary `trajectory_metrics.py` has different masking conventions from the offline script: it must not silently replace the evaluation that generated the reported table.
* Postprocessing was run here. Original B Numba/Memray timing and real project video replay were not run here. The portable package's tests are separate from testing those original dependencies.
