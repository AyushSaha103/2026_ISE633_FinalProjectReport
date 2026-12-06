# Validation performed on this package

## Passed locally

- Thirteen standard-library unittest cases: 8×9 nullspace handling, SVD/KKT/PGD objective agreement, unit norm, stationarity, explicit nonconvergence at zero updates, rank/nonfinite rejection, scale invariance, explicit Python backend, epipolar matrix round-trip, RANSAC outlier rejection, known rotation-error calculation, rigid alignment without scale fitting, metric-depth enforcement, monocular metric suppression, input checksums, held-pose behavior, memory probe, and output overwrite protection. See `results/validation/unit_tests.txt`.
- All **993 sizes**, 8×9 through 1000×9, checked numerically using the three solvers. PGD met tolerance on every size; median update count **30**. This was a correctness sweep, **not a full 993-size profiled benchmark**. Its maximum absolute PGD-vs-SVD objective gap was approximately **1.933e-12** on this environment, demonstrating why historical floating-point values must not be promised exactly. See `results/validation/B_numerical_993.csv`.
- Experiment B CLI pipeline across nine sampled sizes spanning 8×9 through 1000×9, with two timing repeats and separate memory profiling: generated per-size/sample/summary CSVs, manifest, PNG and PDF plots. See `results/validation/B_smoke/`.
- Experiment C end-to-end cache/geometry/metrics pipeline on a known six-frame, nonplanar synthetic scene: one warmup per method, two timing replays and two independent memory replays per method. All three methods accepted all five frame updates. This is a sanity check on ideal geometry, not a performance claim about real recordings. See `results/validation/C_synthetic/`.
- Source compilation and command-line help.

## Not validated locally

- The local `2026_Geo2Sim` recording reader, resizer, tracker, and real RGB-D recordings were not accessible. The exporter is based on their uploaded call sites; test a ten-frame export on your local checkout before the full run.
- Numba and OpenCV could not be installed in the restricted validation environment. The pure-Python PGD path and self-contained NumPy geometry were exercised. The recovered Numba core comes from the supplied notebook, but this package's compiled mode must be checked in the team environment. CI is configured to install the fast extra and run tests on Windows/Linux; no remote CI run is claimed.
- A full 993-size timing/memory run with the final compiled backend has not been performed. The full-sweep command and all raw-output collection are supplied. The saved B smoke measurements were collected with a pure-Python backend and must not be presented as the historical benchmark.
- The broader Experiment A baseline is excluded.

Do not copy validation timings into the report as though they were the original video or compiled-PGD measurements. New run manifests record the backend, package versions, measurement scope, and source hashes.
