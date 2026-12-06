THREE-SOLVER BENCHMARKS: KKT, SVD AND CURRENT PRECONDITIONED ACCELERATED PGD

1. RANDOM MATRICES -- GOOGLE COLAB

Upload benchmark_three_solvers_matrices.ipynb to Google Colab. Select Runtime >
Run all. No project files are required. The notebook installs Numba and Memray
if needed. Use a Linux Colab runtime.

Default experiment:
- Every size from 8 x 9 through 1000 x 9, one standard-normal random A per size.
- The same A and reproducible initial PGD vector are used for each method.
- Twelve unprofiled timing repeats and three separate memory repeats per method.
- Numba compilation and numerical-library/profiler warm-ups are excluded.
- Order changes across repeats to reduce ordering bias.
- KKT threshold 1e-10; PGD limit 256. Failed/stopped cases are marked.

The first test may take several minutes, especially memory profiling. To check
installation quickly, set SIZES = [8, 96, 1000], then restore range(8, 1001).

Outputs in three_solver_matrix_results/<timestamp>/:
  matrix_runtime_comparison.png
  matrix_memory_comparison.png
  runtime_results.csv
  memory_results.csv
  comparison_results.csv
  comparison_summary.csv
  settings.json

Memory is additional peak live Python/native heap allocations measured by
Memray during a solver call. Input A, the initial vector, compilation and
imports already exist outside profiling. This is not total RAM. NumPy and
Numba array probes must pass before measurements. A passing array probe does
not prove that every possible native allocator is visible. Other threads in
the notebook process can also contribute allocations; keep the runtime idle.

Scope: unit-vector optimization plus each solver's own numerical rank guard.
SVD/KKT retain their decomposition-based guards; PGD retains its Gram-Schmidt
guard. There is no point normalization, final 3x3 rank-two SVD, or trajectory
processing here. These kernels reproduce the objective-solving stage, not the
complete solve_fundamental function. Metrics and reference-objective evaluation
are outside both measured regions. Direct decompositions also use internal
iterations; their iteration counts are not reported as PGD iterations.

2. RECORDED VIDEO -- YOUR WINDOWS PROJECT

Copy benchmark_three_solvers_video.py next to DroneStatePredictor_Offline.py:
  C:\Users\sheng\Desktop\2026_Geo2Sim\

Keep your current EightPointPoseSolver.py with these three functions:
  solve_fundamental_KKT
  solve_fundamental_SVD
  solve_fundamental_pgd

Install plotting/benchmark dependencies using your normal Python interpreter:
  py -m pip install numpy pandas matplotlib numba
Your project's existing OpenCV and estimator dependencies must also work.

Run from the project folder:
  py benchmark_three_solvers_video.py

Optional explicit recording and repetitions:
  py benchmark_three_solvers_video.py --repeats 6 --recording "C:\path\to\recording"

No edits to DroneStatePredictor_Offline.py or the solver module are required.
The benchmark imports the offline script for its existing recording, tracker,
estimator and depth settings. It changes solver selection only within the
benchmark process, then restores it. If your local project APIs have changed,
share the traceback and the current files so the adapter can be updated.

For each of two phases (runtime and memory), the script performs one unreported
full-video warm-up per solver and six measured replays per solver. The default
six replay orders cover all six solver permutations. Every replay starts with
a fresh tracker/estimator and the same seeds. Input hashes verify that frame
correspondences, calibration, depth and timestamps match. Actual RANSAC paths,
hypotheses and refits can differ by solver; this is a pose-pipeline comparison
on matched upstream inputs, not a fixed-A microbenchmark.

Runtime scope: get_A_matrix + get_delR_delt, including RANSAC, refits and pose
validation. Memory covers the same calls, in different replays. Initialization
is excluded from summaries and plots. Image tracking, decoding, depth inference,
display, 3D viewer, video encoding, hashing and exports are excluded. There are
no playback waits. These timings are not whole-application throughput.

WINDOWS MEMORY LIMITATION:
All three methods use tracemalloc for peak additional live tracked allocations
per pose-estimation call. Existing inputs and previously allocated objects are
excluded; native-library workspaces and other processes can be untracked.
This is not total process RAM and does not guarantee complete native-memory
comparison. A compiled-array visibility probe is recorded in settings.json;
if it fails, the script prints a warning and annotates the memory plot.
Never combine these memory values with the Memray matrix results in a single
ranking. Compare all three methods within the same experiment and scope.

Outputs in Outputs\ThreeSolverBenchmark\<timestamp>\:
  video_runtime_comparison.png
  video_memory_comparison.png
  runs.csv
  per_frame.csv
  comparison_summary.csv
  settings.json

Each video curve is the median across six runs for each frame, without rolling
smoothing. The summary table uses the median of the six run-mean runtimes and
the median of the six per-run maximum memory peaks. Raw rows remain available.
Status counts and PGD nonconvergence frame statuses are saved. Failure counts
are frame statuses, not counts of rejected RANSAC hypotheses. If one method
performs fewer successful updates, interpret speed alongside the saved success
rates and statuses. Completed replays are saved progressively.

VALIDATION PERFORMED HERE

Notebook syntax and three-size numerical/sweep/export/plot checks passed using
ordinary Python execution of the same PGD numerical kernels. Video replay,
ordering, input hashing, phase separation, failure status exports, plots and
solver restoration were tested with mock project I/O. Full Numba/Memray runs
and real project/video execution need your Colab/project environment; they
were not run here. No measured performance results are bundled or invented.
