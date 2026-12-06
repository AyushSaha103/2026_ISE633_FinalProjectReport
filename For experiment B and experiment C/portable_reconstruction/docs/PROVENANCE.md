# Source provenance and deliberate changes

## Recovered inputs

- `preconditioned_pgd_runtime_vs_size (3).ipynb`: recovered the six numerical PGD helper/core functions, including the pivoted rank guard, Cholesky solves, cancellation-aware objective comparison, momentum, restart, and convergence flags. The numerical source remains in `pgd.py`; only backend selection and pure-Python call-graph construction were added around it.
- `EightPointPoseSolver(1).py`: source for normalization, epipolar inlier scoring, RANSAC/refits, positive-depth/reprojection/parallax checks, depth-scale recovery, and depth-consistency checks.
- `EightPointCameraPoseEstimator.py`: source for settings, camera-state composition, frame rejection/hold behavior, and one-frame calibration advancement.
- `DroneStatePredictor_Offline(2).py`: source for tracker settings and trajectory metric conventions (post-initialization evaluation, rigid metric alignment, and consecutive-frame RPE).
- `comparison_summary.csv` and report tables: preserved only under `results/historical/`, never read as new measurements.

## Deliberate adaptations

The uploaded files referenced missing Geo2Sim modules. A portable cache and exporter replace hard-coded Windows paths and GUI dependencies. The exporter reuses the actual local tracker/reader/resizer instead of claiming those missing modules were recovered. That host integration still requires validation on the real checkout.

The estimator now receives a solver instance explicitly, rather than using a global solver selector. All methods share the surrounding validation, RANSAC settings, and cached frame inputs. Per-run RNG is reset. Ground-truth initialization is explicit and later truth stays in the evaluator.

Essential-matrix decomposition and homogeneous triangulation use standard NumPy SVD/batched DLT rather than OpenCV calls, so the computational geometry is self-contained. This is mathematically equivalent for valid ideal inputs but not numerically or temporally identical. It can change candidate tie-breaking, failure statuses, and measured video runtime versus the historical evaluation. No claim of exact historical reproduction is made.

New wrappers include validation/rank guards in the numerical region and measure all traced allocations in that region. In particular the PGD rank guard copies A. Compiler/library allocation visibility can change memory curves. The report's historical flat traced-memory curves are observations, not enforced outcomes.

The B random generator follows the uploaded notebook's standard-normal sampling, seeded per row count. This is separate from Experiment A's uploaded HTML benchmark, which used alternating uniform ranges and 300-step ordinary Gram-based PGD. That Experiment A baseline is not used here.

## References supporting techniques

1. R. I. Hartley, “In Defense of the Eight-Point Algorithm,” IEEE TPAMI 19(6), 580–593, 1997. doi:10.1109/34.601246.
2. J. Nocedal and S. J. Wright, Numerical Optimization, 2nd ed., Springer, 2006. https://users.iems.northwestern.edu/~nocedal/book/toc.html
3. P.-A. Absil, R. Mahony, and R. Sepulchre, Optimization Algorithms on Matrix Manifolds, Princeton University Press, 2008. https://sites.uclouvain.be/absil/amsbook/
4. B. O'Donoghue and E. Candès, “Adaptive Restart for Accelerated Gradient Schemes,” arXiv:1204.3982, 2012. https://arxiv.org/abs/1204.3982

These references support components. They are not a proof of accelerated/global convergence for this exact combined sphere algorithm. Source ownership and the destination repository's license remain with the project authors; no new license is assigned by this package.
