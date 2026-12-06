# Measurement and mathematical definitions

## Solvers

Let `M=A.T@A`, `s=norm(M,'fro')`. The Cholesky preconditioner satisfies
`L@L.T=M/s+1e-6*I`. At a unit point y, the scaled tangent gradient is
`(M@y-(y.T@M@y)*y)/s`. Solve `L@L.T@q=-g`, remove `y*(y.T@q)`, and normalize the remainder to d. The minimum on the great circle `cos(theta)*y+sin(theta)*d` uses
`theta=0.5*atan2(-2*y.T@M@d, d.T@M@d-y.T@M@y)`.

Momentum uses `t_next=(1+sqrt(1+4*t*t))/2` and `(t-1)/t_next`. A worsening trial triggers recomputation from the accepted estimate with momentum reset. The relative stationarity residual is `norm(M@f-(f.T@M@f)*f)/s`. Default tolerance is 1e-10, with at most 256 **accepted updates**.

The recovered numerical-rank guards differ: SVD uses the eighth singular value against a relative 1e-8 threshold; KKT uses a machine-precision threshold on the second Gram eigenvalue; PGD uses pivoted, reorthogonalized Gram–Schmidt. Borderline systems can therefore be rejected differently. The PGD guard creates an input-sized working copy. Both this copy and wrapper allocations are included by the new runners' memory region. Do not promise constant total additional memory solely from the 9 × 9 core.

## Time

`perf_counter_ns` measures elapsed wall time. B saves every repeated sample and summarizes each size/solver with the median. C saves every frame time, summarizes each run with its mean and p95, then takes medians across runs. Library warmup and Numba compilation occur before measurement. Thread limits are explicit and the actual detected thread pools are recorded.

C's scope includes matrix assembly and all pose-estimation steps, including RANSAC and refits. It excludes tracking, input reads, rendering, input verification, and trajectory scoring. This is not a whole-application benchmark.

## Memory

Each memory measurement starts a separate `tracemalloc` session after garbage collection. Existing inputs and initial estimator state are already allocated. The result is kept alive until the peak is sampled. Memory calls are never reused as timing samples. In C, profiling runs follow the full same-seed estimator trajectory independently of timing runs.

Peak additional live **tracked** bytes are not allocation volume, process RSS, or total RAM. Native-library and Numba coverage is platform dependent. A NumPy-array probe is recorded but is not proof that every native allocation is visible. Include this caveat with any graph.

## Quality / failures

B records the objective difference from SVD, norm error and stationarity residual. Signed gaps are not clipped. It marks `max_updates`, rank failures, and insufficient rows instead of inventing convergence.

C counts PGD nonconvergence calls, and frames with at least one such call, including rejected RANSAC candidates. An accepted motion may still have a nonconverged PGD hypothesis; those are distinct metrics. Numerical linear-algebra and geometric rejection statuses hold the last pose. Invalid files/inputs stop the run and do not become successful samples.

C uses all post-initialization poses, including held poses. It aligns camera centers with one rotation/translation, applies that rotation to orientations, and does not fit a scale. RPE compares translation vectors and relative rotations between consecutive evaluated poses. With fewer than two evaluated poses, RPE is unavailable, never zero. Meter-valued metrics require recorded depth plus complete ground truth.

Synthetic validation data and historical report values are never mixed with newly measured results.
