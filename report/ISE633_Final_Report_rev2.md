# Optimizing the State Estimation System for a Skydio X2 UAV with a Monocular Camera

**Authors:** Ayush Saha, Shengjun Sun  
**Course:** ISE 633 (Fall 2026)  
**Date:** 12/02/2026  

---

<mark>TODO: check about abstract shortening</mark>

## Abstract

The 8-Point Algorithm is a standard technique for recovering camera pose from a monocular RGB video stream, forming a foundational component of many modern SLAM pipelines for autonomous robots.

A primary computational bottleneck in the 8-Point Algorithm is solving a homogeneous constrained least-squares subproblem—equivalent to Rayleigh quotient minimization ($\min_{f \neq 0} \frac{f^\top A^\top A f}{f^\top f}$)—which is conventionally reformulated as $\min_{\|f\|_2 = 1} \|Af\|_2^2$ and solved via Singular Value Decomposition (SVD) or Partial SVD.

Because this optimization objective formulation arises across a broad spectrum of problems in computer vision, we focus on evaluating several of the fastest possible solvers for it—namely, a Karush–Kuhn–Tucker (KKT)-based minimum eigensolver, Preconditioned Projected Gradient Descent (PGD), and Singular Value Decomposition (SVD)—and comparing their performance, in terms of runtime, memory, and accuracy, against each other. We formulate our optimization problem using both simulated A matrices of varying sizes and our real A matrices (sized n x 9) computed from actual video feed collected from flying a Skydio X2 drone through a simulated indoor environment.

We identify KKT to perform best, in terms of both runtime and memory, for tall A matrices. PGD performs best for square A matrices, and SVD performs best for wide A matrices. While PGD's performance is similar to KKT across the various A matrix shapes, its convergence to the optimal solution is not always guaranteed.


## Introduction

State estimation for autonomous aerial vehicles operating on resource-constrained hardware has been a central focus of robotics research over the past decades. While conventional localization modalities such as GPS and inertial sensors remain effective in many settings, GPS becomes unreliable in GPS-denied environments, and inertial measurements are susceptible to accumulated drift. These limitations have motivated extensive research into vision-based state estimation, particularly visual odometry (VO) [1] and visual simultaneous localization and mapping (SLAM) [2]. Monocular cameras offer a lightweight, cost-effective sensing modality for these applications, enabling both relative camera pose estimation and three-dimensional reconstruction of the surrounding environment to support autonomous navigation [3].

A classical method for relative camera pose estimation from two camera views is the 8-Point Algorithm, originally introduced by Longuet-Higgins [4] and subsequently improved by Hartley [5]. Given frame-to-frame keypoint correspondences tracked via optical flow between two consecutive video frames, each matched pixel pair viewing the same 3D point contributes one linear equation relating the two camera views. By stacking such linear equations from $n \ge 8$ point correspondences, we form a linear system $Af \approx 0$, where $A \in \mathbb{R}^{n \times 9}$ and $f \in \mathbb{R}^9$. By solving for and further decomposing the entries of $f$, we are able to recover the change in camera pose across the pair of consecutive video frames. Because tracked image coordinates contain measurement noise, solving for $f$ requires minimizing the algebraic residual subject to a non-triviality unit-norm constraint:

$$\min_{f \in \mathbb{R}^9} \|Af\|_2^2 \quad \text{subject to} \quad \|f\|_2 = 1,$$

which is equivalent to the **Rayleigh Quotient minimization** objective:

$$\min_{f \neq 0} \frac{f^\top A^\top A f}{f^\top f} = \lambda_{\min}(A^\top A).$$

Onboard UAV state estimation operates under strict compute, memory, and latency budgets, motivating fast, low-memory solvers for this core optimization problem. We evaluate the following three solver approaches:

- **Singular Value Decomposition (`SVD`):** The conventional, numerically reliable baseline, which computes $A = U \Sigma V^\top$ and selects the right singular vector corresponding to the smallest singular value, though with higher runtime and memory overhead on large systems.
- **KKT-Based Minimum Eigensolver (`KKT`):** Uses Karush–Kuhn–Tucker (KKT) conditions to convert the problem into a smaller eigendecomposition problem of $A^\top A$; this reduces runtime and memory overhead, especially when $A$ is a tall matrix.
- **Preconditioned Accelerated PGD (`Preconditioned PGD`):** Iteratively updates and projects a unit-norm estimate onto the unit sphere using curvature-scaled gradients and momentum, achieving lightweight steps without guaranteeing global optimality.

Because Rayleigh quotient minimization appears broadly across robotics and numerical linear algebra, accelerating this step yields both pose-estimation speedups and general algorithmic insights. Therefore, we benchmark all three solvers across matrices $A$ of varying row and column dimensions to establish a comprehensive baseline characterizing their performance trade-offs across diverse problem instances. The theoretical expectations for their runtime and memory performance are summarized in Tables 1 and 2; in our experiments, we quantitatively test these bounds.

<mark>TODO: check about table removal</mark>

**Table 1: General Theoretical Complexity ($A \in \mathbb{R}^{n \times m}$, $T$ = PGD iteration count)**

| Solver | Time Complexity | Auxiliary Memory | Optimality Guarantee |
| :--- | :--- | :--- | :--- |
| **SVD** | $O(nm \min(n, m))$ | $O((n + m)\min(n, m))$ | Global optimum |
| **KKT** | $O(nm^2 + m^3)$ | $O(m^2)$ | Global optimum |
| **Preconditioned PGD** | $O(nm^2 + m^3 + Tm^2)$ | $O(m^2)$ | Stationary point only |

**Table 2: Dominant Scaling by Matrix Shape**

| Solver | Tall ($n \gg m$) Time | Tall ($n \gg m$) Memory | Wide ($m \gg n$) Time | Wide ($m \gg n$) Memory |
| :--- | :--- | :--- | :--- | :--- |
| **SVD** | $O(nm^2)$ | $O(nm)$ | $O(n^2 m)$ | $O(nm)$ |
| **KKT** | $O(nm^2)$ | $O(m^2)$ | $O(m^3)$ | $O(m^2)$ |
| **Preconditioned PGD** | $O(nm^2 + Tm^2)$ | $O(m^2)$ | $O(m^3 + Tm^2)$ | $O(m^2)$ |


## Experimental Setup

We benchmark **SVD**, **KKT**, and **Preconditioned PGD** across three experimental regimes, measuring per-solve runtime, peak additional traced memory (excluding $A$), and solution accuracy while comparing empirically measured runtime and memory against theoretical complexity bounds:

- **(a) Experiments using randomly sampled A matrices of sizes (1 x 1) to (1K x 1K):** To establish a general baseline across broad Rayleigh Quotient Minimization applications, we evaluate tall, square, and wide matrices $A$ whose entries are drawn from a uniform random distribution over $(-480/2, 480/2)$.
- **(b) Experiments using randomly sampled A matrix of sizes (8 x 9) to (1K x 9):** To empirically characterize solver behavior on arbitrary instances of the 8-Point Algorithm's objective formulation, we test 993 sampled matrices (one per row count from 8 to 1,000) with entries sampled identically to regime (a), and additionally measure solution accuracy and PGD convergence.
- **(c) Experiments using the A matrices actually computed from live video frame-to-frame keypoint correspondences:** To evaluate solver performance and accuracy within our implementation of the 8-Point Algorithm, we construct matrices $A$ (ranging in size from $1 \times 9$ to $160 \times 9$) from two 1-minute, 30 FPS ($640 \times 480$) video sequences captured by the front-facing RGB-D camera onboard a MuJoCo-simulated Skydio X2 UAV. We additionally evaluate trajectory estimation accuracy using ATE RMSE, translational and rotational RPE RMSE, and tracking success rate.

## Methods

### 8-Point Algorithm

For experiment (c), we use the established 8-Point Algorithm [4, 5] as a practical testbed for evaluating the optimization solvers. Sparse keypoint correspondences are detected between consecutive video frames. Given that each correspondence (i.e., each pair of matched pixel coordinates $\mathbf{x}_{1,i}$ and $\mathbf{x}_{2,i}$) must satisfy the epipolar constraint, $\mathbf{x}_{2,i}^\top F\mathbf{x}_{1,i}=0$ (where $F$ is the Fundamental Matrix), we decompose this constraint into a homogeneous linear system $Af\approx 0$, where $A\in\mathbb{R}^{n\times 9}$ and $f=\operatorname{vec}(F^\top)\in\mathbb{R}^9$.

We find the optimal solution to this overdetermined system by solving:

$$f^* = \min_{\|f\|_2=1}\|Af\|_2^2.$$

Once we solve this, we can fill in the values of $F$ from $f^*$ and further decompose it to identify the change in camera position $\Delta t$ and orientation $\Delta R$ across the consecutive video frames.

---

### Fundamental Matrix Solvers

Each solver below addresses the general constrained least-squares subproblem $\min_{\|f\|_2 = 1} \|Af\|_2^2$ for an arbitrary matrix $A \in \mathbb{R}^{n \times m}$ ($m = 9$ in the 8-Point Algorithm, and we allow $n \ge 1$).

#### 1. Singular Value Decomposition (SVD)
SVD directly decomposes $A = U \Sigma V^\top$ without forming $A^\top A$. Because $\|Af\|_2^2 = \|\Sigma V^\top f\|_2^2$ for any unit vector $f$, the global minimizer $f^*$ is the unit right singular vector corresponding to the smallest singular value (the last column of $V$; when $A$ is $8 \times 9$, the full $V^\top$ factor is computed to capture the nullspace direction).

#### 2. Karush–Kuhn–Tucker (KKT)-Based Minimum Eigensolver

The KKT-based approach solves $\min_{\parallel f \parallel_{2} = 1} \parallel Af \parallel_{2}^{2}$ by converting it into an eigenvalue problem. First, we rewrite the objective as $\parallel Af \parallel_{2}^{2} = f^{\top}A^{\top}Af$, and express the constraint as $f^{\top}f = 1$. We combine them into the Lagrangian function: $L(f,\lambda) = f^{\top}A^{\top}Af - \lambda\left( f^{\top}f - 1 \right)$, where $\lambda$ is a real-value Lagrangian multiplier. Setting the derivative with respect to $f$ to zero gives: $2A^{\top}Af - 2\lambda f = 0$, which simplifies to $A^{\top}Af = \lambda f$. Combined with the constraint $f^{\top}f = 1$, we see that any solution to the KKT stationarity condition must be a unit eigenvector of $A^{\top}A$. Multiplying this equation by $f^{\top}$ gives $f^{\top}A^{\top}Af = \lambda$, which shows that $\parallel Af \parallel_{2}^{2}$'s objective value equals the eigenvalue corresponding to the unit eigenvector $f$. By the Rayleigh-Ritz theorem, every unit vector has an objective value at least as large as the smallest eigenvalue of $A^{\top}A$. Therefore, choosing a unit eigenvector associated with that smallest eigenvalue of $A^{\top}A$ gives a global minimum. To summarize, our KKT implementation forms $A^{\top}A$, computes its eigenvalues and eigenvectors using a symmetric eigen-decomposition, and returns the eigenvector associated with the smallest eigenvalue as $f^{*}$.

#### Preconditioned Accelerated Projected Gradient Descent (PGD)

Our preconditioned accelerated projected gradient descent (PGD) solves $\min_{\parallel f \parallel_{2} = 1} \parallel Af \parallel_{2}^{2}$ through repeated updates to $f$ while keeping it at unit length. We first generate a random unit vector $f_{0}$ and prepare curvature information [6] by computing a Cholesky factor $L$ satisfying $LL^{\top} = \frac{A^{\top}A}{\parallel A^{\top}A \parallel_{F}} + 10^{- 6}I$. This factor is computed once and reused throughout iterations to adjust search directions. At each iteration, we check the normalized stationarity residual, $\frac{\parallel A^{\top}Af_{k} - \parallel Af_{k} \parallel_{2}^{2}f_{k} \parallel_{2}}{\parallel A^{\top}A \parallel_{F}}$, and stop if it is at most $10^{- 10}$. Otherwise, momentum factor carries forward part of the previous movement to form a look-ahead point, which we then normalize to obtain $y$. We calculate the scaled tangent gradient $g = \frac{A^{\top}Ay - \parallel Ay \parallel_{2}^{2}y}{\parallel A^{\top}A \parallel_{F}}$ and solve for $q$ in the equation $LL^{\top}q = - g$ to adjust the downhill search direction while taking $\parallel Af \parallel_{2}^{2}$'s curvature information into consideration. Because this adjustment can introduce a component parallel to $y$, we remove that component and normalize the remainder: $d = \frac{q - y\left( y^{\top}q \right)}{\parallel q - y\left( y^{\top}q \right) \parallel_{2}}$. The perpendicular unit vectors $y$ and $d$ define a circle on the unit sphere, parameterized by $f(\theta) = \cos(\theta)y + \sin(\theta)d$. We analytically choose the angle that minimizes $\parallel Af(\theta) \parallel_{2}^{2}$ along this circle and use it to calculate the trial point [7]. If the trial objective exceeds that of the current accepted $f_{k}$, we reset momentum, set $y = f_{k}$, and recompute the direction $d$ and the trial point [8]. We then accept the recomputed trial point. Otherwise, we accept the original trial point. We then conclude this iteration and proceed to the next iteration. The procedure repeats until the stopping tolerance is met or up to 256 iterations have been done.


## Results and Discussion

### (a) Experiments using randomly sampled A matrices of sizes (1 x 1) to (1K x 1K)

We evaluated each of the three solvers—SVD, KKT, and PGD—on 81 different $A$ matrix shapes. Unlike Experiments (b) and (c), which use the 256-iteration Cholesky-preconditioned Nesterov PGD with early stopping described in Methods, Experiment (a) used simplified fixed-step normalized updates ($f \leftarrow \operatorname{normalize}(f - 2\alpha A^\top A f)$, $\alpha = 0.45 / \|A^\top A\|_\infty$) for a fixed $T=300$ iterations without Cholesky preconditioning or early stopping to isolate baseline $O(nm^2 + Tm^2)$ scaling. Figures 1 and 2 show our measured runtime and peak traced auxiliary memory values for select fixed row/column sizes of the $A$ matrix. Figure 2 additionally shows dashed lines indicating the theoretical memory bounds, which we parametrically fit to our measured values.

![Figure 1. Runtime across tall, wide and square A matrices.](runtime.png)

![Figure 2. Auxiliary memory across tall, wide and square A matrices.](memory.png)

These figures demonstrate that SVD achieves the best performance (i.e., lowest runtime and memory usage) for wide $A$ matrices ($m \gg n$). For tall $A$ matrices ($n \gg m$), KKT achieves the lowest runtime at smaller column counts ($m \le 100$), whereas PGD is faster for larger column counts ($m \ge 200$) and on square matrices, while also exhibiting slightly lower traced auxiliary memory than KKT in those regimes. Figure 3 shows a heatmap indicating the fastest solver per distinct $A$ matrix shape and its speedup over its closest runner-up, with bold white boundary lines delineating the regions where each solver achieves the best runtime.

![Figure 3: Relative speedup comparison of the three solvers for the various A matrix shapes tested](dominance3.png)

Our full collected datasets and plots can be found in the Appendix.

### (b) Experiments using randomly sampled A matrix of sizes (8 x 9) to (1K x 9)

We evaluated the runtime, peak additional traced memory usage, and solution accuracy of each solver across all 993 matrix sizes from $8 \times 9$ to $1000 \times 9$ (one matrix per row count). As shown in Figure 4, **KKT** consistently achieved the lowest runtime across the entire range, followed by **SVD**, while **Preconditioned PGD** incurred higher runtime due to its repeated iterative updates. Despite this iterative overhead, **KKT** and **Preconditioned PGD** both matched **SVD**'s optimized objective values to numerical rounding precision (within an absolute difference of $8 \times 10^{-13}$).

![Figure 4: Runtimes per solver across varying-row-sized A matrices](runtime_experiment_b.png)

Here, we employed early stopping for **Preconditioned PGD** using the normalized KKT stationarity criterion; the resulting convergence statistics are summarized in Table 3.

**Table 3: PGD Convergence Results for Experiment (b)**

| **Metric** | **Result** |
| :--- | :--- |
| Number of matrices evaluated | 993 |
| Matrix-size range (rows $\times$ columns) | $8 \times 9$ to $1000 \times 9$ |
| Median PGD iteration count | 30 |
| PGD stopping tolerance met | All 993 sizes |

**SVD** performed worse on these tall $n \times 9$ matrices because its auxiliary memory grows linearly with the row count of $A$ due to storing both singular-vector matrices. In contrast, **KKT** and **Preconditioned PGD** maintained approximately constant auxiliary memory, as fixing the column count at nine keeps the Gram matrix $A^\top A$ and associated working vectors compact—reducing memory overhead and contributing to shorter runtimes for **KKT**.

### (c) Experiments using the A matrices actually computed from live video frame-to-frame keypoint correspondences

To assess real-world performance within our monocular 8-Point Algorithm pipeline, we evaluated **SVD**, **KKT**, and **Preconditioned PGD** across six independent runs per solver on the two simulated 30 FPS Skydio X2 video sequences (measuring runtime and memory in separate replays to avoid profiling overhead). Alongside computational efficiency, we evaluated end-to-end pose estimation using three trajectory error metrics—illustrated in Figure 5—and pipeline reliability:

- **Absolute Trajectory Error (ATE RMSE):** Overall global position error across the trajectory following rigid alignment without scale adjustment.
- **Translational and Rotational Relative Pose Error (RPE RMSE):** Frame-to-frame translational and rotational drift between consecutive processed frames.
- **Motion-Update Success Rate (Tracking Success Rate):** Percentage of consecutive frame pairs whose solved relative pose passed validity checks and was accumulated into the estimated trajectory. For the remaining frame pairs (e.g., frames with insufficient tracked correspondences or parallax), we still solved the optimization objective and recorded solver runtime and memory for benchmarking, but skipped accumulating their predicted pose estimates into the trajectory.

![Figure 5: Metrics Employed for Camera Pose Estimation Accuracy](metrics_experiment_c.png)

#### Computational Efficiency (Runtime and Memory)

Table 4 reports the median per-run mean runtime and median per-run peak additional traced memory across the six experimental runs. **KKT** achieved the shortest runtime at **8.56 ms**—representing a **54.5% reduction relative to SVD (18.81 ms)** and a **29.7% reduction relative to Preconditioned PGD (12.17 ms)**. Although all three solvers meet the 33.3 ms per-frame budget of a 30 FPS stream on a single CPU core, **KKT** leaves substantially more compute headroom for downstream mapping and control.

**Table 4: Video-Based Runtime and Memory Performance**

| Metric | KKT | SVD | Preconditioned PGD |
| :--- | ---: | ---: | ---: |
| Runtime (ms) | **8.56** | 18.81 | 12.17 |
| Additional traced memory (KiB) | 64.37 | 64.36 | 64.31 |

In contrast to Experiment (b), all three solvers exhibited nearly identical additional traced memory (64.31–64.37 KiB). Because the video-derived $A$ matrices remain relatively small ($1 \times 9$ to $160 \times 9$) and shared pose-estimation allocations dominate peak traced memory during live execution, solver-specific memory differences are negligible in the end-to-end pipeline.

#### Trajectory Accuracy and Pipeline Reliability

As shown in Table 5, all three solvers produced virtually identical trajectory accuracy—with ATE RMSE around **4.518 m**, translational RPE RMSE around **0.179 m**, and rotational RPE RMSE of **2.025°**—alongside an identical **75.54%** motion-update success rate (the $4.3 \times 10^{-5}\text{ m}$ ATE difference for **Preconditioned PGD** is negligible and within numerical noise, and the remaining 24.46% of frames were benchmarked for solver performance without accumulating their poses).

**Table 5: Trajectory Accuracy and Motion-Update Reliability**

| Metric | KKT | SVD | Preconditioned PGD |
| :--- | ---: | ---: | ---: |
| ATE RMSE (m) | 4.518007 | 4.518007 | 4.517964 |
| Translational RPE RMSE (m) | 0.178942 | 0.178942 | 0.178941 |
| Rotational RPE RMSE (°) | 2.025067 | 2.025067 | 2.025067 |
| Motion-update success rate | 75.54% | 75.54% | 75.54% |

Overall, **KKT** achieved a **54.5% runtime reduction relative to SVD** and a **29.7% reduction relative to Preconditioned PGD** without appreciable differences in trajectory accuracy, pipeline reliability, or memory consumption. Taken together with Experiments (a) and (b), these results strongly favor **KKT** for our nine-column monocular pose-estimation problem, while confirming that solver choice for general Rayleigh quotient minimization depends on the input matrix aspect ratio (**SVD** for wide, **KKT** for tall, and **Preconditioned PGD** for large square matrices).



## Conclusion

In this work, we benchmarked three computationally efficient approaches to solving the Rayleigh quotient minimization problem—SVD, KKT-based eigendecomposition, and preconditioned accelerated PGD—across a broad range of matrix dimensions, including tall, square, and wide configurations. Our experiments characterized their runtime, memory consumption, and solution accuracy, providing practical insights into solver selection under resource constraints.

We further integrated these solvers into a monocular visual odometry pipeline, employing the 8-Point Algorithm for fundamental matrix estimation and relative camera pose recovery from live RGB video. All three solvers demonstrated real-time performance on a single CPU core while achieving reasonable trajectory estimation accuracy, highlighting their potential for resource-constrained robotic systems.

Future work will investigate iterative eigensolvers, evaluate performance across a more diverse collection of video sequences, and extend the visual odometry pipeline toward a comprehensive SLAM system incorporating landmark detection and factor graph-based optimization.

---

## Teammate Contributions

- **Ayush Saha** led overall project coordination and report structuring, authoring the Abstract, Introduction, Experimental Setup, and theoretical complexity analysis. He also architected and implemented the monocular 8-Point Algorithm visual odometry pipeline, encompassing MuJoCo Skydio X2 simulation data collection, frame-to-frame keypoint tracking, linear system construction ($Af \approx 0$), relative pose decomposition, and the baseline SVD solver.
- **Shengjun Sun** contributed to solver development, empirical benchmarking, and comparative performance evaluation across matrix regimes. Specifically, he formulated and implemented the KKT-based minimum eigensolver and Preconditioned Accelerated PGD algorithms, executed and analyzed the synthetic scaling, convergence, objective accuracy, and live-video experiments, and synthesized the resulting solver-selection conclusions.

---

## References

[1] D. Scaramuzza and F. Fraundorfer, “Visual Odometry: Part I – The First 30 Years and Fundamentals,” IEEE Robotics & Automation Magazine, vol. 18, no. 4, pp. 80–92, 2011. https://doi.org/10.1109/MRA.2011.943233

[2] C. Cadena et al., “Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age,” IEEE Transactions on Robotics, vol. 32, no. 6, pp. 1309–1332, 2016. https://doi.org/10.1109/TRO.2016.2624754

[3] R. Mur-Artal, J. M. M. Montiel, and J. D. Tardós, “ORB-SLAM: A Versatile and Accurate Monocular SLAM System,” IEEE Transactions on Robotics, vol. 31, no. 5, pp. 1147–1163, 2015. https://doi.org/10.1109/TRO.2015.2463671

[4] H. C. Longuet-Higgins, “A computer algorithm for reconstructing a scene from two projections,” *Nature*, vol. 293, pp. 133–135, 1981. https://doi.org/10.1038/293133a0

[5] R. I. Hartley, “In defense of the eight-point algorithm,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 19, no. 6, pp. 580–593, 1997. https://doi.org/10.1109/34.601246

[6] **Preconditioning and positive-definite matrix modification:** J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006. This provides background on curvature-based search directions, preconditioning, and adding a multiple of the identity. [Author’s book website](https://users.iems.northwestern.edu/~nocedal/book/toc.html).

[7] **Tangent-space projection and optimization on the unit sphere:** P.-A. Absil, R. Mahony, and R. Sepulchre, *Optimization Algorithms on Matrix Manifolds*, Princeton University Press, 2008. This provides the geometric framework for constrained search directions and movement on a manifold. [Authors’ book website](https://sites.uclouvain.be/absil/amsbook/).

[8] **Restarting accelerated gradient methods:** B. O’Donoghue and E. Candès, “Adaptive Restart for Accelerated Gradient Schemes,” arXiv:1204.3982, 2012. This provides background on resetting momentum during accelerated optimization. [Paper](https://arxiv.org/abs/1204.3982).

---

## Appendix

All collected benchmark datasets, supplementary plots and figures, and source code for our solvers and evaluation are available in our project repository: [https://github.com/AyushSaha103/2026_ISE633_FinalProjectReport](https://github.com/AyushSaha103/2026_ISE633_FinalProjectReport).

