# Appendix — Supplementary Diagrams & Plots

This directory contains all visual artifacts, architectural schematics, and experimental plots supporting the main report, organized by experiment.

## 1. Method & Simulation Diagrams (`diagrams/`)
- [fig01_eight_point_correspondences.png](diagrams/fig01_eight_point_correspondences.png) — Frame-to-frame optical-flow keypoint correspondences and epipolar geometry schematic.
- [fig02_kkt_pipeline.png](diagrams/fig02_kkt_pipeline.png) — KKT Lagrangian-to-eigendecomposition solution pipeline.
- [fig03_pgd_algorithm.png](diagrams/fig03_pgd_algorithm.png) — Preconditioned accelerated PGD spherical update algorithm.
- [fig04_mujoco_simulation.jpg](diagrams/fig04_mujoco_simulation.jpg) — Skydio X2 UAV inside the MuJoCo simulation environment.

## 2. Experiment (a): Random Matrices $1 \times 1$ to $1000 \times 1000$ (`experiment_a_random_1x1_to_1Kx1K/`)
- [runtime.png](experiment_a_random_1x1_to_1Kx1K/runtime.png) — Runtime across tall ($m=100$), wide ($n=100$), and square ($n=m$) cross-sections.
- [memory.png](experiment_a_random_1x1_to_1Kx1K/memory.png) — Peak additional traced memory with fitted theoretical bounds.
- [dominance3.png](experiment_a_random_1x1_to_1Kx1K/dominance3.png) — Fastest solver heatmap with bold white regime boundaries (Figure 3 in the report).
- [dominance.png](experiment_a_random_1x1_to_1Kx1K/dominance.png) / [dominance2.png](experiment_a_random_1x1_to_1Kx1K/dominance2.png) — Earlier colormap variants of the solver dominance grid.
- [fig05_3d_runtime_surface.png](experiment_a_random_1x1_to_1Kx1K/fig05_3d_runtime_surface.png) — 3D measured runtime surface across all $(n, m)$ pairs.
- [fig06_3d_memory_surface.png](experiment_a_random_1x1_to_1Kx1K/fig06_3d_memory_surface.png) — 3D measured peak memory surface across all $(n, m)$ pairs.

## 3. Experiment (b): Random Matrices $8 \times 9$ to $1000 \times 9$ (`experiment_b_random_8x9_to_1Kx9/`)
- [runtime_experiment_b.png](experiment_b_random_8x9_to_1Kx9/runtime_experiment_b.png) — Median per-solve runtime vs.\ row count (Figure 4 in the report).
- [fig07_random_n9_runtime.png](experiment_b_random_8x9_to_1Kx9/fig07_random_n9_runtime.png) — Companion runtime plot across $n \times 9$ matrices.
- [fig08_random_n9_memory.png](experiment_b_random_8x9_to_1Kx9/fig08_random_n9_memory.png) / [memory_comparison_running_median.png](experiment_b_random_8x9_to_1Kx9/memory_comparison_running_median.png) — Peak additional traced memory vs.\ row count ($O(nm)$ linear growth for SVD vs.\ constant $O(m^2)$ for KKT/PGD).
- [fig09_pgd_convergence.png](experiment_b_random_8x9_to_1Kx9/fig09_pgd_convergence.png) — PGD iterations to $10^{-10}$ stationarity tolerance across all 993 matrix sizes.
- [fig10_objective_discrepancy.png](experiment_b_random_8x9_to_1Kx9/fig10_objective_discrepancy.png) — Maximum absolute and normalized objective discrepancy of KKT and PGD relative to SVD.

## 4. Experiment (c): MuJoCo Live UAV Video (`experiment_c_mujoco_live_video/`)
- [metrics_experiment_c.png](experiment_c_mujoco_live_video/metrics_experiment_c.png) / [fig12_trajectory_metrics.png](experiment_c_mujoco_live_video/fig12_trajectory_metrics.png) — Trajectory error metric schematic and comparison summary table.
- [fig11_video_matrix_rows.png](experiment_c_mujoco_live_video/fig11_video_matrix_rows.png) — Row count of $A$ ($1 \times 9$ to $160 \times 9$) over video playback time.
- [fig13_video_runtime.png](experiment_c_mujoco_live_video/fig13_video_runtime.png) — Running-median per-frame pose-estimation runtime across six runs.
- [fig14_video_memory.png](experiment_c_mujoco_live_video/fig14_video_memory.png) — Running-median peak additional traced memory across six runs.
- [video_runtime_comparison.png](experiment_c_mujoco_live_video/video_runtime_comparison.png) — Unsmoothed per-frame median pose-estimation runtime regenerated from the 18,288-row Experiment (c) log.
- [video_memory_comparison.png](experiment_c_mujoco_live_video/video_memory_comparison.png) — Unsmoothed per-frame median traced memory regenerated from the 18,288-row Experiment (c) log.
