# Optimizing the State Estimation System for a Skydio X2 UAV with a Monocular Camera

**Authors:** Ayush Saha, Shengjun Sun  
**Course:** ISE 633 (Fall 2026)

This repository hosts the final report, presentation slides, solver/benchmark code, supplementary appendix figures, and experimental datasets for our evaluation of three Rayleigh quotient minimization solvers—**SVD**, **KKT-based minimum eigensolver (`KKT`)**, and **Preconditioned Accelerated Projected Gradient Descent (`Preconditioned PGD`)**—applied to the monocular **8-Point Algorithm** for UAV state estimation.

---

## Repository Structure

```text
2026_ISE633_FinalProjectReport/
├── code/
│   ├── experiment_a/      # Reproducible Experiment (a) solvers, benchmark runner, & plot generator
│   ├── experiment_b/      # Experiment (b) 2D runtime/memory scripts & executed Colab notebooks
│   └── experiment_c/      # Experiment (c) video benchmark, 8-Point solver, trajectory eval, & audit
├── datasets/
│   ├── experiment_a/      # 81-shape grid CSV, theory-fit JSON, & interactive 3D Plotly HTMLs
│   ├── experiment_b/      # 993-size PGD convergence & objective-discrepancy tables + stdout log
│   └── experiment_c/      # 18,288-row replay logs, run summaries, trajectory metrics, & audit outputs
├── appendix/
│   ├── diagrams/                          # Method & MuJoCo simulation schematics (fig01–fig04)
│   ├── experiment_a_random_1x1_to_1Kx1K/  # Experiment (a) cross-sections, heatmaps, & 3D surfaces
│   ├── experiment_b_random_8x9_to_1Kx9/   # Experiment (b) runtime, memory, convergence, & accuracy plots
│   └── experiment_c_mujoco_live_video/    # Experiment (c) trajectory diagram & per-frame video traces
├── report/                # Final Markdown & 3-page Overleaf-ready LaTeX report + main figures
├── slides/                # Final presentation slide deck (PDF & PPTX)
└── requirements.txt       # Python dependencies (numpy, scipy, matplotlib, pandas)
```

---

## Reproducing & Auditing Results

### Experiment (a) — Synthetic Grid ($1 \times 1$ to $1000 \times 1000$)
```bash
pip install -r requirements.txt
python code/experiment_a/run_experiment_a.py
python code/experiment_a/plot_experiment_a.py
```

### Experiment (b) — Random Tall Matrices ($8 \times 9$ to $1000 \times 9$)
```bash
pip install numpy numba matplotlib threadpoolctl
python code/experiment_b/benchmark_runtime_2d.py
python code/experiment_b/benchmark_memory_2d.py
```
*(See `code/experiment_b/executed_pgd_runtime_and_iterations.ipynb` for the 993-size convergence and objective-accuracy run.)*

### Experiment (c) — Live Simulated Video Replay Audit
```bash
python code/experiment_c/verify_and_replot_c.py
```
Recomputes and verifies all 180 summary checks across the 18,288 raw frame measurements in `datasets/experiment_c/` and regenerates the per-frame runtime and memory plots in `appendix/experiment_c_mujoco_live_video/`. *(Full video replay requires the original MuJoCo recording alongside `code/experiment_c/benchmark_three_solvers_video.py`.)*

---

## Summary of Key Findings

- **Experiment (a) (81 shapes, fixed PGD $T=300$):** **SVD** achieves the lowest runtime and auxiliary memory on wide matrices ($m \gg n$); **KKT** wins runtime on tall matrices ($n \gg m$) at $m \le 100$; fixed-step **PGD** is fastest on large square matrices and tall matrices with $m \ge 200$ (without guaranteed global optimality).
- **Experiment (b) (993 sizes, $8 \times 9$ to $1000 \times 9$):** **KKT** achieves the lowest runtime across all 993 row counts with near-constant $O(m^2)$ auxiliary memory, while **Preconditioned PGD** (tolerance $10^{-10}$, max 256 iterations) met tolerance on all 993 sizes (median 30 iterations) and matched SVD within $8 \times 10^{-13}$.
- **Experiment (c) (MuJoCo 30 FPS Skydio X2 RGB-D video, 6 runs/solver):** **KKT** achieved the shortest runtime at **8.56 ms** (**54.5% faster than SVD** at 18.81 ms and **29.7% faster than Preconditioned PGD** at 12.17 ms), with virtually identical trajectory accuracy (**ATE RMSE $\approx 4.518\text{ m}$**, **Trans. RPE RMSE $\approx 0.179\text{ m}$**, **Rot. RPE RMSE $= 2.025^\circ$**), **75.54%** motion-update success rate, and **~64.3 KiB** peak additional traced memory.

---

## Quick Links

- **Final Report (Markdown):** [report/ISE633_Final_Report_rev2.md](report/ISE633_Final_Report_rev2.md)
- **Final Report (LaTeX / Overleaf-ready):** [report/ISE633_Final_Report_rev2.tex](report/ISE633_Final_Report_rev2.tex)
- **Presentation Slides:** [slides/2026-11-24_ISE633_FinalPresentationSlides.pdf](slides/2026-11-24_ISE633_FinalPresentationSlides.pdf)
- **Appendix Index:** [appendix/README.md](appendix/README.md)
- **Benchmark Datasets:** [datasets/README.md](datasets/README.md)
