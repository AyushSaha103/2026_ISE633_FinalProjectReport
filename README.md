# Optimizing the State Estimation System for a Skydio X2 UAV with a Monocular Camera

**Authors:** Ayush Saha, Shengjun Sun  
**Course:** ISE 633 (Fall 2026)

This repository hosts the final report, presentation slides, supplementary appendix figures, and benchmark datasets for our evaluation of three Rayleigh quotient minimization solvers—**SVD**, **KKT-based minimum eigensolver (`KKT`)**, and **Preconditioned Accelerated Projected Gradient Descent (`Preconditioned PGD`)**—applied to the monocular **8-Point Algorithm** for UAV state estimation.

---

## Repository Structure

```text
2026_ISE633_FinalProjectReport/
├── solvers.py                 # Experiment (a) solvers: KKT + eigen, SVD + nullspace recovery, PGD via M
├── run_experiment_a.py        # Reproducible Experiment (a) benchmark & NNLS theory-fit runner
├── plot_experiment_a.py       # Generates runtime.png, memory.png, and dominance3.png from CSV/JSON
├── requirements.txt           # Python dependencies (numpy, scipy, matplotlib)
├── report/                    # Final Markdown & 3-page Overleaf-ready LaTeX report + embedded figures
├── slides/                    # Final presentation slide deck (PDF & PPTX)
├── appendix/                  # Supplementary diagrams and plots organized by Experiments (a), (b), and (c)
│   ├── diagrams/
│   ├── experiment_a_random_1x1_to_1Kx1K/
│   ├── experiment_b_random_8x9_to_1Kx9/
│   └── experiment_c_mujoco_live_video/
└── datasets/                  # Interactive Plotly HTML benchmarks, extracted CSV measurements, & theory fits
```

## Reproducing Experiment (a)

```bash
pip install -r requirements.txt
python run_experiment_a.py --output-dir datasets
python plot_experiment_a.py --data-dir datasets --out-dir datasets
```

This runs all 3 solvers across the 90 seeded matrix grid points ($n, m \in \{0, 1, 32, 100, 200, 350, 500, 700, 850, 1000\}$, $m > 0$; seed `20261130`; single BLAS thread; fixed $T = 300$ PGD iterations), exports `experiment_a_measurements.csv` and `experiment_a_theory_fit_summary.json`, and plots `runtime.png`, `memory.png`, and `dominance3.png`.

---

## Summary of Key Findings

- **Experiment (a) — General Random Matrices ($1 \times 1$ to $1000 \times 1000$, 81 shapes, fixed PGD $T=300$):**
  - **SVD** achieves the lowest runtime and auxiliary memory on wide matrices ($m \gg n$).
  - **KKT** achieves the lowest runtime on tall matrices ($n \gg m$) at smaller column counts ($m \le 100$).
  - **PGD** is fastest on large square matrices and tall matrices with larger column counts ($m \ge 200$), though fixed-iteration PGD does not guarantee global optimality.
- **Experiment (b) — 8-Point–Shaped Random Matrices ($8 \times 9$ to $1000 \times 9$, 993 sizes):**
  - **KKT** consistently achieves the lowest runtime across all 993 row counts while maintaining near-constant $O(m^2)$ auxiliary memory.
  - **Preconditioned PGD** (early stopping at $10^{-10}$ tolerance, max 256 iterations) met tolerance on all 993 sizes (median 30 iterations) and matched SVD's objective within $8 \times 10^{-13}$.
- **Experiment (c) — Live Simulated Skydio X2 Video ($1 \times 9$ to $160 \times 9$, 6 runs/solver):**
  - **KKT** achieved the shortest runtime at **8.56 ms** (**54.5% faster than SVD** at 18.81 ms and **29.7% faster than Preconditioned PGD** at 12.17 ms), comfortably within the 33.3 ms 30 FPS frame budget.
  - All three solvers yielded virtually identical trajectory accuracy (**ATE RMSE $\approx 4.518\text{ m}$**, **Trans. RPE RMSE $\approx 0.179\text{ m}$**, **Rot. RPE RMSE $= 2.025^\circ$**), **75.54%** motion-update success rate, and **~64.3 KiB** peak additional traced memory.

---

## Quick Links

- **Final Report (Markdown):** [report/ISE633_Final_Report_rev2.md](report/ISE633_Final_Report_rev2.md)
- **Final Report (LaTeX / Overleaf-ready):** [report/ISE633_Final_Report_rev2.tex](report/ISE633_Final_Report_rev2.tex)
- **Presentation Slides:** [slides/2026-11-24_ISE633_FinalPresentationSlides.pdf](slides/2026-11-24_ISE633_FinalPresentationSlides.pdf)
- **Appendix Index:** [appendix/README.md](appendix/README.md)
- **Benchmark Datasets:** [datasets/README.md](datasets/README.md)
