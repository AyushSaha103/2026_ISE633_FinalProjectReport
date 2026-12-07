"""Generate Experiment (a) plots (runtime.png, memory.png, dominance3.png) from CSV/JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = [
    ("KKT + eigen", "#3977e7", "o", "KKT"),
    ("SVD + nullspace recovery", "#ed9436", "s", "SVD"),
    ("PGD via M", "#16a394", "^", "PGD"),
]


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["n"] = int(r["n"])
        r["m"] = int(r["m"])
        r["runtime_ms"] = float(r["runtime_ms"])
        r["memory_mib"] = float(r["memory_mib"])
    return rows


def predict_theory(method: str, metric: str, n: np.ndarray, m: np.ndarray, coefs: list[float], pgd_iters: int) -> np.ndarray:
    k = np.minimum(n, m)
    if metric == "runtime_ms":
        if method == "KKT + eigen":
            return coefs[0] + coefs[1] * (n * m**2 / 1e9) + coefs[2] * (m**3 / 1e9)
        if method == "SVD + nullspace recovery":
            return coefs[0] + coefs[1] * (n * m * k / 1e9)
        return coefs[0] + coefs[1] * (n * m**2 / 1e9) + coefs[2] * (pgd_iters * m**2 / 1e9)
    if method == "SVD + nullspace recovery":
        return coefs[0] + coefs[1] * ((n + m) * k / 1e6)
    return coefs[0] + coefs[1] * (m**2 / 1e6)


def plot_slices(rows: list[dict], summary: dict, metric: str, ylabel: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
    fits = summary["runtime_fits" if metric == "runtime_ms" else "memory_fits"]
    pgd_iters = int(summary["config"]["pgd_iterations"])

    slices = [
        ("(a) Fixed columns: m = 100", lambda r: r["n"] > 0 and r["m"] == 100, "n", "Rows (n)"),
        ("(b) Fixed rows: n = 100", lambda r: r["n"] == 100 and r["m"] > 0, "m", "Columns (m)"),
        ("(c) Square: n = m", lambda r: r["n"] > 0 and r["n"] == r["m"], "n", "Dimension (d)"),
    ]

    for ax, (title, pred, x_key, xlabel) in zip(axes, slices):
        for method, color, marker, _ in METHODS:
            sub = sorted([r for r in rows if r["method"] == method and pred(r)], key=lambda r: r[x_key])
            x = np.array([r[x_key] for r in sub], dtype=float)
            y = np.array([r[metric] for r in sub], dtype=float)
            ax.plot(x, y, marker=marker, color=color, linewidth=1.6, markersize=4.5, label=method)

            n_arr = np.array([r["n"] for r in sub], dtype=float)
            m_arr = np.array([r["m"] for r in sub], dtype=float)
            y_fit = predict_theory(method, metric, n_arr, m_arr, fits[method]["coefficients"], pgd_iters)
            if metric == "memory_mib":
                ax.plot(x, y_fit, linestyle="--", color=color, linewidth=1.1, alpha=0.85)

        ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(True, which="major", alpha=0.35)
        ax.set_xlim(0, 1030)

    axes[0].set_ylabel(ylabel, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_dominance(rows: list[dict], out_path: Path) -> None:
    dims = sorted({r["n"] for r in rows if r["n"] > 0})
    lookup = {(r["method"], r["n"], r["m"]): r["runtime_ms"] for r in rows if r["n"] > 0}
    colors = {
        "KKT + eigen": np.array([57, 119, 175]) / 255.0,
        "SVD + nullspace recovery": np.array([204, 134, 58]) / 255.0,
        "PGD via M": np.array([46, 139, 125]) / 255.0,
    }
    neutral = np.array([150, 145, 138]) / 255.0

    k = len(dims)
    img = np.zeros((k, k, 3), dtype=float)
    winners = np.empty((k, k), dtype=object)
    speedups = np.zeros((k, k), dtype=float)

    for yi, m in enumerate(dims):
        for xi, n in enumerate(dims):
            times = sorted((lookup[meth, n, m], meth) for meth, _, _, _ in METHODS)
            t1, m1 = times[0]
            t2, m2 = times[1]
            ratio = t2 / t1 if t1 > 0 else 1.0
            winners[yi, xi] = m1
            speedups[yi, xi] = ratio
            blend = min(1.0, max(0.0, (ratio - 1.0) / 2.0))
            if ratio < 1.3:
                img[yi, xi] = (1.0 - blend) * neutral + blend * (0.5 * colors[m1] + 0.5 * colors[m2])
            else:
                img[yi, xi] = (1.0 - blend) * (0.5 * colors[m1] + 0.5 * colors[m2]) + blend * colors[m1]

    fig, ax = plt.subplots(figsize=(7.6, 8.8))
    ax.imshow(img, origin="lower", aspect="auto")

    for yi in range(k):
        for xi in range(k):
            ax.text(xi, yi, f"{speedups[yi, xi]:.2f}x", ha="center", va="center", fontsize=8.5, color="#111111")
            if xi + 1 < k:
                lw = 3.0 if winners[yi, xi] != winners[yi, xi + 1] else 0.8
                ax.plot([xi + 0.5, xi + 0.5], [yi - 0.5, yi + 0.5], color="white", linewidth=lw)
            if yi + 1 < k:
                lw = 3.0 if winners[yi, xi] != winners[yi + 1, xi] else 0.8
                ax.plot([xi - 0.5, xi + 0.5], [yi + 0.5, yi + 0.5], color="white", linewidth=lw)

    ax.set_xticks(range(k))
    ax.set_xticklabels(dims)
    ax.set_yticks(range(k))
    ax.set_yticklabels(dims)
    ax.set_xlabel("Rows (n) of A", fontsize=11)
    ax.set_ylabel("Columns (m) of A", fontsize=11)
    ax.set_title("Fastest Solver for Each A Matrix Shape\nCell values show speedup over runner-up; bold white lines mark regime boundaries", fontsize=11, pad=10)

    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=colors[m], label=lbl) for m, _, _, lbl in METHODS]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Experiment (a) figures from measured CSV/JSON.")
    default_dir = Path(__file__).resolve().parents[2] / "datasets" / "experiment_a"
    parser.add_argument("--data-dir", type=Path, default=default_dir, help="Directory containing CSV and JSON.")
    parser.add_argument("--out-dir", type=Path, default=default_dir, help="Directory to write PNG figures.")
    args = parser.parse_args()

    rows = load_rows(args.data_dir / "experiment_a_measurements.csv")
    summary = json.loads((args.data_dir / "experiment_a_theory_fit_summary.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_slices(rows, summary, "runtime_ms", "Runtime (ms)", args.out_dir / "runtime.png")
    plot_slices(rows, summary, "memory_mib", "Peak traced memory (MiB)", args.out_dir / "memory.png")
    plot_dominance(rows, args.out_dir / "dominance3.png")
    print(f"Wrote runtime.png, memory.png, and dominance3.png to {args.out_dir}")


if __name__ == "__main__":
    main()
