"""Plots always read measured CSVs; no historical constants enter new figures."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .solvers import METHODS

COLORS={"KKT":"#3977e7","SVD":"#ed9436","PGD":"#16a394"}

def read_csv(path):
    with Path(path).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=200,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)

def plot_b(folder):
    folder=Path(folder);rows=read_csv(folder/"per_size.csv")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for method in METHODS:
        records=sorted([r for r in rows if r["solver"]==method],key=lambda r:int(r["rows"]))
        x=[int(r["rows"]) for r in records]
        axs[0].plot(x,[float(r["runtime_median_ms"])*1000 for r in records],label=method,color=COLORS[method])
        axs[1].plot(x,[float(r["peak_traced_bytes"])/1024 for r in records],label=method,color=COLORS[method])
    for ax,title,ylabel in zip(axs,["Experiment B: measured runtime","Experiment B: additional tracked memory"],["Median runtime per solve (µs)","Peak additional tracked memory (KiB)"]):
        ax.set(title=title,xlabel="Rows of A (9 columns)",ylabel=ylabel);ax.grid(alpha=.2);ax.legend();ax.set_ylim(bottom=0)
    save(fig,folder,"runtime_memory")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    records=sorted([r for r in rows if r["solver"]=="PGD"],key=lambda r:int(r["rows"]))
    x=np.array([int(r["rows"]) for r in records]);y=np.array([int(r["updates"]) for r in records]);ok=np.array([r["status"]=="converged" for r in records])
    axs[0].plot(x,y,color=COLORS['PGD'],lw=1,label="Executed updates")
    if (~ok).any():axs[0].scatter(x[~ok],y[~ok],marker="x",color="red",label="Tolerance not met")
    axs[0].set(title=f"PGD: {ok.sum()} / {len(ok)} sizes met tolerance",xlabel="Rows of A (9 columns)",ylabel="Updates");axs[0].legend();axs[0].set_ylim(bottom=0)
    for method in METHODS:
        r=sorted([v for v in rows if v["solver"]==method],key=lambda v:int(v["rows"]))
        axs[1].plot([int(v["rows"]) for v in r],[float(v['objective_gap_absolute']) for v in r],label=method,color=COLORS[method])
    axs[1].set(title="Absolute objective difference from SVD",xlabel="Rows of A (9 columns)",ylabel="Absolute objective difference");axs[1].legend();axs[1].set_ylim(bottom=0)
    for ax in axs:ax.grid(alpha=.2)
    save(fig,folder,"convergence_objective")

def plot_c(folder):
    folder=Path(folder);data=read_csv(folder/"comparison_summary.csv")
    records={r["solver"]:r for r in data}
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,key,title,unit in [(axs[0],"median_run_mean_ms","Runtime: median of per-run means","ms"),(axs[1],"median_run_max_traced_KiB","Memory: median of per-run peaks","KiB")]:
        vals=[float(records[k][key]) for k in METHODS]
        bars=ax.bar(METHODS,vals,color=[COLORS[k] for k in METHODS]);ax.bar_label(bars,fmt="%.2f",padding=4)
        ax.set(title=title,ylabel=unit);ax.set_ylim(0,max(vals)*1.25 if max(vals)>0 else 1);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("Experiment C: measured pipeline stage (not total application)")
    save(fig,folder,"runtime_memory")
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,key,title in zip(axs.ravel(),["ate_rmse_m","translation_rpe_rmse_m","rotation_rpe_rmse_degrees","median_successful_updates_percent"],["ATE RMSE (m)","Translational RPE RMSE (m)","Rotational RPE RMSE (degrees)","Motion-update success (%)"]):
        if any(records[k][key]=="" for k in METHODS):
            ax.text(.5,.5,"Not evaluated: metric depth and ground truth required",ha="center",va="center",wrap=True,transform=ax.transAxes);ax.set_axis_off();continue
        vals=[float(records[k][key]) for k in METHODS];bars=ax.bar(METHODS,vals,color=[COLORS[k] for k in METHODS]);ax.bar_label(bars,fmt="%.6f" if key!="median_successful_updates_percent" else "%.2f",padding=4)
        ax.set(title=title);ax.set_ylim(0,100 if key=="median_successful_updates_percent" else max(max(vals)*1.3,1e-6));ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("Experiment C: median per-run trajectory errors; held poses included")
    save(fig,folder,"accuracy")
