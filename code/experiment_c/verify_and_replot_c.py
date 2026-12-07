"""Audit original C logs and regenerate tables/plots; never runs the solvers.

Run from any working directory: python tools/verify_and_replot_c.py
Requires numpy, pandas, matplotlib. Writes only to derived/experiment_c.
"""
from pathlib import Path
import ast
import hashlib
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / 'datasets/experiment_c'
    output = ROOT / 'datasets/experiment_c'
    plots_out = ROOT / 'appendix/experiment_c_mujoco_live_video'
    output.mkdir(parents=True, exist_ok=True)
    plots_out.mkdir(parents=True, exist_ok=True)
    frames = pd.read_csv(source / 'per_frame.csv')
    runs = pd.read_csv(source / 'runs.csv')
    saved = pd.read_csv(source / 'comparison_summary.csv').set_index('solver')
    assert len(frames) == 18288 and len(runs) == 36
    assert set(frames.solver) == {'KKT', 'SVD', 'PGD'}
    assert runs.input_sha256.nunique() == 1, 'Upstream input hashes differ'
    checks = []
    count = 0
    def close(label, actual, expected):
        nonlocal count
        assert np.isfinite(actual) and np.isfinite(expected), label
        assert np.isclose(actual, expected, atol=1e-10, rtol=1e-11), (label, actual, expected)
        count += 1
        checks.append({'check': label, 'recomputed': actual, 'saved': expected, 'difference': actual-expected})

    for (phase, solver, repeat), group in frames.groupby(['measurement', 'solver', 'repeat']):
        group = group.sort_values('frame_index')
        assert len(group) == 508 and np.array_equal(group.frame_index, np.arange(508))
        assert group.initialization_frame.sum() == 1 and bool(group.iloc[0].initialization_frame)
        scored = group.loc[~group.initialization_frame]
        record = runs.loc[(runs.measurement == phase) & (runs.solver == solver) & (runs.repeat == repeat)]
        assert len(record) == 1
        row = record.iloc[0]
        assert row.evaluated_frames == len(scored) == 507
        assert json.loads(row.status_counts) == dict(Counter(scored.status))
        assert hashlib.sha256('\n'.join(scored.status).encode()).hexdigest() == row.status_sha256
        assert row.pgd_nonconvergence_status_frames == (scored.status == 'pgd_did_not_converge').sum()
        close(f'{phase}/{solver}/{repeat}/success_percent',
              100*scored.status.isin(['updated_metric','updated_monocular_scale']).mean(), row.successful_updates_percent)
        if phase == 'runtime':
            a = scored.inference_time_ms.to_numpy()
            metrics = {'mean_frame_ms': a.mean(), 'median_frame_ms': np.median(a), 'p95_frame_ms': np.percentile(a,95)}
            assert not group.memory_profiled.any()
        else:
            assert phase == 'memory' and group.memory_profiled.all()
            a = scored.peak_additional_traced_memory_KiB.to_numpy()
            metrics = {'mean_frame_peak_KiB':a.mean(), 'median_frame_peak_KiB':np.median(a),
                       'p95_frame_peak_KiB':np.percentile(a,95), 'max_frame_peak_KiB':a.max()}
        for key, value in metrics.items():
            close(f'{phase}/{solver}/{repeat}/{key}', float(value), float(row[key]))

    # The logs cannot independently reconstruct input arrays; compare recorded hashes
    # and verify the available row counts and timestamps, without claiming otherwise.
    aligned = frames.groupby('frame_index').agg(n_sizes=('A_rows','nunique'),n_times=('video_playback_seconds','nunique'))
    assert (aligned.n_sizes == 1).all() and (aligned.n_times == 1).all()
    timing = runs.loc[runs.measurement == 'runtime']
    memory = runs.loc[runs.measurement == 'memory']
    summary = timing.groupby('solver').agg(
        median_run_mean_ms=('mean_frame_ms','median'),
        median_run_p95_ms=('p95_frame_ms','median'),
        median_successful_updates_percent=('successful_updates_percent','median'),
        median_pgd_nonconvergence_status_frames=('pgd_nonconvergence_status_frames','median'),
    ).join(memory.groupby('solver').agg(
        median_run_max_traced_KiB=('max_frame_peak_KiB','median'),
        median_run_median_traced_KiB=('median_frame_peak_KiB','median'),
    )).reindex(['KKT','SVD','PGD'])
    for solver in summary.index:
        for key in summary.columns:
            close(f'summary/{solver}/{key}',float(summary.loc[solver,key]),float(saved.loc[solver,key]))
    summary.to_csv(output / 'comparison_summary_recomputed.csv')
    pd.DataFrame(checks).to_csv(output/'numeric_checks.csv',index=False)
    # Execute only the recovered plotting function, not the runner's imports,
    # replay logic, or project configuration. No solver or project code executes.
    runner = ROOT/'code/experiment_c/benchmark_three_solvers_video.py'
    tree = ast.parse(runner.read_text())
    fn = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='make_plots')
    namespace = {'pd':pd,'plt':plt}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(runner),'exec'),namespace)
    settings = json.loads((source/'settings.json').read_text())
    namespace['make_plots'](plots_out,frames.to_dict('records'),settings['numba_array_probe_passed'])
    scored = frames.loc[~frames.initialization_frame]
    for phase, metric in [('runtime','inference_time_ms'),('memory','peak_additional_traced_memory_KiB')]:
        curves = scored.loc[scored.measurement==phase].groupby(['solver','frame_index']).agg(
            video_playback_seconds=('video_playback_seconds','first'),value=(metric,'median'))
        curves.to_csv(output/f'{phase}_per_frame_median.csv')
    report = {'status':'PASS','numeric_comparisons':count,'raw_frame_rows':len(frames),'run_rows':len(runs),
              'solvers':list(summary.index),'measured_runs_per_solver_per_phase':6,'frames_per_run':508,
              'scored_frames_per_run':507,'recorded_input_hashes_match':True,'status_hashes_recomputed':True,
              'scope':'Postprocessing existing original C timing/memory logs only; no new performance measurements.',
              'limitations':['Original input arrays/recording are not present, so recorded input hashes cannot be recomputed.',
                             'Original trajectory accuracy summary is separate and is not validated by these timing/memory logs.']}
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
