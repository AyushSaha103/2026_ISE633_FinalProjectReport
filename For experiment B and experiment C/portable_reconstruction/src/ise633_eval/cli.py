"""Command-line entry points; all data paths and run settings are explicit."""
import argparse
import sys
from threadpoolctl import threadpool_limits
from .solvers import SolverConfig

def parser():
    p=argparse.ArgumentParser(description="ISE633 Experiment B/C evaluation. See README.md for measurement scope.")
    sub=p.add_subparsers(dest="command",required=True)
    def solver_options(q):
        q.add_argument('--output',required=True,help='New/empty output directory')
        q.add_argument('--seed',type=int,default=42)
        q.add_argument('--threads',type=int,default=1)
        q.add_argument('--backend',choices=['auto','python','numba'],default='auto')
        q.add_argument('--tolerance',type=float,default=1e-10)
        q.add_argument('--max-updates',type=int,default=256)
        q.add_argument('--rank-tolerance',type=float,default=1e-8)
        q.add_argument('--shift',type=float,default=1e-6)
        q.add_argument('--initial-seed',type=int,default=42)
    b=sub.add_parser('b',help='Sweep random N x 9 matrices')
    solver_options(b)
    b.add_argument('--min-rows',type=int,default=8)
    b.add_argument('--max-rows',type=int,default=1000)
    b.add_argument('--step',type=int,default=1)
    b.add_argument('--repeats',type=int,default=15)
    c=sub.add_parser('c',help='Evaluate a shared cached video sequence')
    solver_options(c);c.set_defaults(seed=7)
    c.add_argument('--cache',required=True)
    c.add_argument('--repeats',type=int,default=6)
    c.add_argument('--warmups',type=int,default=1)
    c.add_argument('--ransac-iterations',type=int,default=96)
    c.add_argument('--monocular',action='store_true',help='No depth scale; omit meter-valued trajectory errors')
    e=sub.add_parser('export-geo2sim',help='Use local Geo2Sim recording reader and optical-flow tracker')
    e.add_argument('--repo',required=True)
    e.add_argument('--recording',required=True)
    e.add_argument('--output',required=True)
    e.add_argument('--width',type=int,default=640);e.add_argument('--height',type=int,default=480)
    e.add_argument('--max-frames',type=int,default=0,help='0 means all frames')
    e.add_argument('--monocular',action='store_true')
    demo=sub.add_parser('demo',help='Create a small synthetic 3D scene/cache for validation')
    demo.add_argument('--output',required=True);demo.add_argument('--frames',type=int,default=6)
    demo.add_argument('--points',type=int,default=48);demo.add_argument('--seed',type=int,default=8)
    plot=sub.add_parser('plot',help='Regenerate plots from measured CSV files')
    plot.add_argument('experiment',choices=['b','c']);plot.add_argument('--results',required=True)
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command in ('b','c'):
            if args.threads<1:raise ValueError('--threads must be positive')
            config=SolverConfig(args.tolerance,args.max_updates,args.rank_tolerance,args.shift,args.initial_seed,args.backend)
            if config.resolved_backend=='python':
                print('PGD backend: pure Python. Valid for correctness, slower than compiled historical runs. Install [fast] for Numba.',file=sys.stderr)
            with threadpool_limits(limits=args.threads):
                if args.command=='b':
                    from .experiment_b import run
                else:
                    from .experiment_c import run
                output=run(args,config)
        elif args.command=='export-geo2sim':
            from .export_geo2sim import export
            if args.width<1 or args.height<1 or args.max_frames<0:raise ValueError('Invalid resolution/frame limit')
            output=export(args)
        elif args.command=='demo':
            from .synthetic import create
            output=create(args)
        else:
            from .plotting import plot_b,plot_c
            (plot_b if args.experiment=='b' else plot_c)(args.results)
            output=args.results
        print(f'Completed: {output}')
    except KeyboardInterrupt:
        if hasattr(args, 'output'):
            from pathlib import Path
            import json
            from .common import write_json
            manifest_path = Path(args.output) / 'manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest.get('state') == 'running':
                    manifest['state'] = 'interrupted'
                    write_json(manifest_path, manifest)
        print('Interrupted. Partial outputs, if present, are not a completed run.', file=sys.stderr)
        return 130
    except (ValueError,RuntimeError,FileExistsError,FileNotFoundError) as exc:
        # Never alter a previous completed run on an output-directory conflict.
        if hasattr(args, 'output') and not isinstance(exc, FileExistsError):
            from pathlib import Path
            import json
            from .common import write_json
            manifest_path = Path(args.output) / 'manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest.get('state') == 'running':
                    manifest.update(state='failed', error=str(exc))
                    write_json(manifest_path, manifest)
        print(f'Error: {exc}',file=sys.stderr)
        return 2
    return 0
