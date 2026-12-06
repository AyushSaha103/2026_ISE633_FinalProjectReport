r"""Collect small source/results files from your actual project for final recovery.

Does not execute project code or alter originals. Review the generated ZIP before
sharing: settings can contain local paths. Videos/depth arrays are excluded.
Example:
  py tools/collect_missing_local_files.py --project C:\Users\sheng\Desktop\2026_Geo2Sim --extra C:\Users\sheng\Downloads --output local_evidence.zip
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

RESULT_NAMES = {
    'runtime_results.csv','runtime_repeats.csv','memory_results.csv','memory_repeats.csv',
    'comparison_results.csv','comparison_summary.csv','settings.json',
    'pgd_runtime_vs_matrix_size.csv','pgd_memory_vs_matrix_size.csv',
    'pgd_iterations_vs_matrix_size.csv','pgd_accuracy_comparison.csv',
    'solver_accuracy_comparison.csv','solver_optimization_accuracy.csv','per_frame_errors.csv','metrics.json',
}
SKIP={'.git','.venv','venv','node_modules','__pycache__','.cache'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--extra',type=Path,action='append',default=[],help='Optional directory containing downloaded Colab CSVs')
    p.add_argument('--output',type=Path,default=Path('local_evidence.zip'))
    a=p.parse_args();roots=[a.project]+a.extra
    if not all(r.is_dir() for r in roots):p.error('Every supplied directory must exist')
    selected=[]
    for i,root in enumerate(roots):
        for path in sorted(root.rglob('*')):
            rel=path.relative_to(root)
            if any(x in SKIP for x in rel.parts) or not path.is_file():continue
            name=path.name
            source=i==0 and path.suffix=='.py' and (
                name.startswith(('DroneStatePredictor_Offline','benchmark_')) or
                'offline_drone_state_estimator' in rel.parts or
                ('shared' in rel.parts and 'Helpers' in rel.parts))
            result=name in RESULT_NAMES or (path.suffix=='.csv' and ('pose_errors' in name or 'accuracy' in name))
            if (source or result) and path.stat().st_size<=25_000_000:
                selected.append((path,f'root_{i}/{rel.as_posix()}'))
    manifest=[]
    with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED) as z:
        for path,name in selected:
            payload=path.read_bytes();z.writestr(name,payload)
            manifest.append({'path':name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
        z.writestr('COLLECTED_FILES.json',json.dumps(manifest,indent=2))
    print(f'Collected {len(selected)} source/results files into {a.output.resolve()}')
    print('Video/depth inputs were excluded. Review the archive before sharing.')

if __name__=='__main__':main()
