"""Measurement, manifests, and deterministic output utilities."""
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import time
import tracemalloc
import numpy as np
from threadpoolctl import threadpool_info
from . import __version__

def output_directory(path):
    p = Path(path)
    if p.exists() and any(p.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {p}. Choose a new run directory.")
    p.mkdir(parents=True, exist_ok=True)
    return p

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No results to write")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def environment():
    packages = {}
    for name in ("numpy", "matplotlib", "numba", "opencv-python", "opencv-python-headless", "threadpoolctl"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"package_version": __version__, "python": sys.version, "platform": platform.platform(),
            "packages": packages, "threadpools": threadpool_info(),
            "source_files_sha256": {p.name: fingerprint(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}

def timed(call):
    start = time.perf_counter_ns()
    result = call()
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed_ms

def traced(call):
    """One independent call; includes wrapper allocations, excludes existing inputs.

    Result stays alive through peak sampling. Timings from this call are never
    reported. NumPy/native/Numba allocation visibility depends on the environment.
    """
    if tracemalloc.is_tracing():
        raise RuntimeError("Do not nest the benchmark inside another tracemalloc session")
    gc.collect()
    tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = call()
        peak = max(0, tracemalloc.get_traced_memory()[1] - baseline)
        return result, peak
    finally:
        tracemalloc.stop()

def memory_probe():
    """Diagnostic only; passing does not establish complete native coverage."""
    _, peak = traced(lambda: np.empty(32768, dtype=np.float64))
    return {"numpy_probe_payload_bytes": 262144, "numpy_probe_peak_bytes": peak,
            "numpy_probe_visible": bool(peak >= 262144),
            "limitations": "Additional tracked allocations, not total RAM; native/Numba workspace may be missed."}
