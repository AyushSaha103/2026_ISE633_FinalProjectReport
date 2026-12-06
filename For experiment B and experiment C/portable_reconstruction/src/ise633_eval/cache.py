"""Portable, pickle-free cached inputs shared by every Experiment C solver."""
from pathlib import Path
import json
import numpy as np
from .common import fingerprint, write_json
from .geometry import design_matrix
from .pose import validate_intrinsic
from .trajectory import validate_pose

FORMAT_VERSION = 1

def save_frame(path, *, K, timestamp, first=None, second=None, depth=None, gt_c2w=None, initial_c2w=None):
    """Depth is optical-axis z in meters, aligned to the processing image."""
    values = {"K": np.asarray(K, dtype=np.float64), "timestamp": np.float64(timestamp)}
    if first is not None:
        values.update(first=np.asarray(first, dtype=np.float64).reshape(-1, 2),
                      second=np.asarray(second, dtype=np.float64).reshape(-1, 2))
    for name, value in (("depth", depth), ("gt_c2w", gt_c2w), ("initial_c2w", initial_c2w)):
        if value is not None:
            values[name] = np.asarray(value)
    np.savez_compressed(path, **values)

def finish_cache(folder, frames, metadata):
    folder = Path(folder)
    write_json(folder / "manifest.json", {"format_version": FORMAT_VERSION, "metadata": metadata,
               "frames": [{"file": name, "sha256": fingerprint(folder / name)} for name in frames]})

class FrameCache:
    def __init__(self, folder, *, verify=True, require_depth=True):
        self.folder = Path(folder).resolve()
        self.manifest_path = self.folder / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported cache format")
        self.entries = self.manifest["frames"]
        if len(self.entries) < 2:
            raise ValueError("At least two cached frames are required")
        last_timestamp = -np.inf
        self.has_ground_truth = True
        for i, item in enumerate(self.entries):
            p = (self.folder / item["file"]).resolve()
            if not p.is_relative_to(self.folder):
                raise ValueError("Cache frame escapes cache folder")
            if verify and fingerprint(p) != item["sha256"]:
                raise ValueError(f"Input checksum mismatch: {p.name}")
            frame = self.load(i)
            validate_intrinsic(frame["K"])
            if not np.isfinite(frame["timestamp"]) or frame["timestamp"] <= last_timestamp:
                raise ValueError("Frame timestamps must be finite and strictly increasing")
            last_timestamp = frame["timestamp"]
            if i == 0 and "initial_c2w" not in frame:
                raise ValueError("Frame zero must supply initial_c2w (truth or a known initial pose)")
            if i == 0:
                validate_pose(frame["initial_c2w"])
            if "gt_c2w" not in frame:
                self.has_ground_truth = False
            else:
                validate_pose(frame["gt_c2w"])
            if require_depth and "depth" not in frame:
                raise ValueError("Metric mode requires recorded depth for every frame; use --monocular to opt out")
            if "depth" in frame and frame["depth"].ndim != 2:
                raise ValueError("Depth must be a 2-D optical-axis z map in meters")
            if i:
                a, b = frame.get("first"), frame.get("second")
                if a is None or b is None or a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
                    raise ValueError("Each post-initialization frame needs equal N-by-2 first/second arrays")
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError("Pixel coordinates must be finite")
                if "depth" in frame:
                    h,w=frame["depth"].shape
                    if len(b) and ((b[:,0]<0).any() or (b[:,0]>=w).any() or (b[:,1]<0).any() or (b[:,1]>=h).any()):
                        raise ValueError("Current-frame pixels must be aligned to the depth image")
        self.metric = require_depth

    def __len__(self):
        return len(self.entries)

    def load(self, index):
        with np.load(self.folder / self.entries[index]["file"], allow_pickle=False) as f:
            return {key: f[key].copy() for key in f.files}
