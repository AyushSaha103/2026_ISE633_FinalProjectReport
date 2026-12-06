"""Export original Geo2Sim tracks/depth once; replay without host imports later."""
from pathlib import Path
import importlib
import sys
import numpy as np
from .cache import save_frame, finish_cache
from .common import output_directory
from .geometry import unpack_design_matrix


def export(args):
    """Uses the documented API from the user's uploaded offline predictor.

    The recording reader, tracker, and resizer must exist in the supplied local
    Geo2Sim checkout. No user-specific absolute paths are embedded in this code.
    """
    repo = Path(args.repo).resolve()
    if not (repo / "Helpers").is_dir():
        raise ValueError("--repo must name the Geo2Sim root containing Helpers/")
    sys.path.insert(0, str(repo))
    prefix = "Helpers.offline_drone_state_estimator."
    try:
        Reader = importlib.import_module(prefix + "recording.RgbdRecordingReader").RgbdRecordingReader
        tracking = importlib.import_module(prefix + "tracking.OpticalFlowTracker")
        resize = importlib.import_module(prefix + "tracking.RgbdFrameResizer").resize_recorded_frame
    except ImportError as exc:
        raise RuntimeError("Geo2Sim reader/tracker/resizer or their dependencies are missing. See docs/CACHE_FORMAT.md.") from exc
    settings = tracking.OpticalFlowSettings(
        redetection_fps=2.5, max_points=160, min_distance_px=5.0, grid_rows=3, grid_columns=4,
        max_points_per_cell=24, quality_level=0.03, block_size=5, min_corner_eigenvalue=0.001,
        min_local_stddev=8.0, border_margin_px=5, lk_window_size=21, lk_pyramid_levels=3,
        lk_iterations=30, lk_epsilon=0.01, lk_min_eigenvalue=3e-4, max_lk_error=18.0,
        max_forward_backward_error_px=0.75, max_displacement_px=60.0, trail_length=24,
        min_correspondence_frames=5)
    tracker = tracking.OpticalFlowTracker(settings)
    out = output_directory(args.output)
    names = []
    with Reader(args.recording) as reader:
        fps = float(reader.video_fps)
        for index, frame in enumerate(reader):
            if args.max_frames and index >= args.max_frames:
                break
            frame = resize(frame, (args.width, args.height))
            tracker.update(frame.bgr, frame.time_seconds, frame_index=frame.frame_index)
            if index:
                A = tracker.get_A_matrix()
                first, second = unpack_design_matrix(A) if np.asarray(A).size else (np.empty((0,2)), np.empty((0,2)))
            else:
                first = second = None
            gt = np.eye(4)
            gt[:3, :3] = np.asarray(frame.R).T
            gt[:3, 3] = -np.asarray(frame.R).T @ np.asarray(frame.t).reshape(3)
            name = f"frame_{index:06d}.npz"
            save_frame(out/name, K=frame.K, timestamp=frame.time_seconds, first=first, second=second,
                       depth=None if args.monocular else frame.depth_meters, gt_c2w=gt,
                       initial_c2w=gt if index == 0 else None)
            names.append(name)
            if index and index % 100 == 0:
                print(f"Exported {index+1} frames", flush=True)
    if len(names) < 2:
        raise ValueError("Recording has fewer than two frames")
    finish_cache(out, names, {"source": "Geo2Sim recording", "video_fps": fps,
                             "process_resolution": [args.width,args.height],
                             "tracker_settings": str(settings), "depth_source": "none" if args.monocular else "recorded",
                             "coordinates": "OpenCV pixels; camera-to-world poses converted from recorded world-to-camera R/t",
                             "initial_pose_source": "frame-zero recorded ground truth, no later truth used by estimator"})
    return out
