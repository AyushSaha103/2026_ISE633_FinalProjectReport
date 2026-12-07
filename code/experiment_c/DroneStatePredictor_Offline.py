"""Play a recorded RGB-D sequence with persistent optical-flow point tracks.

Edit the global parameters below, then run python DroneStatePredictor_Offline.py.
Camera K/R/t and metric depth are loaded for every frame for subsequent state
prediction work. Display image tracks alongside the recorded ground-truth pose.
"""

import time

import numpy as np

from Helpers.offline_drone_state_estimator.visualization.VideoComparisonViewer import VideoComparisonViewer
from Helpers.offline_drone_state_estimator.pose_estimation.EightPointCameraPoseEstimator import (
    EightPointCameraPoseEstimator,
    EightPointPoseSettings,
)
from Helpers.offline_drone_state_estimator.tracking.RgbdFrameResizer import resize_recorded_frame, validate_process_resolution
from Helpers.offline_drone_state_estimator.visualization.CameraPoseComparisonViewer import CameraPoseComparisonViewer
from Helpers.offline_drone_state_estimator.tracking.OpticalFlowTracker import OpticalFlowSettings, OpticalFlowTracker
from Helpers.offline_drone_state_estimator.recording.RgbdRecordingReader import RgbdRecordingReader
from Helpers.offline_drone_state_estimator.visualization.DepthMapRenderer import depth_display
from Helpers.offline_drone_state_estimator.visualization.OpticalFlowOverlayRenderer import draw_tracks
from Helpers.offline_drone_state_estimator.depth_estimation.FrameDepthProvider import FrameDepthProvider


RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-23_22-07-25_569105-0800"
RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-23_22-06-04_717322-0800"
RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-23_22-04-28_865623-0800"
RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-24_00-46-09_891956-0800"
RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-24_00-48-35_099058-0800"
RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\2026-11-24_01-55-15_003163-0800"
RECORDING_FOLDER = r"C:\Users\sheng\Desktop\2026_Geo2Sim\Outputs\DataRecordings\2026-11-24_00-46-09_891956-0800"
# RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\courtyard"
# RECORDING_FOLDER = r"C:\Ayush\2026_JobApps_Archieve\ProjectDemos\Geo2Sim\Outputs\DataRecordings\delivery_area"



REDETECTION_FPS = 2.5  # Based on recorded capture timestamps, independent of playback speed.
MIN_CORRESPONDENCE_FRAMES = 5  # Minimum consecutive observations, including both endpoint frames.
VIDEO_PROCESS_RESOLUTION = (640, 480)  # Maximum (width, height); None = native. Never upscales.

# Pixel distances refer to the processing resolution, not the display window size.
TRACKER_SETTINGS = OpticalFlowSettings(
    redetection_fps=REDETECTION_FPS,
    max_points=160,
    min_distance_px=5.0,
    grid_rows=3,
    grid_columns=4,
    max_points_per_cell=24,
    quality_level=0.03,
    block_size=5,
    min_corner_eigenvalue=0.001,  # Absolute local corner strength; rejects weak surface noise.
    min_local_stddev=8.0,  # Minimum contrast in a corner's local patch (0-255 intensity units).
    border_margin_px=5,
    lk_window_size=21,
    lk_pyramid_levels=3,
    lk_iterations=30,
    lk_epsilon=0.01,
    lk_min_eigenvalue=3e-4,
    max_lk_error=18.0,
    max_forward_backward_error_px=0.75,
    max_displacement_px=60.0,
    trail_length=24,
    min_correspondence_frames=MIN_CORRESPONDENCE_FRAMES,
)

ESTIMATOR_USE_DEPTH_SCALE = True  # Metric scale from RGB-D; false uses arbitrary monocular step units.
ESTIMATOR_DEPTH_SOURCE = "recorded"  # "yolo_nano": RGB inference; "recorded": recorded sensor depth.
YOLO_DEPTH_MODEL = "Models/yolo26n-depth.pt"
YOLO_DEPTH_INFERENCE_SIZE = 384  # Network input size; output is aligned to processing-frame pixels.
YOLO_DEPTH_DEVICE = None  # None: automatic; "cpu" or a GPU index such as 0 also work.
ESTIMATOR_SETTINGS = EightPointPoseSettings(
    ransac_iterations=96,
    ransac_threshold_px=1.0,
    min_inlier_fraction=0.5,
    min_cheirality_fraction=0.6,
    max_reprojection_error_px=2.0,
    min_parallax_degrees=0.1,
    stationary_threshold_px=0.05,
    min_depth_points=6,
    max_scale_relative_mad=0.5,
    max_depth_consistency_error_m=0.1,
    max_depth_consistency_relative_error=0.02,
    min_depth_consistency_fraction=0.6,
    monocular_translation_scale=1.0,
)

WINDOW_SIZE = (1440, 430)  # Three side-by-side panels; the window remains resizable.
SHOW_DEPTH_PANEL = True  # Simulator depth; also YOLO depth only when that source is selected.
DEPTH_DISPLAY_MAX_METERS = 15.0  # Shared color scale for BOTH depth maps; no per-map normalization.
SHOW_TRACK_IDS = False
POINT_RADIUS_PX = 2
GROUND_TRUTH_VIEWER_ENABLED = True  # Concurrent ground-truth and estimated camera poses/trajectories.
GROUND_TRUTH_INITIAL_HEIGHT = 6.0  # Initial orbit distance, in meters.
GROUND_TRUTH_FRUSTUM_DEPTH = 0.3  # Camera frustum display size, in meters.
GROUND_TRUTH_WINDOW_SIZE = (1000, 700)
METRICS_METHOD_LABEL = "KKT"  # Use "SVD" when running the SVD solver.

def _camera_to_world_pose(R, t):
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float).reshape(3)

    pose = np.eye(4)
    pose[:3, :3] = R.T
    pose[:3, 3] = -R.T @ t
    return pose

def _print_trajectory_metrics(records):
    from collections import Counter

    # Exclude the frame initialized using ground truth.
    records = records[1:]

    if not records:
        print("No post-initialization frames available for evaluation.")
        return

    gt = np.stack([r["gt"] for r in records])
    estimated = np.stack([r["estimated"] for r in records])
    statuses = np.array([r["status"] for r in records])
    runtimes_ms = np.array([r["runtime"] for r in records]) * 1000

    updated = np.isin(
        statuses,
        ["updated_metric", "updated_monocular_scale"],
    )

    # Fit one global alignment.
    aligned = estimated.copy()
    alignment = "SE(3)" if ESTIMATOR_USE_DEPTH_SCALE else "Sim(3)"
    scale = 1.0

    x = estimated[:, :3, 3]
    y = gt[:, :3, 3]
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    covariance = yc.T @ xc / len(records)

    if np.linalg.matrix_rank(covariance) > 0:
        U, singular, Vt = np.linalg.svd(covariance)

        signs = np.ones(3)
        signs[-1] = np.linalg.det(U @ Vt)
        rotation = U @ np.diag(signs) @ Vt

        if not ESTIMATOR_USE_DEPTH_SCALE:
            variance = np.sum(xc * xc) / len(records)
            scale = float(singular @ signs / variance)

        translation = y.mean(axis=0) - scale * rotation @ x.mean(axis=0)

        aligned[:, :3, :3] = rotation @ estimated[:, :3, :3]
        aligned[:, :3, 3] = scale * (x @ rotation.T) + translation
    else:
        alignment = "None: insufficient motion for alignment"

    position_errors = np.linalg.norm(
        aligned[:, :3, 3] - gt[:, :3, 3], axis=1
    )
    raw_position_errors = np.linalg.norm(
        estimated[:, :3, 3] - gt[:, :3, 3], axis=1
    )

    translation_errors = []
    rotation_errors = []

    for i in range(len(records) - 1):
        j = i + 1

        gt_R = gt[i, :3, :3]
        est_R = aligned[i, :3, :3]

        gt_relative_R = gt_R.T @ gt[j, :3, :3]
        est_relative_R = est_R.T @ aligned[j, :3, :3]

        gt_relative_t = gt_R.T @ (
            gt[j, :3, 3] - gt[i, :3, 3]
        )
        est_relative_t = est_R.T @ (
            aligned[j, :3, 3] - aligned[i, :3, 3]
        )

        translation_errors.append(
            np.linalg.norm(est_relative_t - gt_relative_t)
        )

        error_R = gt_relative_R.T @ est_relative_R
        cosine = np.clip((np.trace(error_R) - 1) / 2, -1, 1)
        rotation_errors.append(np.degrees(np.arccos(cosine)))

    def format_rmse(values, unit):
        if len(values) == 0:
            return "N/A: fewer than two evaluated frames"
        value = np.sqrt(np.mean(np.square(values)))
        return f"{value:.6f} {unit}"

    print("\n========== Trajectory Evaluation ==========")
    print(f"Method:                  {METRICS_METHOD_LABEL}")
    print(f"Evaluated frames:        {len(records)}")
    print(f"Alignment:               {alignment}")
    print(f"Alignment scale:         {scale:.6f}")
    print(f"ATE RMSE:                {format_rmse(position_errors, 'm')}")
    print(f"Unaligned ATE RMSE:      {format_rmse(raw_position_errors, 'm')}")
    print(f"Translational RPE RMSE:  {format_rmse(translation_errors, 'm')}")
    print(f"Rotational RPE RMSE:     {format_rmse(rotation_errors, 'degrees')}")
    print("RPE interval:            One processed frame")
    print(f"Tracking success rate:   {100 * updated.mean():.2f}%")
    print(f"Mean runtime/frame:      {np.mean(runtimes_ms):.3f} ms")
    print(f"Median runtime/frame:    {np.median(runtimes_ms):.3f} ms")
    print(f"95th-percentile runtime: {np.percentile(runtimes_ms, 95):.3f} ms")

    print("\nFrame statuses:")
    for status, count in Counter(statuses.tolist()).items():
        print(f"  {status}: {count}")

    print("\nInitialization excluded; held poses included in errors.")
    print("Tracking success counts successful motion updates.")
    print("===========================================\n")


def play_recording(recording_folder, settings, *, process_resolution=None):
    """Follow the MP4's FPS while processing all frames in order."""
    if not np.isfinite(DEPTH_DISPLAY_MAX_METERS) or DEPTH_DISPLAY_MAX_METERS <= 0:
        raise ValueError("DEPTH_DISPLAY_MAX_METERS must be positive and finite")
    validate_process_resolution(process_resolution)
    tracker = OpticalFlowTracker(settings)
    viewer = VideoComparisonViewer("Offline drone video comparison", windowSize=WINDOW_SIZE)
    processed = 0
    metric_records = []
    real_start = None
    ground_truth = None
    estimator = None
    previous_scale_depth = None
    depth_provider = (
        FrameDepthProvider(
            ESTIMATOR_DEPTH_SOURCE, model_path=YOLO_DEPTH_MODEL,
            image_size=YOLO_DEPTH_INFERENCE_SIZE, device=YOLO_DEPTH_DEVICE,
        ) if ESTIMATOR_USE_DEPTH_SCALE or SHOW_DEPTH_PANEL else None
    )
    try:
        with RgbdRecordingReader(recording_folder) as recording:
            print(f"Recording: {recording.folder}\n{recording.frame_count} RGB-D frames; Q / Escape to exit.")
            frame_period = 1.0 / recording.video_fps
            print(f"Playback: {recording.video_fps:g} FPS (from rgb.mp4)")
            if depth_provider is not None:
                print(f"Depth source: {depth_provider.label}")
            for frame in recording:
                frame = resize_recorded_frame(frame, process_resolution)
                if processed == 0:
                    height, width = frame.bgr.shape[:2]
                    print(f"Processing resolution: {width} x {height}")
                    # Only frame zero supplies ground-truth extrinsics to the estimator.
                    estimator = EightPointCameraPoseEstimator(frame.R, frame.t, frame.K, settings=ESTIMATOR_SETTINGS)
                    if GROUND_TRUTH_VIEWER_ENABLED:
                        ground_truth = CameraPoseComparisonViewer(
                            frame, initial_height=GROUND_TRUTH_INITIAL_HEIGHT,
                            frustum_depth=GROUND_TRUTH_FRUSTUM_DEPTH,
                            window_size=GROUND_TRUTH_WINDOW_SIZE,
                            show_prediction=True,
                        )
                result = tracker.update(frame.bgr, frame.time_seconds, frame_index=frame.frame_index)
                scale_depth = depth_provider.get_depth(frame) if depth_provider is not None else None
                estimation_start = time.perf_counter()

                estimator.get_delR_delt(
                    tracker.get_A_matrix(),
                    K_current=frame.K,
                    previous_depth=(
                        previous_scale_depth
                        if ESTIMATOR_USE_DEPTH_SCALE else None
                    ),
                    current_depth=(
                        scale_depth
                        if ESTIMATOR_USE_DEPTH_SCALE else None
                    ),
                )

                estimation_runtime = (
                    time.perf_counter() - estimation_start
                )

                metric_records.append({
                    "frame_index": int(frame.frame_index),
                    "timestamp": float(frame.time_seconds),
                    "gt": _camera_to_world_pose(frame.R, frame.t),
                    "estimated": _camera_to_world_pose(
                        estimator.R, estimator.t
                    ),
                    "status": str(estimator.last_status),
                    "runtime": float(estimation_runtime),
                })
                previous_scale_depth = scale_depth
                if real_start is not None:
                    target = real_start + frame.frame_index * frame_period
                    while time.perf_counter() < target:
                        remaining_ms = min(20, max(1, round((target - time.perf_counter()) * 1000)))
                        if not viewer.wait(remaining_ms):
                            return processed
                label = f"RGB tracks: {len(result.points)}"
                panels = {label: draw_tracks(frame.bgr, result, show_ids=SHOW_TRACK_IDS,
                                             point_radius=POINT_RADIUS_PX)}
                if SHOW_DEPTH_PANEL:
                    panels[f"Simulator depth: 0-{DEPTH_DISPLAY_MAX_METERS:g} m"] = depth_display(
                        frame.depth_meters, DEPTH_DISPLAY_MAX_METERS
                    )
                    if ESTIMATOR_DEPTH_SOURCE == "yolo_nano":
                        panels[f"YOLO depth: 0-{DEPTH_DISPLAY_MAX_METERS:g} m"] = depth_display(
                            scale_depth, DEPTH_DISPLAY_MAX_METERS
                        )
                viewer.show(panels)
                if ground_truth is not None and not ground_truth.update(
                    frame, predicted_state=estimator.getPredictedExtrinsic()
                ):
                    ground_truth.close()
                    ground_truth = None  # Closing this window leaves video playback running.
                if real_start is None:
                    real_start = time.perf_counter()
                processed += 1
                if not viewer.wait(1):
                    break
    finally:
            try:
                try:
                    if ground_truth is not None:
                        ground_truth.close()
                finally:
                    viewer.close()
            finally:
                _print_trajectory_metrics(metric_records)
    if estimator is not None:
        print(f"Final estimation status: {estimator.last_status}")
    return processed

def main():
    count = play_recording(
        RECORDING_FOLDER, TRACKER_SETTINGS,
        process_resolution=VIDEO_PROCESS_RESOLUTION,
    )
    print(f"Playback finished: {count} frames processed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Playback interrupted.")
