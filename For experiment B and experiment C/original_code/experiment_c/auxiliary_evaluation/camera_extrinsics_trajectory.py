"""
Monocular camera-extrinsics trajectory estimation from an RGB MP4.

Pipeline
--------
1. Read and optionally downscale the video.
2. Scale the camera intrinsic matrix to the processed resolution.
3. Detect Shi-Tomasi corners and track them with pyramidal Lucas-Kanade flow.
4. Reject weak tracks with forward/backward optical-flow validation.
5. Estimate F with a normalized 8-point algorithm inside custom RANSAC.
6. Convert F to E = K.T @ F @ K and enforce the essential-matrix constraint.
7. Recover relative rotation R and translation direction t.
8. Accumulate world-to-camera poses and extract camera centers.
9. Render tracked features with OpenCV and the live 3D trajectory with Open3D.

Important limitation
--------------------
A single monocular video cannot recover absolute translation scale by itself.
The trajectory therefore uses an arbitrary translation length per accepted
frame pair (controlled by --step-scale). Positions are NOT meters.

Install:
    pip install numpy opencv-python open3d

Example:
    python camera_extrinsics_trajectory.py \
        --video C:/path/to/9647.mp4 \
        --intrinsics C:/path/to/camera_intrinsics.json \
        --video-scale 0.2

Press Q or Escape in the OpenCV window to stop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

try:
    import open3d as o3d
except ImportError as exc:
    raise ImportError(
        "Open3D is required for trajectory rendering. Install it with: "
        "pip install open3d"
    ) from exc


# ---------------------------- Configuration ----------------------------

MAX_CORNERS = 250
QUALITY_LEVEL = 0.01
MIN_FEATURE_DISTANCE = 12
CORNER_BLOCK_SIZE = 7

LK_PARAMETERS = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        30,
        0.01,
    ),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate and display a monocular camera trajectory."
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument(
        "--video-scale",
        type=float,
        default=0.2,
        help="Processing scale relative to the original video (default: 0.2).",
    )
    parser.add_argument(
        "--tracking-scale",
        type=float,
        default=1.0,
        help="Additional frame scale after video downscaling (default: 1.0).",
    )
    parser.add_argument("--refresh-interval", type=int, default=15)
    parser.add_argument("--track-length", type=int, default=10)
    parser.add_argument("--ransac-iterations", type=int, default=500)
    parser.add_argument(
        "--ransac-threshold",
        type=float,
        default=1.5,
        help="Maximum Sampson error in squared-pixel units.",
    )
    parser.add_argument(
        "--minimum-inliers",
        type=int,
        default=20,
        help="Minimum geometric inliers needed before pose recovery.",
    )
    parser.add_argument(
        "--minimum-parallax",
        type=float,
        default=0.75,
        help="Minimum median feature displacement in pixels.",
    )
    parser.add_argument(
        "--step-scale",
        type=float,
        default=1.0,
        help="Arbitrary translation length for every accepted pose.",
    )
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


# ------------------------ Video and intrinsics -------------------------

def scaled_output_path(input_path: Path, scale: float) -> Path:
    """Append a scale factor before a file's extension."""
    return input_path.with_name(
        f"{input_path.stem}_scale{scale:g}{input_path.suffix}"
    )


def downscale_video(video_path: Path, scale: float) -> tuple[Path, int, int, float]:
    """Create/reuse a scaled MP4 and return path, width, height, and FPS."""
    if not 0.0 < scale <= 1.0:
        raise ValueError("--video-scale must be greater than 0 and at most 1.")

    output_path = scaled_output_path(video_path, scale)
    if output_path.exists():
        cap = cv2.VideoCapture(str(output_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open existing scaled video: {output_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        return output_path, width, height, fps

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = round(original_width * scale)
    height = round(original_height * scale)

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create scaled video: {output_path}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
        writer.release()

    return output_path, width, height, fps


def load_scaled_intrinsics(
    json_path: Path,
    processed_width: int,
    processed_height: int,
    tracking_scale: float,
) -> np.ndarray:
    """Load full-resolution intrinsics and scale them to processed frames."""
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    original = data["full_resolution"]
    scale_x = (processed_width * tracking_scale) / float(original["width"])
    scale_y = (processed_height * tracking_scale) / float(original["height"])

    return np.array(
        [
            [original["fx"] * scale_x, 0.0, original["cx"] * scale_x],
            [0.0, original["fy"] * scale_y, original["cy"] * scale_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ---------------------------- Feature tracks ---------------------------

def prepare_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def find_new_points(
    gray: np.ndarray,
    existing_points: np.ndarray | None,
    exclusion_radius: int,
) -> np.ndarray | None:
    """Detect strong corners away from features that are already tracked."""
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    if existing_points is not None:
        for x, y in existing_points.reshape(-1, 2):
            cv2.circle(mask, (round(float(x)), round(float(y))), exclusion_radius, 0, -1)

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_FEATURE_DISTANCE,
        mask=mask,
        blockSize=CORNER_BLOCK_SIZE,
    )
    if points is not None:
        cv2.cornerSubPix(
            gray,
            points,
            (5, 5),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
    return points


def track_points_forward_backward(
    previous_gray: np.ndarray,
    gray: np.ndarray,
    previous_points: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track points and return old points, new points, and the keep mask."""
    if previous_points is None or len(previous_points) == 0:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty, np.empty(0, dtype=bool)

    current_points, forward_status, forward_error = cv2.calcOpticalFlowPyrLK(
        previous_gray, gray, previous_points, None, **LK_PARAMETERS
    )
    if current_points is None:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty, np.zeros(len(previous_points), dtype=bool)

    return_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        gray, previous_gray, current_points, None, **LK_PARAMETERS
    )
    if return_points is None:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty, np.zeros(len(previous_points), dtype=bool)

    backward_error = np.linalg.norm(previous_points - return_points, axis=2).ravel()
    x, y = current_points.reshape(-1, 2).T
    height, width = gray.shape

    keep = (
        (forward_status.ravel() == 1)
        & (backward_status.ravel() == 1)
        & (forward_error.ravel() < 20.0)
        & (backward_error < 0.75)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )
    return (
        previous_points[keep].reshape(-1, 2),
        current_points[keep].reshape(-1, 2),
        keep,
    )


# ----------------------- Normalized 8-point method ----------------------

def normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley-normalize 2D points to improve numerical conditioning."""
    points = np.asarray(points, dtype=np.float64)
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance < 1e-12:
        raise ValueError("Degenerate point set: all points are nearly identical.")

    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    homogeneous = np.column_stack((points, np.ones(len(points))))
    normalized = (transform @ homogeneous.T).T
    return normalized[:, :2], transform


def normalized_eight_point(points1: np.ndarray, points2: np.ndarray) -> np.ndarray:
    """Estimate F from 8+ matches using the normalized 8-point algorithm."""
    if len(points1) < 8 or len(points1) != len(points2):
        raise ValueError("The 8-point algorithm needs at least 8 paired points.")

    p1, transform1 = normalize_points(points1)
    p2, transform2 = normalize_points(points2)
    x1, y1 = p1.T
    x2, y2 = p2.T

    # Each row encodes x2_homogeneous.T @ F @ x1_homogeneous = 0.
    design = np.column_stack(
        (x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, np.ones(len(p1)))
    )
    _, _, vt = np.linalg.svd(design)
    fundamental = vt[-1].reshape(3, 3)

    # A physical fundamental matrix has rank 2.
    u, singular_values, vt = np.linalg.svd(fundamental)
    singular_values[-1] = 0.0
    fundamental_rank2 = u @ np.diag(singular_values) @ vt

    # Undo point normalization.
    fundamental = transform2.T @ fundamental_rank2 @ transform1
    norm = np.linalg.norm(fundamental)
    if norm < 1e-12:
        raise ValueError("Degenerate fundamental-matrix estimate.")
    return fundamental / norm


def sampson_error(
    fundamental: np.ndarray, points1: np.ndarray, points2: np.ndarray
) -> np.ndarray:
    """Return first-order geometric error for all point correspondences."""
    x1 = np.column_stack((points1, np.ones(len(points1))))
    x2 = np.column_stack((points2, np.ones(len(points2))))
    fx1 = (fundamental @ x1.T).T
    ftx2 = (fundamental.T @ x2.T).T
    residual = np.sum(x2 * fx1, axis=1)
    denominator = (
        fx1[:, 0] ** 2
        + fx1[:, 1] ** 2
        + ftx2[:, 0] ** 2
        + ftx2[:, 1] ** 2
    )
    return residual**2 / np.maximum(denominator, 1e-12)


def ransac_eight_point(
    points1: np.ndarray,
    points2: np.ndarray,
    iterations: int,
    threshold: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Robustly estimate F by repeatedly fitting eight random matches."""
    count = len(points1)
    if count < 8:
        return None, np.zeros(count, dtype=bool)

    best_inliers = np.zeros(count, dtype=bool)
    best_median_error = np.inf

    for _ in range(iterations):
        sample = rng.choice(count, size=8, replace=False)
        try:
            candidate = normalized_eight_point(points1[sample], points2[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue

        errors = sampson_error(candidate, points1, points2)
        inliers = errors < threshold
        inlier_count = int(inliers.sum())
        median_error = np.median(errors[inliers]) if inlier_count else np.inf

        if inlier_count > int(best_inliers.sum()) or (
            inlier_count == int(best_inliers.sum()) and median_error < best_median_error
        ):
            best_inliers = inliers
            best_median_error = median_error

    if best_inliers.sum() < 8:
        return None, best_inliers

    # Refit using every RANSAC inlier, not only the winning sample of eight.
    refined = normalized_eight_point(points1[best_inliers], points2[best_inliers])
    return refined, best_inliers


def essential_from_fundamental(fundamental: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    """Convert F to E and project E onto the valid essential-matrix manifold."""
    essential = camera_matrix.T @ fundamental @ camera_matrix
    u, singular_values, vt = np.linalg.svd(essential)

    # Correct possible SVD reflections and impose singular values (s, s, 0).
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1, :] *= -1
    shared = 0.5 * (singular_values[0] + singular_values[1])
    return u @ np.diag([shared, shared, 0.0]) @ vt


# -------------------------- Pose and rendering --------------------------

def recover_relative_pose(
    fundamental: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    camera_matrix: np.ndarray,
    inliers: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Recover frame-1 to frame-2 rotation and translation direction."""
    essential = essential_from_fundamental(fundamental, camera_matrix)
    input_mask = (inliers.astype(np.uint8) * 255).reshape(-1, 1)
    count, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        points1.astype(np.float64),
        points2.astype(np.float64),
        camera_matrix,
        mask=input_mask,
    )
    pose_inliers = pose_mask.ravel() != 0
    return count, rotation, translation.reshape(3), pose_inliers


class TrajectoryViewer:
    """Small Open3D wrapper for updating a camera path in real time."""

    def __init__(self) -> None:
        self.visualizer = o3d.visualization.Visualizer()
        if not self.visualizer.create_window(
            window_name="Monocular Camera Trajectory", width=900, height=700
        ):
            raise RuntimeError("Open3D could not create a visualization window.")

        self.positions: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        self.path = o3d.geometry.LineSet()
        self.path.points = o3d.utility.Vector3dVector(np.asarray(self.positions))
        self.path.lines = o3d.utility.Vector2iVector(np.empty((0, 2), dtype=np.int32))
        self.path.colors = o3d.utility.Vector3dVector(np.empty((0, 3)))
        self.visualizer.add_geometry(self.path)

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        self.visualizer.add_geometry(axes)
        render_options = self.visualizer.get_render_option()
        render_options.background_color = np.array([0.03, 0.03, 0.03])
        render_options.line_width = 3.0

    def add_position(self, position: np.ndarray) -> bool:
        self.positions.append(np.asarray(position, dtype=np.float64).reshape(3))
        count = len(self.positions)
        lines = np.column_stack((np.arange(count - 1), np.arange(1, count)))
        colors = np.tile(np.array([[0.1, 0.8, 1.0]]), (count - 1, 1))
        self.path.points = o3d.utility.Vector3dVector(np.asarray(self.positions))
        self.path.lines = o3d.utility.Vector2iVector(lines.astype(np.int32))
        self.path.colors = o3d.utility.Vector3dVector(colors)
        self.visualizer.update_geometry(self.path)
        return self.visualizer.poll_events()

    def update(self) -> bool:
        alive = self.visualizer.poll_events()
        self.visualizer.update_renderer()
        return alive

    def close(self) -> None:
        self.visualizer.destroy_window()


def draw_tracks(
    frame: np.ndarray,
    trajectories: list[list[tuple[float, float]]],
    inlier_count: int,
    pose_accepted: bool,
    frame_number: int,
) -> None:
    if trajectories:
        cv2.polylines(
            frame,
            [np.int32(trajectory) for trajectory in trajectories],
            False,
            (0, 255, 0),
            1,
        )
        for trajectory in trajectories:
            cv2.circle(frame, tuple(np.int32(trajectory[-1])), 3, (0, 0, 255), -1)

    status = "POSE ACCEPTED" if pose_accepted else "POSE SKIPPED"
    color = (0, 255, 0) if pose_accepted else (0, 165, 255)
    cv2.putText(frame, f"Frame: {frame_number}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"8-point inliers: {inlier_count}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, status, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def run_pipeline(args: argparse.Namespace) -> None:
    video_path, width, height, fps = downscale_video(args.video, args.video_scale)
    camera_matrix = load_scaled_intrinsics(
        args.intrinsics, width, height, args.tracking_scale
    )
    print("Processed video:", video_path)
    print("Camera matrix K:\n", camera_matrix)
    print("Trajectory translation units are arbitrary (monocular scale ambiguity).")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open processed video: {video_path}")

    ok, previous_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("The video contains no readable frames.")

    previous_frame = prepare_frame(previous_frame, args.tracking_scale)
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    exclusion_radius = max(2, round(10 * args.video_scale * args.tracking_scale))
    previous_points = find_new_points(previous_gray, None, exclusion_radius)
    trajectories = (
        [[tuple(map(float, point))] for point in previous_points.reshape(-1, 2)]
        if previous_points is not None
        else []
    )

    # recoverPose returns X_current = R_relative * X_previous + t_relative.
    # These variables therefore store the accumulated world-to-camera transform.
    rotation_cw = np.eye(3, dtype=np.float64)
    translation_cw = np.zeros(3, dtype=np.float64)

    rng = np.random.default_rng(args.seed)
    viewer = TrajectoryViewer()
    frame_number = 1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1
            frame = prepare_frame(frame, args.tracking_scale)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            old_points, new_points, tracking_mask = track_points_forward_backward(
                previous_gray, gray, previous_points
            )
            active_trajectories = [
                trajectory
                for trajectory, keep in zip(trajectories, tracking_mask)
                if keep
            ]

            fundamental = None
            geometric_inliers = np.zeros(len(old_points), dtype=bool)
            if len(old_points) >= 8:
                fundamental, geometric_inliers = ransac_eight_point(
                    old_points,
                    new_points,
                    args.ransac_iterations,
                    args.ransac_threshold,
                    rng,
                )

            pose_accepted = False
            if fundamental is not None and geometric_inliers.sum() >= args.minimum_inliers:
                displacements = np.linalg.norm(new_points - old_points, axis=1)
                median_parallax = float(np.median(displacements[geometric_inliers]))

                if median_parallax >= args.minimum_parallax:
                    pose_count, relative_rotation, relative_translation, pose_mask = (
                        recover_relative_pose(
                            fundamental,
                            old_points,
                            new_points,
                            camera_matrix,
                            geometric_inliers,
                        )
                    )

                    if pose_count >= args.minimum_inliers:
                        relative_translation *= args.step_scale
                        rotation_cw = relative_rotation @ rotation_cw
                        translation_cw = (
                            relative_rotation @ translation_cw + relative_translation
                        )

                        # Camera center in world coordinates: C_w = -R_cw.T * t_cw.
                        camera_center_world = -rotation_cw.T @ translation_cw
                        viewer.add_position(camera_center_world)
                        pose_accepted = True

                        # Display only correspondences that also passed cheirality.
                        geometric_inliers &= pose_mask

            # Keep all valid optical-flow tracks for continuity. RANSAC outliers
            # are excluded from pose estimation but may become useful later.
            trajectories = [
                (trajectory + [tuple(map(float, point))])[-args.track_length :]
                for trajectory, point in zip(active_trajectories, new_points)
            ]
            previous_points = (
                new_points.reshape(-1, 1, 2).astype(np.float32)
                if len(new_points)
                else None
            )

            if frame_number % args.refresh_interval == 0 or previous_points is None:
                added = find_new_points(gray, previous_points, exclusion_radius)
                if added is not None:
                    previous_points = (
                        np.concatenate((previous_points, added), axis=0)
                        if previous_points is not None
                        else added
                    )
                    trajectories.extend(
                        [[tuple(map(float, point))] for point in added.reshape(-1, 2)]
                    )

            draw_tracks(
                frame,
                trajectories,
                int(geometric_inliers.sum()),
                pose_accepted,
                frame_number,
            )
            cv2.imshow("Feature Tracking and Pose Estimation", frame)

            if not viewer.update():
                break
            key = cv2.waitKey(max(1, round(1000.0 / fps))) & 0xFF
            if key in (ord("q"), 27):
                break

            previous_gray = gray
    finally:
        cap.release()
        cv2.destroyAllWindows()
        viewer.close()


def main() -> None:
    args = parse_arguments()
    run_pipeline(args)


if __name__ == "__main__":
    main()
