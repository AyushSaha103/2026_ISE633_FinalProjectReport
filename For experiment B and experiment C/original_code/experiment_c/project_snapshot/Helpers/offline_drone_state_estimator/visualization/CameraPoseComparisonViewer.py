"""Adapt recorded OpenCV extrinsics to the existing concurrent state viewer."""

from Helpers.shared.camera.CameraExtrinsicStateConverter import state_from_extrinsics
from Helpers.shared.visualization.CameraTrajectoryViewer import CameraTrajectoryViewer


class CameraPoseComparisonViewer:
    """Reuse CameraTrajectoryViewer's independent Open3D process and trajectory renderer."""

    def __init__(self, frame, *, initial_height=6.0, frustum_depth=0.3,
                 window_size=(1000, 700), enable_window=True, visible=True, show_prediction=False):
        height, width = frame.bgr.shape[:2]
        self.show_prediction = show_prediction
        self.viewer = CameraTrajectoryViewer(
            2 if show_prediction else 1, frame.K, image_size=(width, height), camera_convention="mujoco",
            initial_height=initial_height, frustum_depth=frustum_depth,
            window_name=("Offline drone: ground truth (cyan) | eight-point estimate (orange)"
                         if show_prediction else "Offline drone - ground truth camera state"),
            width=window_size[0], height=window_size[1],
            enable_window=enable_window, visible=visible,
        )

    def update(self, frame, *, predicted_state=None):
        states = [state_from_extrinsics(frame.R, frame.t, camera_convention="mujoco")]
        if self.show_prediction:
            if predicted_state is None:
                raise ValueError("A predicted camera state is required when show_prediction is enabled")
            states.append(predicted_state)
        running = self.viewer.update(
            states, sim_time=frame.time_seconds
        )
        if not running and self.viewer.last_error:
            raise RuntimeError(f"Ground truth state viewer failed: {self.viewer.last_error}")
        return running

    def close(self):
        self.viewer.close()
