"""Live camera poses and full trajectories, independent of Experiments.

States are (position, quaternion) pairs or {"pos": ..., "quat": ...} mappings.
Positions are world camera centers; quaternions are camera-to-world [w,x,y,z].
The default camera convention is MuJoCo: +X right, +Y up, -Z forward.
Use camera_convention="opencv" for +X right, +Y down, +Z forward.

Window creation and rendering run on the main thread of a separate process.
Create the visualizer inside an if __name__ == "__main__" guard on Windows.
"""

import colorsys
import math
import multiprocessing as mp
import queue
import threading
import time
from collections.abc import Mapping

import numpy as np

from Helpers.shared.camera.CameraPoseState import CameraPoseState


def default_camera_intrinsic(image_size=(160, 120), fovy=60.0):
    """K for the current MuJoCo drone's fovy-based, square-pixel pinhole camera."""
    width, height = image_size
    if width <= 0 or height <= 0 or not 0 < fovy < 180:
        raise ValueError("Image size and vertical field of view must be valid")
    focal = height / (2 * math.tan(math.radians(fovy) / 2))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])


def intrinsic_from_mujoco(model, camera="depth_camera", image_size=(160, 120)):
    """Read the fovy used by Viewer 2. Pass K explicitly for other calibrations."""
    index = model.camera(camera).id if isinstance(camera, str) else int(camera)
    if not 0 <= index < model.ncam:
        raise ValueError("Invalid MuJoCo camera")
    if np.any(model.cam_sensorsize[index] > 0):
        raise ValueError(
            "Supply K explicitly for a MuJoCo camera configured with physical sensor intrinsics"
        )
    return default_camera_intrinsic(image_size, float(model.cam_fovy[index]))


def state_from_mujoco(model, data, camera="depth_camera"):
    """Use derived camera extrinsics, including mount offset and stabilization."""
    import mujoco

    index = model.camera(camera).id if isinstance(camera, str) else int(camera)
    if not 0 <= index < model.ncam:
        raise ValueError("Invalid MuJoCo camera")
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.cam_xmat[index])
    return CameraPoseState(data.cam_xpos[index], quat)


def calibration_from_mujoco(model, data, camera="depth_camera", image_size=(160, 120)):
    """Return K, R, t in OpenCV coordinates: X_camera = R @ X_world + t."""
    state = state_from_mujoco(model, data, camera)
    camera_to_world = _quaternion_rotation(state.quat)
    rotation = np.diag([1.0, -1.0, -1.0]) @ camera_to_world.T
    translation = -rotation @ state.pos
    return intrinsic_from_mujoco(model, camera, image_size), rotation, translation


def _parse_states(states, count):
    if len(states) != count:
        raise ValueError(f"Expected {count} states, got {len(states)}")
    parsed = []
    for state in states:
        if isinstance(state, CameraPoseState):
            pose = state
        elif isinstance(state, Mapping):
            pose = CameraPoseState(
                state.get("pos", state.get("position")),
                state.get("quat", state.get("quaternion")),
            )
        elif len(state) == 2:
            pose = CameraPoseState(*state)
        else:
            packed = np.asarray(state, dtype=float)
            if packed.shape != (7,):
                raise ValueError(
                    "Use (position, quaternion), CameraPoseState, a mapping, or a 7-value pose"
                )
            pose = CameraPoseState(packed[:3], packed[3:])
        parsed.append(np.r_[pose.pos, pose.quat])
    return np.array(parsed)


def _quaternion_rotation(quat):
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _camera_frustum(intrinsic_matrix, image_size, depth, convention):
    width, height = image_size
    pixels = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1.0]])
    corners = (pixels @ np.linalg.inv(intrinsic_matrix).T) * depth
    # An extra triangle above the image identifies camera-up/roll.
    top = np.array([[width / 2, -height * 0.15, 1.0]]) @ np.linalg.inv(intrinsic_matrix).T * depth
    points = np.vstack([np.zeros(3), corners, top])
    if convention == "mujoco":
        points *= [1, -1, -1]
    edges = np.array(
        [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1], [1, 5], [5, 2]]
    )
    return points, edges


class _Trajectory:
    """No history limit; fixed-size blocks avoid copying the entire trail per frame."""

    BLOCK = 2048

    def __init__(self):
        self.blocks, self.sizes, self.dirty = [], [], set()

    def append(self, pos):
        if self.blocks and np.array_equal(self.blocks[-1][self.sizes[-1] - 1], pos):
            return
        if not self.blocks or self.sizes[-1] == self.BLOCK:
            block = np.empty((self.BLOCK, 3))
            size = 0
            if self.blocks:
                block[0] = self.blocks[-1][self.sizes[-1] - 1]
                size = 1  # Join adjacent blocks without dropping a segment.
            self.blocks.append(block)
            self.sizes.append(size)
        index = len(self.blocks) - 1
        self.blocks[index][self.sizes[index]] = pos
        self.sizes[index] += 1
        self.dirty.add(index)

    def array(self):
        if not self.blocks:
            return np.empty((0, 3))
        return np.vstack(
            [
                block[(1 if i else 0) : size]
                for i, (block, size) in enumerate(zip(self.blocks, self.sizes))
            ]
        )


class _StateTracks:
    def __init__(self, count):
        self.count = count
        self.reset()

    def reset(self, states=None):
        self.camera_poses = np.tile([0.0, 0, 0, 1, 0, 0, 0], (self.count, 1))
        self.trails = [_Trajectory() for _ in range(self.count)]
        self.has_states = False
        if states is not None:
            self.update(states)

    def update(self, camera_poses):
        self.camera_poses = camera_poses.copy()
        self.has_states = True
        for trail, pose in zip(self.trails, camera_poses):
            trail.append(pose[:3])


class _OrbitCamera:
    def __init__(self, distance):
        self.target = np.zeros(3)
        self.distance = distance
        self.yaw, self.tilt = 0.0, 0.0

    @property
    def eye(self):
        # OpenCV viewer cameras look along local +Z. Move opposite that axis
        # around the target, so it remains exactly at the image center.
        return self.target - self.rotation()[:, 2] * self.distance

    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        cos_tilt, sin_tilt = np.cos(self.tilt), np.sin(self.tilt)
        # Analytic orbit basis stays valid at both poles, including initial BEV.
        return (
            np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            @ np.array([[cos_tilt, 0, sin_tilt], [0, 1, 0], [-sin_tilt, 0, cos_tilt]])
            @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
        )

    def orbit(self, dx, dy):
        self.yaw = (self.yaw - dx * 0.005) % (2 * np.pi)
        self.tilt = (self.tilt + dy * 0.005) % (2 * np.pi)

    def zoom(self, delta):
        self.distance = float(
            np.clip(self.distance * math.exp(-np.clip(delta, -20, 20) * 0.15), 0.1, 100000)
        )

    def extrinsic(self):
        rotation = self.rotation()
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = rotation.T
        extrinsic[:3, 3] = -rotation.T @ self.eye
        return extrinsic


class CameraTrajectoryViewer:
    """CameraTrajectoryViewer(num_states, cam_intrinsic=None); update(states).

    State 0 is ground truth. All other states are caller-supplied predictions.
    Drag left to orbit ground truth; wheel changes distance; target stays centered.
    initial_height sets the initial overhead distance before orbiting.
    R requests a simulation reset through on_reset and clears all tracks.
    update(..., sim_time=t) also clears histories when simulation time rewinds.
    """

    def __init__(
        self,
        num_states,
        cam_intrinsic=None,
        *,
        image_size=(160, 120),
        camera_convention="mujoco",
        initial_height=6.0,
        frustum_depth=0.3,
        window_name="Geo2Sim - BEV Camera States and Trajectories",
        width=1000,
        height=700,
        on_reset=None,
        enable_window=True,
        visible=True,
    ):
        if (
            isinstance(num_states, (bool, np.bool_))
            or not isinstance(num_states, (int, np.integer))
            or num_states < 1
        ):
            raise ValueError("num_states must be a positive integer")
        if camera_convention not in ("mujoco", "opencv"):
            raise ValueError("camera_convention must be mujoco or opencv")
        if (
            len(image_size) != 2
            or any(int(v) != v or v <= 0 for v in image_size)
            or not np.isfinite(initial_height)
            or initial_height <= 0
            or not np.isfinite(frustum_depth)
            or frustum_depth <= 0
        ):
            raise ValueError("Image size, follow height and frustum depth must be positive")
        self.num_states = int(num_states)
        self.intrinsic_matrix = (
            default_camera_intrinsic(image_size)
            if cam_intrinsic is None
            else np.array(cam_intrinsic, dtype=float, copy=True)
        )
        if (
            self.intrinsic_matrix.shape != (3, 3)
            or not np.isfinite(self.intrinsic_matrix).all()
            or self.intrinsic_matrix[0, 0] <= 0
            or self.intrinsic_matrix[1, 1] <= 0
            or not np.allclose(self.intrinsic_matrix[2], [0, 0, 1])
            or abs(np.linalg.det(self.intrinsic_matrix)) < 1e-12
        ):
            raise ValueError("cam_intrinsic must be a valid 3x3 pinhole K matrix")
        self.image_size = tuple(map(int, image_size))
        self.colors = np.array(
            [
                colorsys.hsv_to_rgb((0.5 + i * 0.61803398875) % 1, 0.85, 1.0)
                for i in range(self.num_states)
            ]
        )
        self._tracks = _StateTracks(self.num_states)
        self._time = None
        self._closed = False
        self.last_error = None
        self._on_reset = on_reset
        self._lock = threading.RLock()
        self._process, self._commands, self._status = None, None, None
        self._reset_requested = None
        if enable_window:
            context = mp.get_context("spawn")
            self._commands = context.Queue()
            self._reset_requested, self._window_closed = (
                context.Event(),
                context.Event(),
            )
            self._status, child_status = context.Pipe(duplex=False)
            config = dict(
                intrinsic_matrix=self.intrinsic_matrix,
                image_size=self.image_size,
                count=self.num_states,
                colors=self.colors,
                convention=camera_convention,
                initial_height=float(initial_height),
                depth=float(frustum_depth),
                name=str(window_name),
                width=int(width),
                height=int(height),
                visible=bool(visible),
            )
            self._process = context.Process(
                target=_window_process,
                args=(
                    config,
                    self._commands,
                    child_status,
                    self._reset_requested,
                    self._window_closed,
                ),
                daemon=True,
            )
            try:
                self._process.start()
                child_status.close()
                if not self._status.poll(30):
                    raise RuntimeError("Timed out opening the state visualizer window")
                kind, message = self._status.recv()
                if kind != "ready":
                    raise RuntimeError(f"State visualizer could not start: {message}")
            except EOFError:
                self.close()
                raise RuntimeError("State visualizer process exited during startup") from None
            except BaseException:
                child_status.close()
                self.close()
                raise

    @property
    def states(self):
        return self._tracks.camera_poses.copy()

    @property
    def trajectories(self):
        return [trail.array() for trail in self._tracks.trails]

    @property
    def process_id(self):
        """Identify the live window process so app-level shortcuts can recognize it."""
        if self._process is None or not self.is_running:
            return None
        return self._process.pid

    @property
    def is_running(self):
        if self._closed:
            return False
        if self._process is None:
            return True
        if self._window_closed.is_set() or not self._process.is_alive():
            if self._status.poll():
                try:
                    kind, message = self._status.recv()
                    if kind == "error":
                        self.last_error = message
                except EOFError:
                    pass
            return False
        return True

    def update(self, states, *, sim_time=None):
        with self._lock:
            if not self.is_running:
                return False
            camera_poses = _parse_states(
                states, self.num_states
            )  # Validate the whole batch before changing anything.
            if sim_time is not None and not np.isfinite(sim_time):
                raise ValueError("sim_time must be finite")
            if self._reset_requested is not None and self._reset_requested.is_set():
                self.reset()
                if self._on_reset is not None:
                    self._on_reset()
                return True  # Discard the batch computed before the reset request.
            if sim_time is not None and self._time is not None and sim_time < self._time:
                self.reset()
            self._time = sim_time
            self._tracks.update(camera_poses)
            if self._commands is not None:
                self._commands.put_nowait(("update", camera_poses))
            return True

    def reset(self, states=None):
        with self._lock:
            camera_poses = None if states is None else _parse_states(states, self.num_states)
            self._tracks.reset(camera_poses)
            self._time = None
            if self._reset_requested is not None:
                self._reset_requested.clear()
            if self._commands is not None and self.is_running:
                self._commands.put_nowait(("reset", camera_poses))

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._commands is not None and self.is_running:
                self._commands.put_nowait(("close", None))
            self._closed = True
        if self._process is not None and self._process.pid is not None:
            self._process.join(5)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(2)
        if self._commands is not None:
            self._commands.cancel_join_thread()
            self._commands.close()
            self._status.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _window_process(config, commands, status, reset_requested, closed):
    """All Open3D/GLFW calls stay on this subprocess's main thread."""
    visualizer = None
    try:
        import open3d as o3d

        visualizer = o3d.visualization.VisualizerWithKeyCallback()
        if not visualizer.create_window(
            config["name"], config["width"], config["height"], visible=config["visible"]
        ):
            raise RuntimeError("Open3D could not create its window")
        option = visualizer.get_render_option()
        option.background_color = np.array([0.055, 0.065, 0.085])
        option.line_width, option.point_size = 2.0, 8.0
        # Reference geometry establishes the initial view without tying it to trail bounds.
        values = np.arange(-20, 21, 1.0)
        grid_points, grid_edges = [], []
        for value in values:
            for a, b in [
                ([-20, value, 0], [20, value, 0]),
                ([value, -20, 0], [value, 20, 0]),
            ]:
                grid_edges.append([len(grid_points), len(grid_points) + 1])
                grid_points.extend([a, b])
        grid = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(grid_points),
            o3d.utility.Vector2iVector(grid_edges),
        )
        grid.paint_uniform_color([0.20, 0.23, 0.28])
        visualizer.add_geometry(grid)
        visualizer.add_geometry(
            o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5),
            reset_bounding_box=False,
        )
        state_tracks = _StateTracks(config["count"])
        orbit_camera = _OrbitCamera(config["initial_height"])
        template, edges = _camera_frustum(
            config["intrinsic_matrix"], config["image_size"], config["depth"], config["convention"]
        )
        frustums = [o3d.geometry.LineSet() for _ in range(config["count"])]
        trail_geometries = [[] for _ in range(config["count"])]
        for geometry, color in zip(frustums, config["colors"]):
            geometry.lines = o3d.utility.Vector2iVector(edges)
            geometry.points = o3d.utility.Vector3dVector(np.zeros_like(template))
            geometry.colors = o3d.utility.Vector3dVector(np.tile(color, (len(edges), 1)))
            visualizer.add_geometry(geometry, reset_bounding_box=False)
        mouse = dict(down=False, previous=None)
        awaiting_reset = False

        def clear(states=None):
            for geometries in trail_geometries:
                for geometry in geometries:
                    visualizer.remove_geometry(geometry, reset_bounding_box=False)
                geometries.clear()
            state_tracks.reset(states)
            orbit_camera.target[:] = 0 if states is None else states[0, :3]
            for geometry in frustums:
                geometry.points = o3d.utility.Vector3dVector(np.zeros_like(template))
                visualizer.update_geometry(geometry)

        def reset_key(_):
            nonlocal awaiting_reset
            clear()
            awaiting_reset = True
            reset_requested.set()
            return False

        def key_action(_, action, modifiers):
            return reset_key(visualizer) if action == 1 else False

        def button(_, button, action, modifiers):
            if button == 0:
                mouse["down"] = action == 1
                mouse["previous"] = None
            return False  # Replaces the default orbit/pan actions.

        def move(_, x, y):
            if mouse["down"] and mouse["previous"] is not None:
                dx, dy = np.array([x, y]) - mouse["previous"]
                orbit_camera.orbit(dx, dy)
            mouse["previous"] = np.array([x, y])
            return False

        def scroll(_, x, y):
            orbit_camera.zoom(y)
            return False

        visualizer.register_key_action_callback(ord("R"), key_action)
        visualizer.register_mouse_button_callback(button)
        visualizer.register_mouse_move_callback(move)
        visualizer.register_mouse_scroll_callback(scroll)
        status.send(("ready", None))
        running = True
        while running:
            for _ in range(5000):
                try:
                    command, value = commands.get_nowait()
                except queue.Empty:
                    break
                if command == "close":
                    running = False
                    break
                if command == "reset":
                    clear(value)
                    awaiting_reset = False
                elif command == "update" and not awaiting_reset:
                    state_tracks.update(value)
            if not running or not visualizer.poll_events():
                break
            if state_tracks.has_states:
                orbit_camera.target[:] = state_tracks.camera_poses[0, :3]
                for index, (pose, trail, geometry) in enumerate(
                    zip(state_tracks.camera_poses, state_tracks.trails, frustums)
                ):
                    geometry.points = o3d.utility.Vector3dVector(
                        template @ _quaternion_rotation(pose[3:]).T + pose[:3]
                    )
                    visualizer.update_geometry(geometry)
                    for chunk in sorted(trail.dirty):
                        size = trail.sizes[chunk]
                        if size < 2:
                            continue  # A stationary state's first point has no segment yet.
                        is_new = chunk == len(trail_geometries[index])
                        if is_new:
                            line = o3d.geometry.LineSet()
                            trail_geometries[index].append(line)
                        line = trail_geometries[index][chunk]
                        line.points = o3d.utility.Vector3dVector(trail.blocks[chunk][:size])
                        line.lines = o3d.utility.Vector2iVector(
                            np.column_stack([np.arange(size - 1), np.arange(1, size)])
                        )
                        line.colors = o3d.utility.Vector3dVector(
                            np.tile(config["colors"][index], (size - 1, 1))
                        )
                        if is_new:
                            visualizer.add_geometry(line, reset_bounding_box=False)
                        else:
                            visualizer.update_geometry(line)
                    trail.dirty.clear()
            view = visualizer.get_view_control()
            parameters = view.convert_to_pinhole_camera_parameters()
            parameters.extrinsic = orbit_camera.extrinsic()
            view.convert_from_pinhole_camera_parameters(parameters, allow_arbitrary=True)
            view.set_constant_z_near(0.01)
            view.set_constant_z_far(max(100.0, orbit_camera.distance * 10))
            visualizer.update_renderer()
            time.sleep(1 / 30)
    except Exception as error:
        try:
            status.send(("error", str(error)))
        except (BrokenPipeError, OSError):
            pass
    finally:
        if visualizer is not None:
            visualizer.destroy_window()
        closed.set()
        status.close()
