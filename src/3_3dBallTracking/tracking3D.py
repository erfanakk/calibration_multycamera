#tracking3D.py
import os
import sys
import glob
import json
import pickle
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import UnivariateSpline
from utils3DBallTracking.particleFilter3D import ParticleFilter

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

# Compatibility shim for loading pickled CameraInfo objects that reference module name "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.utils import *
from utils.config import *

outlier_threshold = 4.0
SMOOTHING_FACTOR = 2
WINDOW_SIZE = 8
TRACK_X_BOUNDS = (-5.0, 50.0)
TRACK_Y_BOUNDS = (-5.0, 30.0)
TRACK_Z_BOUNDS = (-3.0, 15.0)
USE_FIXED_PLOT_Z_RANGE = True
FIXED_PLOT_Z_RANGE = (0.0, 6.0)

SEED_VAL = 61
np.random.seed(SEED_VAL)


def resolve_3d_detections_file():
    candidate_dirs = [PATH_3D_DETECTIONS_04]
    legacy_dir = os.path.normpath(PATH_3D_DETECTIONS_04.replace("\\", "/").replace("/src/data/", "/data/"))
    if legacy_dir not in candidate_dirs:
        candidate_dirs.append(legacy_dir)

    for d in candidate_dirs:
        preferred = os.path.join(d, "points_3d_full_video.pkl")
        if os.path.exists(preferred):
            return preferred

    for d in candidate_dirs:
        full_named = glob.glob(os.path.join(d, "points_3d_full_*.pkl"))
        if full_named:
            return max(full_named, key=os.path.getmtime)

    for d in candidate_dirs:
        legacy = glob.glob(os.path.join(d, "points_3d_action*.pkl"))
        if legacy:
            return max(legacy, key=os.path.getmtime)
    return None


def resolve_camera_positions_file():
    candidates = [PATH_CAMERA_POS]
    legacy = os.path.normpath(PATH_CAMERA_POS.replace("\\", "/").replace("/src/data/", "/data/"))
    if legacy not in candidates:
        candidates.append(legacy)
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def parse_xyz(value):
    if isinstance(value, dict):
        if all(k in value for k in ("x", "y", "z")):
            try:
                return np.array([float(value["x"]), float(value["y"]), float(value["z"])], dtype=float)
            except (TypeError, ValueError):
                return None
        return None

    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=float)
        except (TypeError, ValueError):
            return None
    return None


def extract_camera_points(data):
    camera_points = {}

    # Format: {"camera_positions": {"1": [x,y,z], "2": [x,y,z]}}
    camera_positions = data.get("camera_positions")
    if isinstance(camera_positions, dict):
        for cam_id, cam_pos in camera_positions.items():
            parsed = parse_xyz(cam_pos)
            if parsed is not None:
                camera_points[str(cam_id)] = parsed

    # Format: {"camera_1": [...], "camera_2": [...]} or {"cam1": [...], "cam2": [...]}
    key_aliases = {
        "1": ("camera_1", "cam1", "camera1"),
        "2": ("camera_2", "cam2", "camera2"),
    }
    for cam_id, aliases in key_aliases.items():
        for key in aliases:
            if key in data:
                parsed = parse_xyz(data[key])
                if parsed is not None:
                    camera_points[cam_id] = parsed
                    break

    # Format: {"cameras": [{"id": 1, "position": [x,y,z]}, ...]}
    cameras_list = data.get("cameras")
    if isinstance(cameras_list, list):
        for camera_obj in cameras_list:
            if not isinstance(camera_obj, dict):
                continue
            cam_id = str(camera_obj.get("id", "")).strip()
            parsed = parse_xyz(camera_obj.get("position"))
            if cam_id and parsed is not None:
                camera_points[cam_id] = parsed

    return camera_points


def extract_camera_directions(data):
    camera_dirs = {}
    camera_directions = data.get("camera_directions")
    if not isinstance(camera_directions, dict):
        return camera_dirs

    for cam_id, cam_dir in camera_directions.items():
        parsed = parse_xyz(cam_dir)
        if parsed is not None:
            camera_dirs[str(cam_id)] = parsed
    return camera_dirs


def load_field_points():
    camera_pos_path = resolve_camera_positions_file()
    if camera_pos_path is None:
        return None, None, {}, {}
    with open(camera_pos_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    camera_points = extract_camera_points(data)
    camera_dirs = extract_camera_directions(data)
    field_corners = data.get("field_corners", [])
    if not field_corners:
        return camera_pos_path, None, camera_points, camera_dirs
    return camera_pos_path, np.array(field_corners), camera_points, camera_dirs


def load_calibrated_camera_poses():
    camera_points = {}
    camera_dirs = {}

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    for cam_id in VALID_CAMERA_NUMBERS:
        cam_info, _ = take_info_camera(cam_id, camera_infos)
        if cam_info is None:
            continue
        extrinsic = getattr(cam_info, "extrinsic_matrix", None)
        if extrinsic is None:
            continue

        E = np.asarray(extrinsic, dtype=float)
        if E.shape != (4, 4):
            continue

        position = E[:3, 3]
        direction = E[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm

        camera_points[str(cam_id)] = position
        camera_dirs[str(cam_id)] = direction

    return camera_points, camera_dirs


def is_valid_point(point):
    p = np.asarray(point, dtype=float)
    if p.shape[0] < 3 or not np.all(np.isfinite(p)):
        return False
    x, y, z = p[:3]
    return (
        TRACK_X_BOUNDS[0] < x < TRACK_X_BOUNDS[1]
        and TRACK_Y_BOUNDS[0] < y < TRACK_Y_BOUNDS[1]
        and TRACK_Z_BOUNDS[0] < z < TRACK_Z_BOUNDS[1]
    )

def smooth_trajectory(trajectory):
    """
    Smooths the 3D trajectory data using spline interpolation and a moving average filter.

    Parameters:
        trajectory (list): list of tuples containing frame number and (x, y, z) coordinates.

    Returns:
        tuple: containing arrays of interpolated and smoothed x, y, z coordinates along with frames.
    """
    
    if len(trajectory) < 3:
        raise ValueError("Need at least 3 trajectory points for smoothing.")

    frames, xs, ys, zs = zip(*trajectory)

    spline_x = UnivariateSpline(frames, xs, s=SMOOTHING_FACTOR)
    spline_y = UnivariateSpline(frames, ys, s=SMOOTHING_FACTOR)
    spline_z = UnivariateSpline(frames, zs, s=SMOOTHING_FACTOR)

    interp_frames = np.arange(frames[0], frames[-1] + 1, 1)
    interp_xs = spline_x(interp_frames)
    interp_ys = spline_y(interp_frames)
    interp_zs = spline_z(interp_frames)

    interp_xs = moving_average(interp_xs, WINDOW_SIZE)
    interp_ys = moving_average(interp_ys, WINDOW_SIZE)
    interp_zs = moving_average(interp_zs, WINDOW_SIZE)
    interp_frames = interp_frames[WINDOW_SIZE - 1:]

    return interp_frames, interp_xs, interp_ys, interp_zs


def set_dynamic_axes(ax, trajectory, field_points=None, camera_points=None):
    points = []

    if trajectory:
        _, xs, ys, zs = zip(*trajectory)
        points.extend(np.column_stack([xs, ys, zs]))

    if field_points is not None and len(field_points) > 0:
        points.extend(np.asarray(field_points, dtype=float))

    if camera_points:
        for p in camera_points.values():
            points.append(np.asarray(p, dtype=float))

    if not points:
        return

    pts = np.asarray(points, dtype=float)
    mins = np.nanmin(pts, axis=0)
    maxs = np.nanmax(pts, axis=0)
    pad = np.array([2.0, 2.0, 1.0], dtype=float)

    ax.set_xlim([mins[0] - pad[0], maxs[0] + pad[0]])
    ax.set_ylim([mins[1] - pad[1], maxs[1] + pad[1]])
    ax.set_zlim([mins[2] - pad[2], maxs[2] + pad[2]])
    set_axes_equal_scaling(ax)


def infer_plot_z_sign(camera_points):
    if not camera_points:
        return 1.0
    zs = [float(p[2]) for p in camera_points.values()]
    return -1.0 if float(np.median(zs)) < 0.0 else 1.0


def trajectory_for_plot(trajectory, z_sign):
    # Convert to positive height convention for visualization.
    return [(f, float(x), float(y), max(0.0, z_sign * float(z))) for f, x, y, z in trajectory]


def camera_points_for_plot(camera_points, z_sign):
    # Convert camera heights to positive display convention.
    out = {}
    for cam_id, p in camera_points.items():
        q = np.asarray(p, dtype=float).copy()
        q[2] = max(0.0, z_sign * q[2])
        out[cam_id] = q
    return out


def plot_trajectory(interp_xs, interp_ys, interp_zs, trajectory, source_name):
    """
    Plots the original and smoothed 3D trajectory along with field points.

    Parameters:
        interp_frames (array-like): list of interpolated frame numbers.
        interp_xs (array-like): interpolated x-coordinates.
        interp_ys (array-like): interpolated y-coordinates.
        interp_zs (array-like): interpolated z-coordinates.
        trajectory (list): list of tuples containing original frame number and (x, y, z) coordinates.
        source_name (str): source file label for plot title.

    Returns:
        None
    """

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    camera_pos_path, field_points, json_camera_points, json_camera_dirs = load_field_points()
    if field_points is not None:
        ax.scatter(field_points[:, 0], field_points[:, 1], field_points[:, 2], color='red', label='Field Corners')
    else:
        missing_path = camera_pos_path if camera_pos_path is not None else PATH_CAMERA_POS
        print(f"[WARN] camera_positions.json not found/invalid at {missing_path}. Plotting trajectory without field corners.")

    camera_points, camera_dirs = load_calibrated_camera_poses()
    if not camera_points and json_camera_points:
        print("[WARN] Calibration camera poses not available. Falling back to camera poses from JSON.")
        camera_points, camera_dirs = json_camera_points, json_camera_dirs
    z_sign = infer_plot_z_sign(camera_points)
    camera_points = camera_points_for_plot(camera_points, z_sign)
    trajectory_plot = trajectory_for_plot(trajectory, z_sign)
    _, xs, ys, zs = zip(*trajectory_plot)
    interp_zs_plot = np.maximum(z_sign * np.asarray(interp_zs, dtype=float), 0.0)

    if camera_points:
        color_map = {"1": "darkgreen", "2": "orange"}
        for cam_id in sorted(camera_points.keys()):
            cam_pos = camera_points[cam_id]
            color = color_map.get(cam_id, "black")
            ax.scatter(
                [cam_pos[0]],
                [cam_pos[1]],
                [cam_pos[2]],
                color=color,
                marker="^",
                s=90,
                label=f"Camera {cam_id}",
            )
            ax.text(cam_pos[0], cam_pos[1], cam_pos[2] + 0.2, f"Cam{cam_id}", color=color)

            cam_dir = camera_dirs.get(cam_id)
            if cam_dir is not None and np.linalg.norm(cam_dir) > 0:
                d = np.asarray(cam_dir, dtype=float).copy()
                d[2] = z_sign * d[2]
                if np.linalg.norm(d) > 0:
                    d = d / np.linalg.norm(d)
                ax.quiver(
                    cam_pos[0], cam_pos[1], cam_pos[2],
                    d[0], d[1], d[2],
                    length=3.0,
                    normalize=True,
                    color=color,
                )

    set_dynamic_axes(ax, trajectory_plot, field_points=field_points, camera_points=camera_points)

    ax.plot(interp_xs, interp_ys, interp_zs_plot, label="Smoothed Trajectory", color="blue", lw=2)
    ax.scatter(xs, ys, zs, label="Detections", color="lightblue", s=15)
    if USE_FIXED_PLOT_Z_RANGE:
        ax.set_zlim([FIXED_PLOT_Z_RANGE[0], FIXED_PLOT_Z_RANGE[1]])
    else:
        zmin, zmax = ax.get_zlim()
        ax.set_zlim([0.0, max(1.0, zmax)])

    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_zlabel("Z Position")
    ax.legend()
    plt.title(f"3D Ball Tracking ({source_name})")
    plt.show()


def track_ball_pf_3D():
    
    """
    Tracks a 3D ball using a particle filter based on full-video 3D detections.
    The function initializes a particle filter with the first valid detection, and iteratively updates the filter
    based on subsequent detections to estimate the ball's trajectory. At the end it applies smoothing 
    operations to the trajectory and plotting the results.    
    """
    
    detections_path = resolve_3d_detections_file()
    source_name = os.path.basename(detections_path) if detections_path else "unknown"
    if detections_path is None or not os.path.exists(detections_path):
        raise FileNotFoundError(
            "3D detections not found. Run saveTriangulations.py first to create points_3d_full_video.pkl."
        )
    with open(detections_path, "rb") as f:
        detections = pickle.load(f)

    first_detection = None
    for frame in sorted(detections.keys()):
        detection_list = detections.get(frame, [])
        valid_detections = [np.asarray(d, dtype=float) for d in detection_list if is_valid_point(d)]
        if valid_detections:
            first_detection = np.mean(valid_detections, axis=0)
            break

    if first_detection is None:
        raise ValueError(
            "No 3D detections available to initialize. "
            "Run saveDetections.py for camera 1 and 2, then run saveTriangulations.py."
        )
    if np.isnan(first_detection).any():
        raise ValueError("Initial detection is invalid (NaN). Check triangulations/detections.")

    particle_filter = ParticleFilter(
        initial_state=first_detection,
        num_particles=1000,
        process_noise_std=1.0,
        measurement_noise_std=2.0,
        initial_state_std=1.0
    )
    
    trajectory = []
    frames_with_detections = sorted(detections.keys())
    for frame in range(frames_with_detections[0], frames_with_detections[-1] + 1):
        detection_list = detections.get(frame, [])
        valid_detections = [np.asarray(d, dtype=float) for d in detection_list if is_valid_point(d)]

        if valid_detections:
            particle_filter.predict()
            particle_mean = particle_filter.estimate()
            closest_detection = min(valid_detections, key=lambda d: np.linalg.norm(d - particle_mean))

            if trajectory:
                last_position = np.array(trajectory[-1][1:])
                distance_to_last = np.linalg.norm(last_position - closest_detection)
                if distance_to_last > outlier_threshold:
                    continue

            weights = particle_filter.update_weights(closest_detection)
            particle_filter.resample(weights)
            estimated_state = particle_filter.estimate()
            trajectory.append((frame, *estimated_state))
        else:
            particle_filter.predict()
            estimated_state = particle_filter.estimate()
            if is_valid_point(estimated_state):
                trajectory.append((frame, *estimated_state))

    if len(trajectory) < 3:
        raise ValueError(
            "Too few valid trajectory points after filtering. "
            "Improve 2D detections and rerun saveTriangulations.py."
        )

    _, interp_xs, interp_ys, interp_zs = smooth_trajectory(trajectory)

    plot_trajectory(interp_xs, interp_ys, interp_zs, trajectory, source_name)


if __name__ == "__main__":
    
    track_ball_pf_3D()
