# tracking3D.py
import argparse
import csv
import glob
import importlib.util
import json
import os
import pickle
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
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

from utils.config import *  # noqa: F403
from utils.utils import *  # noqa: F403

SEED_VAL = 61
USE_FIXED_PLOT_Z_RANGE = True
FIXED_PLOT_Z_RANGE = (0.0, 6.0)
DEFAULT_FPS = 25.0
TRACK_LOG_EVERY_N_FRAMES = int(os.environ.get("TRACK3D_LOG_EVERY_N_FRAMES", "200"))
TRACK_VERBOSE_FRAME_LOG = os.environ.get("TRACK3D_VERBOSE_FRAME_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
TRACK_WRITE_REPORT = os.environ.get("TRACK3D_WRITE_REPORT", "1").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Tracking3DConfig:
    preset: str = "balanced"
    outlier_threshold: float = 4.0
    smoothing_factor: float = 2.0
    window_size: int = 8
    track_x_bounds: tuple = (-5.0, 50.0)
    track_y_bounds: tuple = (-5.0, 30.0)
    track_z_bounds: tuple = (-3.0, 15.0)
    num_particles: int = 1000
    process_noise_std: float = 1.0
    measurement_noise_std: float = 2.0
    initial_state_std: float = 1.0
    append_prediction_on_outlier: bool = True
    reacquire_after_gap_frames: int = 8
    max_prediction_gap_frames: int = 10
    reasonable_air_height_m: float = 6.0
    max_reasonable_speed_mps: float = 35.0
    max_reasonable_accel_mps2: float = 450.0


PRESETS = {
    "strict": Tracking3DConfig(
        preset="strict",
        outlier_threshold=2.5,
        smoothing_factor=1.5,
        window_size=6,
        process_noise_std=0.6,
        measurement_noise_std=1.2,
        append_prediction_on_outlier=False,
        reacquire_after_gap_frames=12,
        max_prediction_gap_frames=4,
    ),
    "balanced": Tracking3DConfig(),
    "air_sensitive": Tracking3DConfig(
        preset="air_sensitive",
        outlier_threshold=7.0,
        smoothing_factor=1.0,
        window_size=4,
        process_noise_std=1.8,
        measurement_noise_std=1.0,
        append_prediction_on_outlier=True,
        reacquire_after_gap_frames=5,
        max_prediction_gap_frames=6,
    ),
    "smooth": Tracking3DConfig(
        preset="smooth",
        outlier_threshold=4.5,
        smoothing_factor=8.0,
        window_size=12,
        process_noise_std=0.7,
        measurement_noise_std=2.5,
        append_prediction_on_outlier=True,
        reacquire_after_gap_frames=10,
        max_prediction_gap_frames=12,
    ),
    "high_process_low_measurement": Tracking3DConfig(
        preset="high_process_low_measurement",
        outlier_threshold=6.0,
        smoothing_factor=1.0,
        window_size=4,
        process_noise_std=2.2,
        measurement_noise_std=0.9,
        append_prediction_on_outlier=True,
        reacquire_after_gap_frames=5,
        max_prediction_gap_frames=6,
    ),
    "high_threshold_air": Tracking3DConfig(
        preset="high_threshold_air",
        outlier_threshold=9.0,
        smoothing_factor=1.5,
        window_size=5,
        process_noise_std=1.5,
        measurement_noise_std=1.2,
        append_prediction_on_outlier=True,
        reacquire_after_gap_frames=5,
        max_prediction_gap_frames=8,
    ),
    "low_smoothing_air": Tracking3DConfig(
        preset="low_smoothing_air",
        outlier_threshold=6.0,
        smoothing_factor=0.5,
        window_size=3,
        process_noise_std=1.6,
        measurement_noise_std=1.1,
        append_prediction_on_outlier=True,
        reacquire_after_gap_frames=5,
        max_prediction_gap_frames=5,
    ),
}


def log(message, level="INFO"):
    print(f"[{level}] {message}")


def point_list(value):
    if value is None:
        return None
    p = np.asarray(value, dtype=float)
    if p.shape[0] < 3 or not np.all(np.isfinite(p[:3])):
        return None
    return [float(p[0]), float(p[1]), float(p[2])]


def resolve_3d_detections_file():
    candidate_dirs = [PATH_3D_DETECTIONS_04]  # noqa: F405
    legacy_dir = os.path.normpath(PATH_3D_DETECTIONS_04.replace("\\", "/").replace("/src/data/", "/data/"))  # noqa: F405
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
    candidates = [PATH_CAMERA_POS]  # noqa: F405
    legacy = os.path.normpath(PATH_CAMERA_POS.replace("\\", "/").replace("/src/data/", "/data/"))  # noqa: F405
    if legacy not in candidates:
        candidates.append(legacy)
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def resolve_video_fps(default=DEFAULT_FPS):
    for name in ("cam1.mp4", "cam2.mp4"):
        path = Path(PATH_VIDEOS) / name  # noqa: F405
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if fps > 1.0:
            return fps
    return float(default)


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
    camera_positions = data.get("camera_positions")
    if isinstance(camera_positions, dict):
        for cam_id, cam_pos in camera_positions.items():
            parsed = parse_xyz(cam_pos)
            if parsed is not None:
                camera_points[str(cam_id)] = parsed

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
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)  # noqa: F405
    for cam_id in VALID_CAMERA_NUMBERS:  # noqa: F405
        cam_info, _ = take_info_camera(cam_id, camera_infos)  # noqa: F405
        if cam_info is None:
            continue
        extrinsic = getattr(cam_info, "extrinsic_matrix", None)
        if extrinsic is None:
            continue
        e = np.asarray(extrinsic, dtype=float)
        if e.shape != (4, 4):
            continue
        position = e[:3, 3]
        direction = e[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        camera_points[str(cam_id)] = position
        camera_dirs[str(cam_id)] = direction
    return camera_points, camera_dirs


def is_valid_point(point, config):
    p = np.asarray(point, dtype=float)
    if p.shape[0] < 3 or not np.all(np.isfinite(p[:3])):
        return False
    x, y, z = p[:3]
    return (
        config.track_x_bounds[0] < x < config.track_x_bounds[1]
        and config.track_y_bounds[0] < y < config.track_y_bounds[1]
        and config.track_z_bounds[0] < z < config.track_z_bounds[1]
    )


def summarize_3d_detections(detections, config):
    stats = {
        "frames_total": 0,
        "frames_with_any_points": 0,
        "frames_with_valid_points": 0,
        "points_total": 0,
        "points_valid": 0,
        "x_min": None,
        "x_max": None,
        "y_min": None,
        "y_max": None,
        "z_min": None,
        "z_max": None,
    }
    for _, detection_list in detections.items():
        stats["frames_total"] += 1
        if detection_list:
            stats["frames_with_any_points"] += 1
        valid_here = 0
        for p in detection_list:
            stats["points_total"] += 1
            if not is_valid_point(p, config):
                continue
            valid_here += 1
            stats["points_valid"] += 1
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
            for key, value in (("x", px), ("y", py), ("z", pz)):
                stats[f"{key}_min"] = value if stats[f"{key}_min"] is None else min(float(stats[f"{key}_min"]), value)
                stats[f"{key}_max"] = value if stats[f"{key}_max"] is None else max(float(stats[f"{key}_max"]), value)
        if valid_here > 0:
            stats["frames_with_valid_points"] += 1
    return stats


def smooth_trajectory_rows(raw_rows, config):
    trajectory_rows = [r for r in raw_rows if r.get("x") is not None]
    if len(trajectory_rows) < 3:
        return [], {"max_smoothing_displacement": None, "median_smoothing_displacement": None}

    frames = np.asarray([int(r["frame_idx"]) for r in trajectory_rows], dtype=int)
    xs = np.asarray([float(r["x"]) for r in trajectory_rows], dtype=float)
    ys = np.asarray([float(r["y"]) for r in trajectory_rows], dtype=float)
    zs = np.asarray([float(r["z"]) for r in trajectory_rows], dtype=float)

    interp_frames = np.arange(int(frames[0]), int(frames[-1]) + 1, 1)
    spline_x = UnivariateSpline(frames, xs, s=float(config.smoothing_factor))
    spline_y = UnivariateSpline(frames, ys, s=float(config.smoothing_factor))
    spline_z = UnivariateSpline(frames, zs, s=float(config.smoothing_factor))
    interp_xs = spline_x(interp_frames)
    interp_ys = spline_y(interp_frames)
    interp_zs = spline_z(interp_frames)

    window = max(1, int(config.window_size))
    if window > 1:
        kernel = np.ones(window, dtype=float) / float(window)
        interp_xs = np.convolve(interp_xs, kernel, mode="same")
        interp_ys = np.convolve(interp_ys, kernel, mode="same")
        interp_zs = np.convolve(interp_zs, kernel, mode="same")

    raw_by_frame = {int(r["frame_idx"]): r for r in trajectory_rows}
    displacements = []
    smoothed_rows = []
    for i, frame in enumerate(interp_frames):
        point = np.asarray([interp_xs[i], interp_ys[i], interp_zs[i]], dtype=float)
        raw = raw_by_frame.get(int(frame))
        disp = None
        if raw is not None:
            raw_point = np.asarray([float(raw["x"]), float(raw["y"]), float(raw["z"])], dtype=float)
            disp = float(np.linalg.norm(point - raw_point))
            displacements.append(disp)
        smoothed_rows.append(
            {
                "frame_idx": int(frame),
                "x": float(point[0]),
                "y": float(point[1]),
                "z": float(point[2]),
                "height_positive": max(0.0, float(point[2])),
                "source_type": "smoothed",
                "measurement_available": bool(raw.get("measurement_available", False)) if raw else False,
                "measurement_x": raw.get("measurement_x") if raw else None,
                "measurement_y": raw.get("measurement_y") if raw else None,
                "measurement_z": raw.get("measurement_z") if raw else None,
                "measurement_to_prediction_distance": raw.get("measurement_to_prediction_distance") if raw else None,
                "outlier_rejected": bool(raw.get("outlier_rejected", False)) if raw else False,
                "distance_to_previous": None,
                "raw_vs_smoothed_displacement": None if disp is None else round(disp, 6),
                "config_preset": config.preset,
            }
        )

    for prev, row in zip(smoothed_rows, smoothed_rows[1:]):
        row["distance_to_previous"] = float(
            np.linalg.norm(
                np.asarray([row["x"], row["y"], row["z"]], dtype=float)
                - np.asarray([prev["x"], prev["y"], prev["z"]], dtype=float)
            )
        )

    return smoothed_rows, {
        "max_smoothing_displacement": float(max(displacements)) if displacements else None,
        "median_smoothing_displacement": float(np.median(displacements)) if displacements else None,
    }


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
    set_axes_equal_scaling(ax)  # noqa: F405


def infer_plot_z_sign(camera_points):
    if not camera_points:
        return 1.0
    zs = [float(p[2]) for p in camera_points.values()]
    return -1.0 if float(np.median(zs)) < 0.0 else 1.0


def trajectory_for_plot(rows, z_sign):
    return [
        (int(r["frame_idx"]), float(r["x"]), float(r["y"]), max(0.0, z_sign * float(r["z"])))
        for r in rows
        if r.get("x") is not None
    ]


def camera_points_for_plot(camera_points, z_sign):
    out = {}
    for cam_id, p in camera_points.items():
        q = np.asarray(p, dtype=float).copy()
        q[2] = max(0.0, z_sign * q[2])
        out[cam_id] = q
    return out


def plot_trajectory(raw_rows, smoothed_rows, source_name, output_dir, preset):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    camera_pos_path, field_points, json_camera_points, json_camera_dirs = load_field_points()
    if field_points is not None:
        ax.scatter(field_points[:, 0], field_points[:, 1], field_points[:, 2], color="red", label="Field Corners")
    else:
        missing_path = camera_pos_path if camera_pos_path is not None else PATH_CAMERA_POS  # noqa: F405
        log(f"camera_positions.json not found/invalid at {missing_path}. Plotting without field corners.", level="WARN")

    camera_points, camera_dirs = load_calibrated_camera_poses()
    if not camera_points and json_camera_points:
        log("Calibration camera poses not available. Falling back to camera poses from JSON.", level="WARN")
        camera_points, camera_dirs = json_camera_points, json_camera_dirs
    z_sign = infer_plot_z_sign(camera_points)
    camera_points = camera_points_for_plot(camera_points, z_sign)
    raw_plot = trajectory_for_plot(raw_rows, z_sign)
    smoothed_plot = trajectory_for_plot(smoothed_rows, z_sign)

    if camera_points:
        color_map = {"1": "darkgreen", "2": "orange"}
        for cam_id in sorted(camera_points.keys()):
            cam_pos = camera_points[cam_id]
            color = color_map.get(cam_id, "black")
            ax.scatter([cam_pos[0]], [cam_pos[1]], [cam_pos[2]], color=color, marker="^", s=90, label=f"Camera {cam_id}")
            ax.text(cam_pos[0], cam_pos[1], cam_pos[2] + 0.2, f"Cam{cam_id}", color=color)
            cam_dir = camera_dirs.get(cam_id)
            if cam_dir is not None and np.linalg.norm(cam_dir) > 0:
                d = np.asarray(cam_dir, dtype=float).copy()
                d[2] = z_sign * d[2]
                if np.linalg.norm(d) > 0:
                    d = d / np.linalg.norm(d)
                ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], length=3.0, normalize=True, color=color)

    if smoothed_plot:
        _, xs, ys, zs = zip(*smoothed_plot)
        ax.plot(xs, ys, zs, label="Smoothed Trajectory", color="blue", lw=2)
    if raw_plot:
        _, xs, ys, zs = zip(*raw_plot)
        ax.scatter(xs, ys, zs, label="Raw PF Estimates", color="lightblue", s=15)

    set_dynamic_axes(ax, smoothed_plot or raw_plot, field_points=field_points, camera_points=camera_points)
    if USE_FIXED_PLOT_Z_RANGE:
        ax.set_zlim([FIXED_PLOT_Z_RANGE[0], FIXED_PLOT_Z_RANGE[1]])
    else:
        _, zmax = ax.get_zlim()
        ax.set_zlim([0.0, max(1.0, zmax)])
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_zlabel("Z Position")
    ax.legend()
    plt.title(f"3D Ball Tracking ({source_name}, {preset})")
    output_path = Path(output_dir) / f"tracking3d_plot_{preset}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Tracking plot saved to: {output_path}")


def load_air_events():
    candidates = [
        Path(PATH_VIDEOS) / "ball_2d_map_fusion" / "final_outputs" / "fusion_final_events.csv",  # noqa: F405
        Path(PATH_VIDEOS) / "ball_2d_map_fusion" / "debug_outputs" / "fusion_diagnosis" / "event_summary.csv",  # noqa: F405
    ]
    events = []
    source_path = None
    for path in candidates:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    events.append(
                        {
                            "event_id": int(row.get("event_id")),
                            "start_frame": int(row.get("start_frame")),
                            "end_frame": int(row.get("end_frame")),
                            "duration": int(row.get("duration") or row.get("duration_frames") or 0),
                        }
                    )
                except (TypeError, ValueError):
                    continue
        if events:
            source_path = str(path)
            break
    return events, source_path


def contiguous_missing_segments(frames):
    if not frames:
        return []
    out = []
    start = prev = int(frames[0])
    for f in frames[1:]:
        f = int(f)
        if f == prev + 1:
            prev = f
            continue
        out.append([start, prev])
        start = prev = f
    out.append([start, prev])
    return out


def compute_motion_metrics(rows, fps, config):
    valid_rows = [r for r in rows if r.get("x") is not None]
    steps = []
    speeds = []
    accelerations = []
    prev_speed = None
    prev_row = None
    for row in valid_rows:
        if prev_row is not None:
            dt_frames = max(1, int(row["frame_idx"]) - int(prev_row["frame_idx"]))
            step = float(
                np.linalg.norm(
                    np.asarray([row["x"], row["y"], row["z"]], dtype=float)
                    - np.asarray([prev_row["x"], prev_row["y"], prev_row["z"]], dtype=float)
                )
            )
            speed = step * float(fps) / float(dt_frames)
            steps.append(step)
            speeds.append(speed)
            if prev_speed is not None:
                accelerations.append(abs(speed - prev_speed) * float(fps) / float(dt_frames))
            prev_speed = speed
        prev_row = row

    zs = [float(r["z"]) for r in valid_rows]
    frame_nums = sorted(int(r["frame_idx"]) for r in valid_rows)
    gaps = [frame_nums[i] - frame_nums[i - 1] - 1 for i in range(1, len(frame_nums)) if frame_nums[i] - frame_nums[i - 1] > 1]
    return {
        "max_distance_to_previous": float(max(steps)) if steps else 0.0,
        "median_distance_to_previous": float(np.median(steps)) if steps else 0.0,
        "max_speed_m_per_s": float(max(speeds)) if speeds else 0.0,
        "median_speed_m_per_s": float(np.median(speeds)) if speeds else 0.0,
        "max_acceleration_m_per_s2": float(max(accelerations)) if accelerations else 0.0,
        "z_min": float(min(zs)) if zs else None,
        "z_max": float(max(zs)) if zs else None,
        "z_median": float(np.median(zs)) if zs else None,
        "frames_z_below_zero": int(sum(1 for z in zs if z < 0.0)),
        "frames_z_above_reasonable_air_height": int(sum(1 for z in zs if z > config.reasonable_air_height_m)),
        "smoothness_score": float(np.mean(accelerations)) if accelerations else 0.0,
        "gap_count": int(len(gaps)),
        "max_gap_frames": int(max(gaps)) if gaps else 0,
    }


def compute_air_event_metrics(rows, fps, config, air_events):
    rows_by_frame = {int(r["frame_idx"]): r for r in rows if r.get("x") is not None}
    event_rows = []
    for event in air_events:
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        frames = list(range(start, end + 1))
        tracked = [rows_by_frame[f] for f in frames if f in rows_by_frame]
        missing = [f for f in frames if f not in rows_by_frame]
        motion = compute_motion_metrics(tracked, fps, config)
        event_rows.append(
            {
                "event_id": int(event["event_id"]),
                "start_frame": start,
                "end_frame": end,
                "duration": int(event.get("duration") or len(frames)),
                "tracked_3d_coverage_frames": int(len(tracked)),
                "coverage_ratio": float(len(tracked) / float(max(1, len(frames)))),
                "measurement_update_frames": int(sum(1 for r in tracked if r.get("source_type") == "measurement_update")),
                "prediction_only_frames": int(sum(1 for r in tracked if r.get("source_type") == "prediction_only")),
                "outlier_rejections": int(sum(1 for r in tracked if r.get("outlier_rejected"))),
                "max_step_m": motion["max_distance_to_previous"],
                "median_step_m": motion["median_distance_to_previous"],
                "max_speed_m_per_s": motion["max_speed_m_per_s"],
                "median_speed_m_per_s": motion["median_speed_m_per_s"],
                "z_min": motion["z_min"],
                "z_max": motion["z_max"],
                "z_arc_plausible": bool(
                    motion["z_min"] is not None
                    and motion["z_min"] >= config.track_z_bounds[0]
                    and motion["z_max"] <= config.reasonable_air_height_m
                    and motion["max_speed_m_per_s"] <= config.max_reasonable_speed_mps
                ),
                "first_tracked_frame": int(tracked[0]["frame_idx"]) if tracked else None,
                "last_tracked_frame": int(tracked[-1]["frame_idx"]) if tracked else None,
                "lost_3d_segments": json.dumps(contiguous_missing_segments(missing)),
            }
        )
    return event_rows


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def output_paths(output_dir, preset):
    base = Path(output_dir)
    return {
        "pkl": base / "tracked_3d_trajectory.pkl",
        "jsonl": base / "tracked_3d_trajectory.jsonl",
        "csv": base / "tracked_3d_trajectory.csv",
        "raw_csv": base / f"tracked_3d_trajectory_raw_{preset}.csv",
        "smoothed_csv": base / f"tracked_3d_trajectory_smoothed_{preset}.csv",
        "report": base / f"tracking3d_report_{preset}.json",
        "air_events": base / f"tracking3d_air_events_{preset}.csv",
        "sweep": base / "tracking3d_sweep_results.csv",
    }


def serialize_config(config):
    data = asdict(config)
    for key in ("track_x_bounds", "track_y_bounds", "track_z_bounds"):
        data[key] = [float(data[key][0]), float(data[key][1])]
    return data


def track_ball_pf_3D(config=None, output_dir=None, write_outputs=True, write_tracked_pkl=True, write_tracked_jsonl=True, no_plot=False):
    config = config or PRESETS["balanced"]
    output_dir = output_dir or PATH_3D_DETECTIONS_04  # noqa: F405
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(SEED_VAL)

    detections_path = resolve_3d_detections_file()
    source_name = os.path.basename(detections_path) if detections_path else "unknown"
    if detections_path is None or not os.path.exists(detections_path):
        raise FileNotFoundError("3D detections not found. Run saveTriangulations.py first to create points_3d_full_video.pkl.")

    with open(detections_path, "rb") as f:
        detections = pickle.load(f)
    if not isinstance(detections, dict) or not detections:
        raise ValueError(f"3D detections file is empty or invalid: {detections_path}")

    log(f"Using 3D detections file: {detections_path}")
    log(
        f"Track config | preset={config.preset} | outlier_threshold={config.outlier_threshold} "
        f"| smoothing_factor={config.smoothing_factor} | window_size={config.window_size} "
        f"| process_noise={config.process_noise_std} | measurement_noise={config.measurement_noise_std} "
        f"| particles={config.num_particles} | append_prediction_on_outlier={config.append_prediction_on_outlier}"
    )

    detection_stats = summarize_3d_detections(detections, config)
    valid_frame_ratio = detection_stats["frames_with_valid_points"] / float(max(1, detection_stats["frames_total"]))
    points_total = int(detection_stats["points_total"])
    valid_point_ratio = detection_stats["points_valid"] / float(points_total) if points_total > 0 else 0.0
    log(
        f"3D detections summary | frames={detection_stats['frames_total']} | "
        f"frames_with_valid_points={detection_stats['frames_with_valid_points']} ({valid_frame_ratio:.2%}) | "
        f"points_valid={detection_stats['points_valid']}/{points_total} ({valid_point_ratio:.2%})"
    )

    first_detection = None
    first_detection_frame = None
    for frame in sorted(detections.keys()):
        detection_list = detections.get(frame, [])
        valid_detections = [np.asarray(d, dtype=float) for d in detection_list if is_valid_point(d, config)]
        if valid_detections:
            first_detection = np.mean(valid_detections, axis=0)
            first_detection_frame = int(frame)
            break

    if first_detection is None:
        raise ValueError("No 3D detections available to initialize. Run saveDetections.py and saveTriangulations.py first.")
    if np.isnan(first_detection).any():
        raise ValueError("Initial detection is invalid (NaN). Check triangulations/detections.")
    log(
        f"Particle filter init | frame={first_detection_frame} | "
        f"initial_state=({first_detection[0]:.3f}, {first_detection[1]:.3f}, {first_detection[2]:.3f})"
    )

    def new_particle_filter(initial_state):
        return ParticleFilter(
            initial_state=np.asarray(initial_state, dtype=float),
            num_particles=int(config.num_particles),
            process_noise_std=float(config.process_noise_std),
            measurement_noise_std=float(config.measurement_noise_std),
            initial_state_std=float(config.initial_state_std),
        )

    particle_filter = new_particle_filter(first_detection)

    frames_with_detections = sorted(int(f) for f in detections.keys())
    frame_start = int(frames_with_detections[0])
    frame_end = int(frames_with_detections[-1])
    stats = {
        "frames_processed": 0,
        "frames_with_valid_measurement": 0,
        "frames_without_valid_measurement": 0,
        "frames_measurement_outlier_rejected": 0,
        "frames_updated_with_measurement": 0,
        "frames_prediction_only": 0,
        "frames_prediction_appended_after_outlier": 0,
        "frames_prediction_invalid": 0,
        "distance_measurement_to_prediction_sum": 0.0,
        "distance_measurement_to_prediction_max": 0.0,
        "distance_outlier_to_last_max": 0.0,
    }
    raw_rows = []
    last_position = None
    last_trajectory_frame = None
    last_measurement_update_frame = None
    log(f"Tracking frame range: {frame_start} -> {frame_end} ({frame_end - frame_start + 1} frames)")

    for frame in range(frame_start, frame_end + 1):
        stats["frames_processed"] += 1
        detection_list = detections.get(frame, [])
        valid_detections = [np.asarray(d, dtype=float) for d in detection_list if is_valid_point(d, config)]
        measurement_available = bool(valid_detections)
        selected_measurement = None
        dist_to_prediction = None
        outlier_rejected = False
        source_type = None
        estimated_state = None

        if valid_detections:
            stats["frames_with_valid_measurement"] += 1
            particle_filter.predict()
            particle_mean = particle_filter.estimate()
            selected_measurement = min(valid_detections, key=lambda d: np.linalg.norm(d - particle_mean))
            dist_to_prediction = float(np.linalg.norm(selected_measurement - particle_mean))
            stats["distance_measurement_to_prediction_sum"] += dist_to_prediction
            stats["distance_measurement_to_prediction_max"] = max(float(stats["distance_measurement_to_prediction_max"]), dist_to_prediction)

            frames_since_last = None if last_trajectory_frame is None else int(frame) - int(last_trajectory_frame)
            if last_position is not None and frames_since_last is not None and frames_since_last <= int(config.reacquire_after_gap_frames):
                distance_to_last = float(np.linalg.norm(last_position - selected_measurement))
                if distance_to_last > float(config.outlier_threshold):
                    outlier_rejected = True
                    stats["frames_measurement_outlier_rejected"] += 1
                    stats["distance_outlier_to_last_max"] = max(float(stats["distance_outlier_to_last_max"]), distance_to_last)
                    if TRACK_VERBOSE_FRAME_LOG:
                        log(
                            f"Frame {frame}: measurement rejected | distance_to_last={distance_to_last:.3f} "
                            f"> threshold={config.outlier_threshold:.3f}",
                            level="DEBUG",
                        )
                    if config.append_prediction_on_outlier:
                        frames_since_measurement = None if last_measurement_update_frame is None else int(frame) - int(last_measurement_update_frame)
                        if frames_since_measurement is not None and frames_since_measurement <= int(config.max_prediction_gap_frames):
                            estimated_state = particle_filter.estimate()
                            source_type = "prediction_after_outlier"
                        if estimated_state is not None and is_valid_point(estimated_state, config):
                            stats["frames_prediction_appended_after_outlier"] += 1
                        else:
                            estimated_state = None
                            stats["frames_prediction_invalid"] += 1
                    else:
                        source_type = "outlier_rejected"
                else:
                    weights = particle_filter.update_weights(selected_measurement)
                    particle_filter.resample(weights)
                    estimated_state = particle_filter.estimate()
                    source_type = "measurement_update"
                    stats["frames_updated_with_measurement"] += 1
            else:
                if last_position is not None and TRACK_VERBOSE_FRAME_LOG:
                    log(
                        f"Frame {frame}: reacquiring measurement after gap={frames_since_last} frames; "
                        f"skipping stale last-position outlier gate.",
                        level="DEBUG",
                    )
                particle_filter = new_particle_filter(selected_measurement)
                estimated_state = np.asarray(selected_measurement, dtype=float)
                source_type = "measurement_update"
                stats["frames_updated_with_measurement"] += 1
                last_measurement_update_frame = int(frame)
        else:
            stats["frames_without_valid_measurement"] += 1
            frames_since_measurement = None if last_measurement_update_frame is None else int(frame) - int(last_measurement_update_frame)
            if frames_since_measurement is not None and frames_since_measurement <= int(config.max_prediction_gap_frames):
                particle_filter.predict()
                estimated_state = particle_filter.estimate()
                source_type = "prediction_only"
            if estimated_state is not None and is_valid_point(estimated_state, config):
                stats["frames_prediction_only"] += 1
            else:
                estimated_state = None
                stats["frames_prediction_invalid"] += 1

        if estimated_state is not None:
            if not is_valid_point(estimated_state, config) and selected_measurement is not None and is_valid_point(selected_measurement, config):
                particle_filter = new_particle_filter(selected_measurement)
                estimated_state = np.asarray(selected_measurement, dtype=float)
                source_type = "measurement_update"
            if source_type == "measurement_update":
                last_measurement_update_frame = int(frame)
            if not is_valid_point(estimated_state, config):
                stats["frames_prediction_invalid"] += 1
                continue
            distance_to_previous = None if last_position is None else float(np.linalg.norm(np.asarray(estimated_state, dtype=float) - last_position))
            last_position = np.asarray(estimated_state, dtype=float)
            last_trajectory_frame = int(frame)
            raw_rows.append(
                {
                    "frame_idx": int(frame),
                    "x": float(estimated_state[0]),
                    "y": float(estimated_state[1]),
                    "z": float(estimated_state[2]),
                    "height_positive": max(0.0, float(estimated_state[2])),
                    "source_type": source_type,
                    "measurement_available": measurement_available,
                    "measurement_x": None if selected_measurement is None else float(selected_measurement[0]),
                    "measurement_y": None if selected_measurement is None else float(selected_measurement[1]),
                    "measurement_z": None if selected_measurement is None else float(selected_measurement[2]),
                    "measurement_to_prediction_distance": dist_to_prediction,
                    "outlier_rejected": outlier_rejected,
                    "distance_to_previous": distance_to_previous,
                    "raw_vs_smoothed_displacement": None,
                    "config_preset": config.preset,
                }
            )

        if (not TRACK_VERBOSE_FRAME_LOG) and stats["frames_processed"] % max(1, TRACK_LOG_EVERY_N_FRAMES) == 0:
            rate = len(raw_rows) / float(max(1, stats["frames_processed"]))
            log(f"Progress frame={frame} | processed={stats['frames_processed']}/{frame_end - frame_start + 1} | trajectory_points={len(raw_rows)} ({rate:.2%})")

    if len(raw_rows) < 3:
        raise ValueError("Too few valid trajectory points after filtering. Improve 2D detections and rerun saveTriangulations.py.")

    smoothed_rows, smoothing_stats = smooth_trajectory_rows(raw_rows, config)
    fps = resolve_video_fps()
    motion_stats = compute_motion_metrics(raw_rows, fps, config)
    avg_meas_dist = stats["distance_measurement_to_prediction_sum"] / float(max(1, stats["frames_updated_with_measurement"]))
    air_events, air_events_source = load_air_events()
    air_event_rows = compute_air_event_metrics(raw_rows, fps, config, air_events) if air_events else []

    diagnostics = {
        "frames_processed": int(stats["frames_processed"]),
        "trajectory_points": int(len(raw_rows)),
        "coverage_ratio": float(len(raw_rows) / float(max(1, stats["frames_processed"]))),
        "measurement_update_count": int(stats["frames_updated_with_measurement"]),
        "prediction_only_count": int(stats["frames_prediction_only"]),
        "outlier_rejection_count": int(stats["frames_measurement_outlier_rejected"]),
        "prediction_after_outlier_count": int(stats["frames_prediction_appended_after_outlier"]),
        "invalid_prediction_count": int(stats["frames_prediction_invalid"]),
        "max_distance_measurement_to_prediction": float(stats["distance_measurement_to_prediction_max"]),
        "avg_distance_measurement_to_prediction": float(avg_meas_dist),
        **motion_stats,
        **smoothing_stats,
    }
    if smoothing_stats["max_smoothing_displacement"] is not None and smoothing_stats["max_smoothing_displacement"] > 1.0:
        diagnostics["smoothing_warning"] = "smoothing moves at least one point by more than 1m; fusion should prefer raw timing"
    else:
        diagnostics["smoothing_warning"] = ""

    report = {
        "detections_file": detections_path,
        "source_name": source_name,
        "frame_range": [frame_start, frame_end],
        "fps": float(fps),
        "config": serialize_config(config),
        "input_detection_stats": detection_stats,
        "tracking_stats": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in stats.items()},
        "diagnostics": diagnostics,
        "first_detection_frame": int(first_detection_frame if first_detection_frame is not None else -1),
        "first_detection": point_list(first_detection),
        "air_events_source": air_events_source,
        "air_event_diagnostics": air_event_rows,
        "fusion_integration_contract": {
            "preferred_file": str(Path(output_dir) / "tracked_3d_trajectory.jsonl"),
            "key": "frame_idx",
            "point_fields": ["x", "y", "z"],
            "recommended_usage": "Use raw rows for timing-sensitive fusion; use smoothed rows only as helper/diagnostic.",
            "fallback": "If this file is missing or invalid, fusion_final.py should keep using computed stereo records.",
        },
    }

    log(
        f"Tracking summary | preset={config.preset} | trajectory_points={len(raw_rows)} | "
        f"measurement_updates={stats['frames_updated_with_measurement']} | prediction_only={stats['frames_prediction_only']} | "
        f"outlier_rejections={stats['frames_measurement_outlier_rejected']} | max_step={diagnostics['max_distance_to_previous']:.3f}m"
    )

    paths = output_paths(output_dir, config.preset)
    if write_outputs:
        write_csv(paths["raw_csv"], raw_rows)
        write_csv(paths["smoothed_csv"], smoothed_rows)
        write_csv(paths["csv"], raw_rows)
        if write_tracked_jsonl:
            write_jsonl(paths["jsonl"], raw_rows)
        if write_tracked_pkl:
            with open(paths["pkl"], "wb") as pf:
                pickle.dump(raw_rows, pf)
        if TRACK_WRITE_REPORT:
            with open(paths["report"], "w", encoding="utf-8") as rf:
                json.dump(report, rf, indent=2)
        if air_event_rows:
            write_csv(paths["air_events"], air_event_rows)
        log(f"Tracked 3D trajectory saved to: {paths['csv']}")
        log(f"Tracking report saved to: {paths['report']}")
        if not no_plot:
            plot_trajectory(raw_rows, smoothed_rows, source_name, output_dir, config.preset)

    return {
        "config": config,
        "raw_rows": raw_rows,
        "smoothed_rows": smoothed_rows,
        "report": report,
        "air_event_rows": air_event_rows,
        "paths": {k: str(v) for k, v in paths.items()},
    }


def rank_sweep_result(summary):
    score = 0.0
    score += 100.0 * float(summary.get("coverage_ratio", 0.0))
    score += 120.0 * float(summary.get("air_coverage_mean", 0.0))
    score -= 2.5 * float(summary.get("outlier_rejection_count", 0))
    score -= 8.0 * float(summary.get("gap_count", 0))
    score -= 0.2 * max(0.0, float(summary.get("max_speed_m_per_s", 0.0)) - 35.0)
    score -= 0.05 * max(0.0, float(summary.get("max_acceleration_m_per_s2", 0.0)) - 450.0)
    score -= 15.0 * int(summary.get("frames_z_above_reasonable_air_height", 0))
    score -= 10.0 * int(summary.get("frames_z_below_zero", 0))
    score -= 5.0 * float(summary.get("max_gap_frames", 0))
    return float(score)


def run_sweep(output_dir, no_plot=True):
    log("Running lightweight tracking parameter sweep")
    rows = []
    detailed_results = {}
    for preset_name in ("strict", "balanced", "air_sensitive", "smooth", "high_process_low_measurement", "high_threshold_air", "low_smoothing_air"):
        result = track_ball_pf_3D(PRESETS[preset_name], output_dir=output_dir, write_outputs=False, no_plot=True)
        report = result["report"]
        diag = report["diagnostics"]
        air_rows = result["air_event_rows"]
        air_coverage_values = [float(r["coverage_ratio"]) for r in air_rows]
        first_air = air_rows[0] if air_rows else {}
        second_air = air_rows[1] if len(air_rows) > 1 else {}
        row = {
            "preset": preset_name,
            "outlier_threshold": PRESETS[preset_name].outlier_threshold,
            "process_noise_std": PRESETS[preset_name].process_noise_std,
            "measurement_noise_std": PRESETS[preset_name].measurement_noise_std,
            "smoothing_factor": PRESETS[preset_name].smoothing_factor,
            "window_size": PRESETS[preset_name].window_size,
            "trajectory_points": diag["trajectory_points"],
            "coverage_ratio": diag["coverage_ratio"],
            "measurement_update_count": diag["measurement_update_count"],
            "prediction_only_count": diag["prediction_only_count"],
            "outlier_rejection_count": diag["outlier_rejection_count"],
            "prediction_after_outlier_count": diag["prediction_after_outlier_count"],
            "max_speed_m_per_s": diag["max_speed_m_per_s"],
            "median_speed_m_per_s": diag["median_speed_m_per_s"],
            "max_acceleration_m_per_s2": diag["max_acceleration_m_per_s2"],
            "z_min": diag["z_min"],
            "z_max": diag["z_max"],
            "gap_count": diag["gap_count"],
            "max_gap_frames": diag["max_gap_frames"],
            "max_smoothing_displacement": diag["max_smoothing_displacement"],
            "median_smoothing_displacement": diag["median_smoothing_displacement"],
            "air_coverage_mean": float(np.mean(air_coverage_values)) if air_coverage_values else 0.0,
            "first_air_coverage_ratio": first_air.get("coverage_ratio"),
            "first_air_max_speed_m_per_s": first_air.get("max_speed_m_per_s"),
            "first_air_max_step_m": first_air.get("max_step_m"),
            "second_air_coverage_ratio": second_air.get("coverage_ratio"),
            "second_air_max_speed_m_per_s": second_air.get("max_speed_m_per_s"),
            "second_air_max_step_m": second_air.get("max_step_m"),
        }
        row["rank_score"] = rank_sweep_result(row)
        rows.append(row)
        detailed_results[preset_name] = result

    rows.sort(key=lambda r: float(r["rank_score"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    paths = output_paths(output_dir, "sweep")
    write_csv(paths["sweep"], rows)
    log(f"Sweep results saved to: {paths['sweep']}")
    best = rows[0]["preset"] if rows else "balanced"
    log(f"Recommended preset from sweep: {best}")

    # Save the winning preset as the canonical trajectory contract for fusion.
    best_result = track_ball_pf_3D(PRESETS[best], output_dir=output_dir, write_outputs=True, no_plot=no_plot)
    return rows, best_result


def build_config_from_args(args):
    if args.preset not in PRESETS:
        raise ValueError(f"Unknown preset {args.preset!r}. Available: {', '.join(sorted(PRESETS))}")
    config = PRESETS[args.preset]
    updates = {}
    for arg_name, config_name in (
        ("outlier_threshold", "outlier_threshold"),
        ("smoothing_factor", "smoothing_factor"),
        ("window_size", "window_size"),
        ("process_noise_std", "process_noise_std"),
        ("measurement_noise_std", "measurement_noise_std"),
        ("num_particles", "num_particles"),
        ("reacquire_after_gap_frames", "reacquire_after_gap_frames"),
        ("max_prediction_gap_frames", "max_prediction_gap_frames"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            updates[config_name] = value
    if args.append_prediction_on_outlier is not None:
        updates["append_prediction_on_outlier"] = bool(args.append_prediction_on_outlier)
    if updates:
        config = replace(config, **updates)
    return config


def parse_args():
    parser = argparse.ArgumentParser(description="Track futsal ball 3D detections with configurable particle-filter presets.")
    parser.add_argument("--preset", default="balanced", choices=sorted(PRESETS.keys()))
    parser.add_argument("--outlier-threshold", type=float, default=None)
    parser.add_argument("--smoothing-factor", type=float, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--process-noise-std", type=float, default=None)
    parser.add_argument("--measurement-noise-std", type=float, default=None)
    parser.add_argument("--num-particles", type=int, default=None)
    parser.add_argument("--reacquire-after-gap-frames", type=int, default=None)
    parser.add_argument("--max-prediction-gap-frames", type=int, default=None)
    parser.add_argument("--append-prediction-on-outlier", dest="append_prediction_on_outlier", action="store_true", default=None)
    parser.add_argument("--no-append-prediction-on-outlier", dest="append_prediction_on_outlier", action="store_false")
    parser.add_argument("--no-plot", action="store_true", help="Skip PNG plot generation.")
    parser.add_argument("--write-tracked-pkl", action="store_true", default=True)
    parser.add_argument("--no-write-tracked-pkl", dest="write_tracked_pkl", action="store_false")
    parser.add_argument("--write-tracked-jsonl", action="store_true", default=True)
    parser.add_argument("--no-write-tracked-jsonl", dest="write_tracked_jsonl", action="store_false")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--output-dir", default=PATH_3D_DETECTIONS_04)  # noqa: F405
    return parser.parse_args()


def main():
    args = parse_args()
    if args.sweep:
        run_sweep(args.output_dir, no_plot=args.no_plot)
        return
    config = build_config_from_args(args)
    track_ball_pf_3D(
        config=config,
        output_dir=args.output_dir,
        write_outputs=True,
        write_tracked_pkl=args.write_tracked_pkl,
        write_tracked_jsonl=args.write_tracked_jsonl,
        no_plot=args.no_plot,
    )


if __name__ == "__main__":
    main()
