import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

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
from utils.utils import load_pickle, take_info_camera

COURT_X_RANGE = (0.0, 45.0)
COURT_Y_RANGE = (0.0, 25.5)
PLOT_Z_RANGE = (0.0, 6.0)
TRAIL_LENGTH_2D = 150
TRAIL_LENGTH_3D = 150
DISPLAY_MAX_WIDTH = 1280


def to_legacy_data_path(path_value):
    normalized = path_value.replace("\\", "/")
    normalized = normalized.replace("/src/data/", "/data/")
    return os.path.normpath(normalized)


def candidate_detection_dirs():
    return [
        PATH_DETECTIONS_04,
        PATH_DETECTIONS_WINDOW_04,
        to_legacy_data_path(PATH_DETECTIONS_04),
        to_legacy_data_path(PATH_DETECTIONS_WINDOW_04),
    ]


def candidate_3d_dirs():
    return [PATH_3D_DETECTIONS_04, to_legacy_data_path(PATH_3D_DETECTIONS_04)]


def candidate_camera_json_paths():
    return [PATH_CAMERA_POS, to_legacy_data_path(PATH_CAMERA_POS)]


def parse_point_2d(value):
    if value is None or not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def normalize_frame_dict(frame_dict):
    out = {}
    if not isinstance(frame_dict, dict):
        return out
    for k, v in frame_dict.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        out[idx] = parse_point_2d(v)
    return out


def detection_file_matches_camera(file_path, camera_number):
    try:
        with open(file_path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return False

    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        cam_num = payload.get("camera_number")
        if cam_num is None:
            return True
        try:
            return int(cam_num) == int(camera_number)
        except (TypeError, ValueError):
            return False

    if isinstance(payload, dict) and str(camera_number) in payload:
        return True
    return False


def find_latest_detection_file(camera_number):
    pattern = f"detections_cam{camera_number}_*_full.pkl"
    candidates = []
    for d in candidate_detection_dirs():
        if not os.path.isdir(d):
            continue
        candidates.extend(glob.glob(os.path.join(d, pattern)))
        legacy = os.path.join(d, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)

    if not candidates:
        return None

    candidates = sorted(candidates, key=os.path.getmtime, reverse=True)
    for candidate in candidates:
        if detection_file_matches_camera(candidate, camera_number):
            return candidate
    return None


def find_latest_3d_file():
    candidates = []
    for d in candidate_3d_dirs():
        if not os.path.isdir(d):
            continue
        preferred = os.path.join(d, "points_3d_full_video.pkl")
        if os.path.exists(preferred):
            return preferred
        candidates.extend(glob.glob(os.path.join(d, "points_3d_full_*.pkl")))
        candidates.extend(glob.glob(os.path.join(d, "points_3d_action*.pkl")))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def load_field_corners():
    for p in candidate_camera_json_paths():
        if not os.path.exists(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            corners = data.get("field_corners", [])
            if corners:
                return np.asarray(corners, dtype=float)
        except Exception:
            continue
    return None


def load_calibrated_camera_poses():
    camera_points = {}
    camera_dirs = {}
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    for cam_id in VALID_CAMERA_NUMBERS:
        info, _ = take_info_camera(cam_id, camera_infos)
        if info is None:
            continue
        extrinsic = getattr(info, "extrinsic_matrix", None)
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


def infer_plot_z_sign(camera_points):
    if not camera_points:
        return 1.0
    z_values = [float(p[2]) for p in camera_points.values()]
    return -1.0 if float(np.median(z_values)) < 0.0 else 1.0


def resolve_video_path(detection_payload, camera_number):
    video_path = detection_payload.get("video_path", "")
    if isinstance(video_path, str) and os.path.exists(video_path):
        return video_path

    candidates = [f"cam_{camera_number}.mp4", f"out{camera_number}.mp4", f"{camera_number}.mp4"]
    dirs = [
        PATH_VIDEOS,
        os.path.dirname(PATH_VIDEOS),
        os.path.join(parent_path, "data", "videos"),
        os.path.join(parent_path, "data", "videos", "video"),
        os.path.join(parent_path, "data", "videos", "calibration"),
    ]
    for d in dirs:
        if not d:
            continue
        for filename in candidates:
            p = os.path.join(d, filename)
            if os.path.exists(p):
                return p
    return None


def extract_detections(payload, camera_number):
    # New full-video format
    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        detections = normalize_frame_dict(payload["detections"])
        frame_range = payload.get("frame_range", None)
        if isinstance(frame_range, (list, tuple)) and len(frame_range) == 2:
            try:
                return detections, int(frame_range[0]), int(frame_range[1])
            except (TypeError, ValueError):
                pass
        if detections:
            keys = sorted(detections.keys())
            return detections, keys[0], keys[-1]
        return detections, 0, 0

    # Legacy nested format: {"1": {"1": {...}}, "2": ...}
    merged = {}
    if isinstance(payload, dict):
        cam_blob = payload.get(str(camera_number), {})
        if isinstance(cam_blob, dict):
            for maybe_action_dict in cam_blob.values():
                if isinstance(maybe_action_dict, dict):
                    merged.update(maybe_action_dict)
    detections = normalize_frame_dict(merged)
    if detections:
        keys = sorted(detections.keys())
        return detections, keys[0], keys[-1]
    return {}, 0, 0


def load_points3d_by_frame(points3d_payload):
    points_by_frame = {}
    if not isinstance(points3d_payload, dict):
        return points_by_frame
    for k, v in points3d_payload.items():
        try:
            frame_idx = int(k)
        except (TypeError, ValueError):
            continue
        points_by_frame[frame_idx] = v
    return points_by_frame


def first_valid_3d_point(value):
    if isinstance(value, (list, tuple)) and len(value) > 0:
        # Stored as list of points per frame
        if isinstance(value[0], (list, tuple, np.ndarray)):
            for item in value:
                p = np.asarray(item, dtype=float).reshape(-1)
                if p.size >= 3 and np.all(np.isfinite(p[:3])):
                    return p[:3]
        # Stored directly as [x,y,z]
        p = np.asarray(value, dtype=float).reshape(-1)
        if p.size >= 3 and np.all(np.isfinite(p[:3])):
            return p[:3]
    return None


def resize_for_display(frame_bgr):
    h, w = frame_bgr.shape[:2]
    if w <= DISPLAY_MAX_WIDTH:
        return frame_bgr
    scale = float(DISPLAY_MAX_WIDTH) / float(w)
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_AREA)


def prepare_data(camera_number):
    detection_file = find_latest_detection_file(camera_number)
    if detection_file is None:
        raise FileNotFoundError(
            f"No detection file found for camera {camera_number}. Run saveDetections.py first."
        )

    points3d_file = find_latest_3d_file()
    if points3d_file is None:
        raise FileNotFoundError("No 3D detections file found. Run saveTriangulations.py first.")

    with open(detection_file, "rb") as f:
        detection_payload = pickle.load(f)
    with open(points3d_file, "rb") as f:
        points3d_payload = pickle.load(f)

    video_path = resolve_video_path(detection_payload, camera_number)
    if video_path is None:
        raise FileNotFoundError(f"Video not found for camera {camera_number}.")

    detections_2d, frame_start, frame_end = extract_detections(detection_payload, camera_number)
    points3d_by_frame = load_points3d_by_frame(points3d_payload)
    if frame_end < frame_start:
        frame_start, frame_end = 0, 0

    return {
        "video_path": video_path,
        "detections_2d": detections_2d,
        "points3d_by_frame": points3d_by_frame,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "detection_file": detection_file,
        "points3d_file": points3d_file,
    }


def build_axes(layout_mode):
    if layout_mode == "overlay":
        fig = plt.figure(figsize=(16, 9), constrained_layout=False)
        ax_video = fig.add_axes([0.02, 0.03, 0.96, 0.94])
        ax_map = fig.add_axes([0.64, 0.58, 0.33, 0.34], facecolor=(0.08, 0.08, 0.08, 0.80))
        ax_3d = fig.add_axes([0.64, 0.15, 0.33, 0.34], projection="3d", facecolor=(0.08, 0.08, 0.08, 0.80))
        status_text = fig.text(
            0.03,
            0.95,
            "",
            fontsize=10,
            color="white",
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", boxstyle="round,pad=0.25"),
        )
    else:
        fig = plt.figure(figsize=(16, 9), constrained_layout=True)
        grid = fig.add_gridspec(nrows=2, ncols=2, height_ratios=[1.8, 1.0], hspace=0.28, wspace=0.20)
        ax_video = fig.add_subplot(grid[0, :])
        ax_map = fig.add_subplot(grid[1, 0])
        ax_3d = fig.add_subplot(grid[1, 1], projection="3d")
        status_text = fig.text(0.02, 0.02, "", fontsize=10)
    return fig, ax_video, ax_map, ax_3d, status_text


def main(camera_number, layout_mode):
    data = prepare_data(camera_number)
    if camera_number != 1:
        print("[WARN] 3D frames are on camera 1 timeline. Using camera != 1 can look desynchronized.")

    cap = cv2.VideoCapture(data["video_path"])
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {data['video_path']}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 25.0

    start = max(0, int(data["frame_start"]))
    end = min(total_frames - 1, int(data["frame_end"]))
    if end < start:
        start, end = 0, max(0, total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    field_corners = load_field_corners()
    camera_points, camera_dirs = load_calibrated_camera_poses()
    z_sign = infer_plot_z_sign(camera_points)

    fig, ax_video, ax_map, ax_3d, status_text = build_axes(layout_mode)

    ax_video.axis("off")
    if layout_mode == "overlay":
        ax_video.set_title("Camera Video + Overlayed 2D/3D", color="white")
    else:
        ax_video.set_title("Video + 2D Detection")
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    im_artist = ax_video.imshow(blank)

    ax_map.set_title("Court 2D Map (X-Y)", color="white" if layout_mode == "overlay" else "black")
    ax_map.set_xlim(COURT_X_RANGE)
    ax_map.set_ylim(COURT_Y_RANGE)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.grid(alpha=0.35)
    if layout_mode == "overlay":
        ax_map.tick_params(colors="white")
        ax_map.xaxis.label.set_color("white")
        ax_map.yaxis.label.set_color("white")
    if field_corners is not None:
        ax_map.scatter(field_corners[:, 0], field_corners[:, 1], c="red", s=14, label="Field")
    line_2d, = ax_map.plot([], [], color="dodgerblue", lw=2.0, label="Ball Path")
    dot_2d = ax_map.scatter([], [], c="cyan", s=45, label="Ball")
    ax_map.legend(loc="upper right")

    ax_3d.set_title("Ball 3D Trajectory", color="white" if layout_mode == "overlay" else "black")
    ax_3d.set_xlim(COURT_X_RANGE)
    ax_3d.set_ylim(COURT_Y_RANGE)
    ax_3d.set_zlim(PLOT_Z_RANGE)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    if layout_mode == "overlay":
        ax_3d.tick_params(colors="white")
        ax_3d.xaxis.label.set_color("white")
        ax_3d.yaxis.label.set_color("white")
        ax_3d.zaxis.label.set_color("white")
    if field_corners is not None:
        ax_3d.scatter(field_corners[:, 0], field_corners[:, 1], field_corners[:, 2], c="red", s=10, label="Field")

    if camera_points:
        color_map = {"1": "darkgreen", "2": "orange"}
        for cam_id in sorted(camera_points.keys()):
            p = np.asarray(camera_points[cam_id], dtype=float).copy()
            p[2] = max(0.0, z_sign * p[2])
            color = color_map.get(cam_id, "black")
            ax_3d.scatter([p[0]], [p[1]], [p[2]], marker="^", c=color, s=90, label=f"Camera {cam_id}")
            ax_3d.text(p[0], p[1], p[2] + 0.1, f"Cam{cam_id}", color=color)

            d = np.asarray(camera_dirs.get(cam_id, [0.0, 0.0, 0.0]), dtype=float).copy()
            d[2] = z_sign * d[2]
            norm = np.linalg.norm(d)
            if norm > 0:
                d /= norm
                ax_3d.quiver(p[0], p[1], p[2], d[0], d[1], d[2], length=3.0, normalize=True, color=color)

    line_3d, = ax_3d.plot([], [], [], color="blue", lw=2.0, label="Ball Path")
    dot_3d = ax_3d.scatter([], [], [], c="cyan", s=45, label="Ball")
    ax_3d.legend(loc="upper left")

    trail_x, trail_y, trail_z = [], [], []
    frame_ref = {"idx": start}

    def update(_):
        frame_idx = frame_ref["idx"]
        if frame_idx > end:
            anim.event_source.stop()
            cap.release()
            return im_artist, line_2d, dot_2d, line_3d, dot_3d, status_text

        ok, frame_bgr = cap.read()
        if not ok:
            anim.event_source.stop()
            cap.release()
            return im_artist, line_2d, dot_2d, line_3d, dot_3d, status_text

        point_2d = data["detections_2d"].get(frame_idx)
        frame_vis = frame_bgr.copy()
        if point_2d is not None:
            u, v = int(point_2d[0]), int(point_2d[1])
            cv2.circle(frame_vis, (u, v), 6, (0, 255, 255), -1)
            cv2.putText(frame_vis, "ball", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        frame_vis = resize_for_display(frame_vis)
        frame_rgb = cv2.cvtColor(frame_vis, cv2.COLOR_BGR2RGB)
        im_artist.set_data(frame_rgb)
        ax_video.set_title(f"Camera {camera_number} | Frame {frame_idx}")

        p3d_raw = first_valid_3d_point(data["points3d_by_frame"].get(frame_idx, []))
        if p3d_raw is not None:
            x = float(p3d_raw[0])
            y = float(p3d_raw[1])
            z = max(0.0, z_sign * float(p3d_raw[2]))
            trail_x.append(x)
            trail_y.append(y)
            trail_z.append(z)

        trail_x_2d = trail_x[-TRAIL_LENGTH_2D:]
        trail_y_2d = trail_y[-TRAIL_LENGTH_2D:]
        trail_x_3d = trail_x[-TRAIL_LENGTH_3D:]
        trail_y_3d = trail_y[-TRAIL_LENGTH_3D:]
        trail_z_3d = trail_z[-TRAIL_LENGTH_3D:]

        line_2d.set_data(trail_x_2d, trail_y_2d)
        line_3d.set_data(trail_x_3d, trail_y_3d)
        line_3d.set_3d_properties(trail_z_3d)

        if trail_x_3d:
            dot_2d.set_offsets(np.array([[trail_x_3d[-1], trail_y_3d[-1]]], dtype=float))
            dot_3d._offsets3d = ([trail_x_3d[-1]], [trail_y_3d[-1]], [trail_z_3d[-1]])
            status_text.set_text(
                f"Frame {frame_idx} | X={trail_x_3d[-1]:.2f}  Y={trail_y_3d[-1]:.2f}  Z={trail_z_3d[-1]:.2f}"
            )
        else:
            dot_2d.set_offsets(np.empty((0, 2)))
            dot_3d._offsets3d = ([], [], [])
            status_text.set_text(f"Frame {frame_idx} | No valid 3D point")

        frame_ref["idx"] += 1
        return im_artist, line_2d, dot_2d, line_3d, dot_3d, status_text

    interval_ms = int(max(10, round(1000.0 / fps)))
    anim = FuncAnimation(fig, update, interval=interval_ms, blit=False, cache_frame_data=False)
    title = (
        f"Ball Viewer | detections={os.path.basename(data['detection_file'])} | "
        f"3d={os.path.basename(data['points3d_file'])}"
    )
    if layout_mode == "overlay":
        fig.text(
            0.5,
            0.985,
            title,
            ha="center",
            va="top",
            fontsize=11,
            color="white",
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", boxstyle="round,pad=0.25"),
        )
    else:
        fig.suptitle(title, fontsize=12)
    plt.show()
    cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Synchronized viewer: video + 2D court map + 3D trajectory."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=2,
        choices=VALID_CAMERA_NUMBERS,
        help="Camera video to display. Use camera 1 for exact 3D-frame sync.",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="overlay",
        choices=["overlay", "split"],
        help="overlay: draw 2D/3D panels on top of video, split: separate dashboard panels.",
    )
    args = parser.parse_args()
    main(args.camera, args.layout)
