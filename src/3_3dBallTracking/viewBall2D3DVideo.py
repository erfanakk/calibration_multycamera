#viewBall2D3Dvideo.py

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
from tqdm import tqdm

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
PENALTY_AREA_DEPTH = 7.0
PENALTY_AREA_Y_RANGE = (7.0, 18.5)
CENTER_CIRCLE_RADIUS = 3.0

USE_FIXED_PLOT_Z_RANGE = False
APPLY_PLOT_Z_SIGN = False
CLAMP_PLOT_Z_TO_GROUND = True

TRAIL_LENGTH_2D = 150
TRAIL_LENGTH_3D = 150
DISPLAY_MAX_WIDTH = 1280
VIDEO_TRAIL_LENGTH = 60
MAX_FRAME_SHIFT_TO_3D = 400
DETECTIONS_STORED_AS_UNDISTORTED = True

SHOW_COURT_HOMOGRAPHY_VIEW = True
# Keep this False when the map axis itself is flipped (Y max->min).
COURT_VIEW_Y_FLIP = False
COURT_H_TRAIL_LENGTH = 150

# Coordinate-convention display fix:
# Video/court image coordinates have Y increasing downward.
# Flipping plot Y axis aligns world visualization with video orientation.
FLIP_COURT_Y_AXIS = True
FLIP_COURT_X_AXIS = False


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


def load_homography_info_list():
    candidates = [PATH_HOMOGRAPHY_MATRIX, to_legacy_data_path(PATH_HOMOGRAPHY_MATRIX)]
    for p in candidates:
        if not os.path.exists(p):
            continue
        try:
            with open(p, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, list):
                return payload
        except Exception:
            continue
    return []


def get_homography_matrix(homography_infos, camera_src, camera_dst):
    for info in homography_infos:
        src = getattr(info, "camera_number_1", None)
        dst = getattr(info, "camera_number_2", None)
        if src == camera_src and dst == camera_dst:
            return getattr(info, "homography", None)
    return None


def find_court_reference_image():
    candidates = [
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.png"),
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.jpeg"),
        os.path.join(PATH_FRAME_DISTORTED, "0.png"),
        os.path.join(PATH_FRAME_DISTORTED, "0.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, "0.jpeg"),
        PATH_COURT,
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def project_point_to_court_pixel(point_xy, homography):
    if point_xy is None or homography is None:
        return None
    try:
        pt = np.array([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, np.asarray(homography, dtype=np.float64)).reshape(-1, 2)[0]
        if np.all(np.isfinite(projected)):
            return float(projected[0]), float(projected[1])
    except Exception:
        pass
    return None


def court_pixel_to_metric_xy(court_pixel_xy, court_shape):
    if court_pixel_xy is None or court_shape is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None

    px = min(max(float(court_pixel_xy[0]), 0.0), float(w - 1))
    py = min(max(float(court_pixel_xy[1]), 0.0), float(h - 1))

    x_min, x_max = COURT_X_RANGE
    y_min, y_max = COURT_Y_RANGE
    x_norm = px / float(w - 1)
    y_norm = py / float(h - 1)
    if COURT_VIEW_Y_FLIP:
        y_norm = 1.0 - y_norm

    x_m = x_min + x_norm * (x_max - x_min)
    y_m = y_min + y_norm * (y_max - y_min)
    return float(x_m), float(y_m)


def parse_point_2d(value):
    if value is None or not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def load_fusion_map_rows(jsonl_path):
    rows = {}
    if not jsonl_path or not os.path.exists(jsonl_path):
        return rows
    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                    idx = int(row.get("frame_idx"))
                except Exception:
                    continue
                rows[idx] = row
    except Exception:
        return {}
    return rows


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
        preferred = os.path.join(d, "points_3d_full_video_smoothed.pkl")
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


def load_camera_calibration_info(camera_number):
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    info, _ = take_info_camera(camera_number, camera_infos)
    return info


def triangulation_point_to_video_pixel(point_xy, camera_info):
    """
    Convert stored triangulation-space 2D point (undistorted pixel under newcameramtx)
    back to distorted video pixel coordinates for on-video annotation.
    """
    if point_xy is None:
        return None
    if not DETECTIONS_STORED_AS_UNDISTORTED or camera_info is None:
        return float(point_xy[0]), float(point_xy[1])

    try:
        u, v = float(point_xy[0]), float(point_xy[1])
        k_new = np.asarray(camera_info.newcameramtx, dtype=np.float64)
        k = np.asarray(camera_info.mtx, dtype=np.float64)
        dist = np.asarray(camera_info.dist, dtype=np.float64)
        if k_new.shape != (3, 3) or k.shape != (3, 3):
            return u, v

        x_n = (u - k_new[0, 2]) / k_new[0, 0]
        y_n = (v - k_new[1, 2]) / k_new[1, 1]
        point_camera = np.array([[x_n, y_n, 1.0]], dtype=np.float32)
        projected, _ = cv2.projectPoints(
            point_camera,
            np.zeros((3, 1), dtype=np.float32),
            np.zeros((3, 1), dtype=np.float32),
            k,
            dist,
        )
        px, py = projected.reshape(-1, 2)[0]
        if np.isfinite(px) and np.isfinite(py):
            return float(px), float(py)
    except Exception:
        pass
    return float(point_xy[0]), float(point_xy[1])


def infer_plot_z_sign(camera_points):
    if not camera_points:
        return 1.0
    z_values = [float(p[2]) for p in camera_points.values()]
    return -1.0 if float(np.median(z_values)) < 0.0 else 1.0


def transform_z_for_plot(z_value, z_sign):
    z = float(z_value)
    if APPLY_PLOT_Z_SIGN:
        z *= float(z_sign)
    if CLAMP_PLOT_Z_TO_GROUND:
        z = max(0.0, z)
    return z


def infer_plot_z_range(points3d_by_frame, z_sign):
    zs = []
    for frame_points in points3d_by_frame.values():
        point = first_valid_3d_point(frame_points)
        if point is None:
            continue
        z = transform_z_for_plot(point[2], z_sign)
        if np.isfinite(z):
            zs.append(float(z))

    if not zs:
        return PLOT_Z_RANGE

    zmin = float(min(zs))
    zmax = float(max(zs))
    pad = max(0.5, 0.1 * (zmax - zmin)) if zmax > zmin else 0.5
    return (zmin - pad, zmax + pad)


def resolve_video_path(detection_payload, camera_number):
    video_path = detection_payload.get("video_path", "")
    if isinstance(video_path, str) and os.path.exists(video_path):
        return video_path

    candidates = [
        f"cam_{camera_number}.mp4",
        f"cam{camera_number}.mp4",
        f"out{camera_number}.mp4",
        f"{camera_number}.mp4",
    ]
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
        if isinstance(value[0], (list, tuple, np.ndarray)):
            for item in value:
                p = np.asarray(item, dtype=float).reshape(-1)
                if p.size >= 3 and np.all(np.isfinite(p[:3])):
                    return p[:3]
        p = np.asarray(value, dtype=float).reshape(-1)
        if p.size >= 3 and np.all(np.isfinite(p[:3])):
            return p[:3]
    return None


def has_valid_3d_point(value):
    return first_valid_3d_point(value) is not None


def estimate_frame_shift_to_3d(detections_2d, points3d_by_frame, max_shift=MAX_FRAME_SHIFT_TO_3D):
    detection_frames = {int(f) for f, p in detections_2d.items() if p is not None}
    points3d_frames = {int(f) for f, v in points3d_by_frame.items() if has_valid_3d_point(v)}

    if not detection_frames or not points3d_frames:
        return 0, 0

    best_shift = 0
    best_score = (-1, 0)  # overlap, -abs(shift)
    for shift in range(-int(max_shift), int(max_shift) + 1):
        shifted = {frame + shift for frame in detection_frames}
        overlap = len(shifted.intersection(points3d_frames))
        score = (overlap, -abs(shift))
        if score > best_score:
            best_score = score
            best_shift = shift

    return best_shift, best_score[0]


def infer_z_sign_from_points3d(points3d_by_frame):
    z_values = []
    for frame_points in points3d_by_frame.values():
        point = first_valid_3d_point(frame_points)
        if point is None:
            continue
        z = float(point[2])
        if np.isfinite(z):
            z_values.append(z)
    if not z_values:
        return None
    return 1.0 if float(np.median(z_values)) >= 0.0 else -1.0


def resize_for_display(frame_bgr):
    h, w = frame_bgr.shape[:2]
    if w <= DISPLAY_MAX_WIDTH:
        return frame_bgr
    scale = float(DISPLAY_MAX_WIDTH) / float(w)
    new_size = (int(round(w * scale)), int(round(h * scale)))
    return cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_AREA)


def point_inside_image(pt_xy, width, height):
    if pt_xy is None:
        return False
    x, y = int(round(float(pt_xy[0]))), int(round(float(pt_xy[1])))
    return 0 <= x < int(width) and 0 <= y < int(height)


def metric_xy_to_court_pixel(metric_xy, court_shape):
    if metric_xy is None or court_shape is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None

    x_min, x_max = COURT_X_RANGE
    y_min, y_max = COURT_Y_RANGE
    dx = float(x_max - x_min)
    dy = float(y_max - y_min)
    if abs(dx) < 1e-9 or abs(dy) < 1e-9:
        return None

    x = float(metric_xy[0])
    y = float(metric_xy[1])
    x_norm = (x - float(x_min)) / dx
    y_norm = (y - float(y_min)) / dy
    if COURT_VIEW_Y_FLIP:
        y_norm = 1.0 - y_norm

    px = float(np.clip(x_norm, 0.0, 1.0) * float(w - 1))
    py = float(np.clip(y_norm, 0.0, 1.0) * float(h - 1))
    return px, py


def draw_ball_with_trail_on_frame(frame_bgr, point_xy, trail_points, trail_len):
    h, w = frame_bgr.shape[:2]
    if point_xy is not None and point_inside_image(point_xy, w, h):
        u, v = int(round(float(point_xy[0]))), int(round(float(point_xy[1])))
        trail_points.append((u, v))
    trail_points[:] = trail_points[-int(max(1, trail_len)) :]

    if len(trail_points) >= 2:
        pts = np.asarray(trail_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame_bgr, [pts], isClosed=False, color=(255, 170, 0), thickness=2, lineType=cv2.LINE_AA)

    if point_xy is not None and point_inside_image(point_xy, w, h):
        u, v = int(round(float(point_xy[0]))), int(round(float(point_xy[1])))
        cv2.circle(frame_bgr, (u, v), 7, (0, 255, 255), -1)
        cv2.putText(frame_bgr, "ball", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)


def draw_ball_with_trail_on_court(court_bgr, point_xy, trail_points, trail_len):
    h, w = court_bgr.shape[:2]
    if point_xy is not None and point_inside_image(point_xy, w, h):
        px, py = int(round(float(point_xy[0]))), int(round(float(point_xy[1])))
        trail_points.append((px, py))
    trail_points[:] = trail_points[-int(max(1, trail_len)) :]

    if len(trail_points) >= 2:
        pts = np.asarray(trail_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(court_bgr, [pts], isClosed=False, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    if point_xy is not None and point_inside_image(point_xy, w, h):
        px, py = int(round(float(point_xy[0]))), int(round(float(point_xy[1])))
        cv2.circle(court_bgr, (px, py), 8, (0, 255, 255), -1)


def smooth_court_point(prev_point_xy, current_point_xy, alpha, max_step_px):
    if current_point_xy is None:
        return None, False
    if prev_point_xy is None:
        return (float(current_point_xy[0]), float(current_point_xy[1])), False

    prev_x, prev_y = float(prev_point_xy[0]), float(prev_point_xy[1])
    cur_x, cur_y = float(current_point_xy[0]), float(current_point_xy[1])
    dx = cur_x - prev_x
    dy = cur_y - prev_y
    dist = float(np.hypot(dx, dy))

    clamped = False
    max_step_px = float(max_step_px)
    if max_step_px > 0.0 and dist > max_step_px and dist > 1e-9:
        scale = max_step_px / dist
        cur_x = prev_x + dx * scale
        cur_y = prev_y + dy * scale
        clamped = True

    alpha = float(np.clip(alpha, 0.0, 1.0))
    if 0.0 < alpha < 1.0:
        out_x = prev_x * (1.0 - alpha) + cur_x * alpha
        out_y = prev_y * (1.0 - alpha) + cur_y * alpha
    else:
        out_x, out_y = cur_x, cur_y
    return (float(out_x), float(out_y)), clamped


def fit_size_preserve_aspect(src_w, src_h, max_w, max_h):
    if src_w <= 0 or src_h <= 0 or max_w <= 0 or max_h <= 0:
        return max(1, int(max_w)), max(1, int(max_h))
    scale = min(float(max_w) / float(src_w), float(max_h) / float(src_h))
    out_w = max(1, int(round(float(src_w) * scale)))
    out_h = max(1, int(round(float(src_h) * scale)))
    return out_w, out_h


def paste_centered(canvas, image):
    ch, cw = canvas.shape[:2]
    ih, iw = image.shape[:2]
    x0 = max(0, (cw - iw) // 2)
    y0 = max(0, (ch - ih) // 2)
    x1 = min(cw, x0 + iw)
    y1 = min(ch, y0 + ih)
    if x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1] = image[: y1 - y0, : x1 - x0]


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


def draw_court_2d(ax_map, layout_mode, field_corners=None):
    line_color = "white" if layout_mode == "overlay" else "black"
    marker_color = "tomato"
    line_width = 1.4
    line_alpha = 0.95

    x_min, x_max = COURT_X_RANGE
    y_min, y_max = COURT_Y_RANGE
    mid_x = 0.5 * (x_min + x_max)
    mid_y = 0.5 * (y_min + y_max)

    # Outer boundary.
    ax_map.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color=line_color,
        lw=line_width,
        alpha=line_alpha,
        label="Court Lines",
    )

    # Halfway line.
    ax_map.plot([mid_x, mid_x], [y_min, y_max], color=line_color, lw=line_width, alpha=line_alpha)

    # Center circle.
    theta = np.linspace(0.0, 2.0 * np.pi, 180)
    ax_map.plot(
        mid_x + CENTER_CIRCLE_RADIUS * np.cos(theta),
        mid_y + CENTER_CIRCLE_RADIUS * np.sin(theta),
        color=line_color,
        lw=line_width,
        alpha=line_alpha,
    )

    # Penalty areas.
    pa_y_min = max(y_min, float(PENALTY_AREA_Y_RANGE[0]))
    pa_y_max = min(y_max, float(PENALTY_AREA_Y_RANGE[1]))
    left_x = min(x_max, x_min + float(PENALTY_AREA_DEPTH))
    right_x = max(x_min, x_max - float(PENALTY_AREA_DEPTH))
    ax_map.plot(
        [x_min, left_x, left_x, x_min],
        [pa_y_min, pa_y_min, pa_y_max, pa_y_max],
        color=line_color,
        lw=line_width,
        alpha=line_alpha,
    )
    ax_map.plot(
        [x_max, right_x, right_x, x_max],
        [pa_y_min, pa_y_min, pa_y_max, pa_y_max],
        color=line_color,
        lw=line_width,
        alpha=line_alpha,
    )

    # Center mark.
    ax_map.scatter([mid_x], [mid_y], c=line_color, s=14, marker="o")

    if field_corners is not None:
        ax_map.scatter(field_corners[:, 0], field_corners[:, 1], c=marker_color, s=18, label="Field Corners")


def render_fused_dual_video(
    output_path,
    scale=0.35,
    trail_len=60,
    start_frame=0,
    max_frames=None,
    codec="mp4v",
    map_panel_scale=0.9,
    map_fill=0.92,
    fusion_map_jsonl="",
    use_fusion_map_for_court=1,
    authoritative_fusion_map=1,
    draw_court_debug_candidates=1,
    court_smooth_alpha=0.65,
    court_max_step_px=80.0,
):
    data_left = prepare_data(1)
    data_right = prepare_data(2)

    cap_left = cv2.VideoCapture(data_left["video_path"])
    cap_right = cv2.VideoCapture(data_right["video_path"])
    if not cap_left.isOpened():
        raise RuntimeError(f"Failed to open video for camera 1: {data_left['video_path']}")
    if not cap_right.isOpened():
        cap_left.release()
        raise RuntimeError(f"Failed to open video for camera 2: {data_right['video_path']}")

    total_left = int(cap_left.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_right = int(cap_right.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps_left = float(cap_left.get(cv2.CAP_PROP_FPS) or 0.0)
    fps_right = float(cap_right.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps_left if fps_left > 1e-3 else fps_right if fps_right > 1e-3 else 25.0

    start = max(int(start_frame), int(data_left["frame_start"]), int(data_right["frame_start"]), 0)
    end_candidates = [
        int(data_left["frame_end"]),
        int(data_right["frame_end"]),
        int(total_left - 1),
        int(total_right - 1),
    ]
    end = min(end_candidates)
    if max_frames is not None:
        end = min(end, start + max(1, int(max_frames)) - 1)
    if end < start:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("No overlapping frames available for fused rendering.")

    cap_left.set(cv2.CAP_PROP_POS_FRAMES, float(start))
    cap_right.set(cv2.CAP_PROP_POS_FRAMES, float(start))

    court_img_path = find_court_reference_image()
    if court_img_path is None:
        cap_left.release()
        cap_right.release()
        raise FileNotFoundError("Cannot find court image reference.")
    court_base = cv2.imread(court_img_path)
    if court_base is None:
        cap_left.release()
        cap_right.release()
        raise FileNotFoundError(f"Cannot load court image: {court_img_path}")
    court_shape = court_base.shape[:2]

    homography_infos = load_homography_info_list()
    h_left_to_court = get_homography_matrix(homography_infos, 1, 0)
    h_right_to_court = get_homography_matrix(homography_infos, 2, 0)
    cam_info_left = load_camera_calibration_info(1)
    cam_info_right = load_camera_calibration_info(2)

    points3d_by_frame = data_left["points3d_by_frame"]
    shift_left, overlap_left = estimate_frame_shift_to_3d(data_left["detections_2d"], points3d_by_frame)
    shift_right, overlap_right = estimate_frame_shift_to_3d(data_right["detections_2d"], points3d_by_frame)
    print(f"[INFO] camera 1 to 3D shift={shift_left}, overlap={overlap_left}")
    print(f"[INFO] camera 2 to 3D shift={shift_right}, overlap={overlap_right}")

    ok_l, probe_l = cap_left.read()
    ok_r, probe_r = cap_right.read()
    if not ok_l or probe_l is None or not ok_r or probe_r is None:
        cap_left.release()
        cap_right.release()
        raise RuntimeError("Failed to read first frames for layout probe.")
    cap_left.set(cv2.CAP_PROP_POS_FRAMES, float(start))
    cap_right.set(cv2.CAP_PROP_POS_FRAMES, float(start))

    top_l_w = max(2, int(round(probe_l.shape[1] * float(scale))))
    top_l_h = max(2, int(round(probe_l.shape[0] * float(scale))))
    top_r_w = max(2, int(round(probe_r.shape[1] * float(scale))))
    top_r_h = max(2, int(round(probe_r.shape[0] * float(scale))))
    gap = 20
    panel_w = top_l_w + gap + top_r_w
    top_h = max(top_l_h, top_r_h)
    map_panel_h = max(240, int(round(top_h * max(0.5, float(map_panel_scale)))))

    out_w = panel_w
    out_h = top_h + gap + map_panel_h
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*str(codec)),
        float(fps),
        (int(out_w), int(out_h)),
    )
    if not writer.isOpened():
        cap_left.release()
        cap_right.release()
        raise RuntimeError(f"Failed to open output writer: {output_path}")

    left_video_trail = []
    right_video_trail = []
    court_trail = []
    court_prev_point = None
    total_frames = int(end - start + 1)
    fusion_rows = load_fusion_map_rows(fusion_map_jsonl)
    use_fusion = bool(int(use_fusion_map_for_court))
    authoritative_fusion = use_fusion and bool(int(authoritative_fusion_map))
    draw_debug = bool(int(draw_court_debug_candidates))
    fusion_used_count = 0
    fallback_used_count = 0
    authoritative_used_count = 0
    authoritative_hidden_count = 0
    court_step_clamped_count = 0
    frames_rendered = 0
    print(
        f"[INFO] court_map source: fusion_enabled={use_fusion} authoritative={authoritative_fusion} "
        f"| fusion_rows={len(fusion_rows)} | fusion_jsonl={fusion_map_jsonl}"
    )

    try:
        for i in tqdm(range(total_frames), total=total_frames, desc="Fused rendering", unit="frame"):
            frame_idx = int(start + i)
            ok_l, frame_l = cap_left.read()
            ok_r, frame_r = cap_right.read()
            if not ok_l or frame_l is None or not ok_r or frame_r is None:
                break

            det_l = data_left["detections_2d"].get(frame_idx)
            det_r = data_right["detections_2d"].get(frame_idx)
            det_l_draw = triangulation_point_to_video_pixel(det_l, cam_info_left)
            det_r_draw = triangulation_point_to_video_pixel(det_r, cam_info_right)

            draw_ball_with_trail_on_frame(frame_l, det_l_draw, left_video_trail, trail_len)
            draw_ball_with_trail_on_frame(frame_r, det_r_draw, right_video_trail, trail_len)
            cv2.putText(frame_l, f"Camera 1 | Frame {frame_idx}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame_r, f"Camera 2 | Frame {frame_idx}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            fusion_row = fusion_rows.get(frame_idx) if use_fusion else None
            fusion_ball = parse_point_2d(fusion_row.get("ball_court_px")) if isinstance(fusion_row, dict) else None
            cam1_court_debug = parse_point_2d(fusion_row.get("cam1_court_px")) if isinstance(fusion_row, dict) else None
            cam2_court_debug = parse_point_2d(fusion_row.get("cam2_court_px")) if isinstance(fusion_row, dict) else None
            court_point_raw = None
            court_source_txt = "fallback"
            court_reason_txt = "legacy_3d_homography"
            court_conf_txt = ""
            court_agreement_txt = ""
            court_shift_txt = ""

            fusion_row_exists = isinstance(fusion_row, dict)
            fusion_trusted = bool(fusion_row.get("trusted_for_display", True)) if fusion_row_exists else False
            if authoritative_fusion and fusion_row_exists and (fusion_ball is None or not fusion_trusted):
                authoritative_hidden_count += 1
                court_source_txt = str(fusion_row.get("source", "fusion_map"))
                court_reason_txt = str(fusion_row.get("reason", "authoritative_hidden"))
                court_conf_txt = f"{float(fusion_row.get('confidence', 0.0)):.2f}"
                court_point_raw = None
            elif fusion_ball is not None:
                court_point_raw = fusion_ball
                fusion_used_count += 1
                if authoritative_fusion:
                    authoritative_used_count += 1
                court_source_txt = str(fusion_row.get("source", "fusion_map"))
                court_reason_txt = str(fusion_row.get("reason", ""))
                court_conf_txt = f"{float(fusion_row.get('confidence', 0.0)):.2f}"
                agreement_val = fusion_row.get("agreement_m", None)
                if isinstance(agreement_val, (int, float)) and np.isfinite(agreement_val):
                    court_agreement_txt = f"{float(agreement_val):.3f}"
                else:
                    court_agreement_txt = "None"
                court_shift_txt = str(int(fusion_row.get("cam2_shift", 0)))
            else:
                fallback_used_count += 1
                p3d = first_valid_3d_point(points3d_by_frame.get(int(frame_idx + shift_left), []))
                if p3d is not None:
                    court_point_raw = metric_xy_to_court_pixel((float(p3d[0]), float(p3d[1])), court_shape)

                if court_point_raw is None:
                    candidates = []
                    if h_left_to_court is not None and det_l is not None:
                        p = project_point_to_court_pixel(det_l, h_left_to_court)
                        if p is not None:
                            candidates.append(p)
                    if h_right_to_court is not None and det_r is not None:
                        p = project_point_to_court_pixel(det_r, h_right_to_court)
                        if p is not None:
                            candidates.append(p)
                    if len(candidates) == 1:
                        court_point_raw = candidates[0]
                    elif len(candidates) >= 2:
                        court_point_raw = (
                            0.5 * (float(candidates[0][0]) + float(candidates[1][0])),
                            0.5 * (float(candidates[0][1]) + float(candidates[1][1])),
                        )

            court_point, clamped_step = smooth_court_point(
                court_prev_point,
                court_point_raw,
                alpha=court_smooth_alpha,
                max_step_px=court_max_step_px,
            )
            if clamped_step:
                court_step_clamped_count += 1
            if court_point is not None:
                court_prev_point = court_point
            else:
                court_prev_point = None

            court_panel = court_base.copy()
            draw_ball_with_trail_on_court(court_panel, court_point, court_trail, trail_len)
            cv2.putText(court_panel, f"Fused Court Map | Frame {frame_idx}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if draw_debug:
                if cam1_court_debug is not None and point_inside_image(cam1_court_debug, court_shape[1], court_shape[0]):
                    c1x, c1y = int(round(float(cam1_court_debug[0]))), int(round(float(cam1_court_debug[1])))
                    cv2.circle(court_panel, (c1x, c1y), 6, (60, 220, 60), 2)
                    cv2.putText(court_panel, "c1", (c1x + 7, c1y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 2)
                if cam2_court_debug is not None and point_inside_image(cam2_court_debug, court_shape[1], court_shape[0]):
                    c2x, c2y = int(round(float(cam2_court_debug[0]))), int(round(float(cam2_court_debug[1])))
                    cv2.circle(court_panel, (c2x, c2y), 6, (60, 130, 255), 2)
                    cv2.putText(court_panel, "c2", (c2x + 7, c2y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 130, 255), 2)
                dbg_y = 58
                cv2.putText(
                    court_panel,
                    f"src={court_source_txt} reason={court_reason_txt}",
                    (16, dbg_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    court_panel,
                    f"conf={court_conf_txt} agree_m={court_agreement_txt} cam2_shift={court_shift_txt} clamped={int(clamped_step)}",
                    (16, dbg_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            top_left = cv2.resize(frame_l, (top_l_w, top_l_h), interpolation=cv2.INTER_AREA)
            top_right = cv2.resize(frame_r, (top_r_w, top_r_h), interpolation=cv2.INTER_AREA)

            max_map_w = max(1, int(round(panel_w * float(np.clip(map_fill, 0.10, 1.0)))))
            max_map_h = max(1, int(round(map_panel_h * float(np.clip(map_fill, 0.10, 1.0)))))
            map_w, map_h = fit_size_preserve_aspect(court_panel.shape[1], court_panel.shape[0], max_map_w, max_map_h)
            map_resized = cv2.resize(court_panel, (map_w, map_h), interpolation=cv2.INTER_AREA)
            map_canvas = np.zeros((map_panel_h, panel_w, 3), dtype=np.uint8)
            paste_centered(map_canvas, map_resized)

            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[0:top_l_h, 0:top_l_w] = top_left
            canvas[0:top_r_h, top_l_w + gap : top_l_w + gap + top_r_w] = top_right
            canvas[top_h + gap : top_h + gap + map_panel_h, 0:panel_w] = map_canvas
            writer.write(canvas)
            frames_rendered += 1
    finally:
        writer.release()
        cap_left.release()
        cap_right.release()

    print(f"[OK] Saved fused annotated video: {output_path}")
    print(
        f"[INFO] fused render stats | frames_rendered={frames_rendered} "
        f"| court_fusion_used={fusion_used_count} | court_fallback_used={fallback_used_count} "
        f"| court_authoritative_used={authoritative_used_count} "
        f"| court_authoritative_hidden={authoritative_hidden_count} "
        f"| court_step_clamped={court_step_clamped_count}"
    )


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
    camera_info_for_display = load_camera_calibration_info(camera_number)
    z_sign_from_3d = infer_z_sign_from_points3d(data["points3d_by_frame"])
    z_sign = float(z_sign_from_3d) if z_sign_from_3d is not None else infer_plot_z_sign(camera_points)
    z_range = PLOT_Z_RANGE if USE_FIXED_PLOT_Z_RANGE else infer_plot_z_range(data["points3d_by_frame"], z_sign)
    homography_infos = load_homography_info_list()
    homography_to_court = get_homography_matrix(homography_infos, camera_number, 0)
    court_img_path = find_court_reference_image()
    court_shape = None
    if court_img_path is not None:
        court_img = cv2.imread(court_img_path)
        if court_img is not None:
            court_shape = court_img.shape[:2]
    court_view_enabled = SHOW_COURT_HOMOGRAPHY_VIEW and homography_to_court is not None and court_shape is not None

    frame_shift_to_3d, overlap_frames = estimate_frame_shift_to_3d(data["detections_2d"], data["points3d_by_frame"])
    print(
        f"[INFO] 3D alignment shift={frame_shift_to_3d} frame(s), "
        f"overlap={overlap_frames} frame(s) for camera {camera_number}"
    )
    if court_view_enabled:
        print(
            f"[INFO] Court homography view enabled for camera {camera_number} -> court(0) "
            f"| court_ref={os.path.basename(court_img_path)} shape={court_shape[1]}x{court_shape[0]}"
        )
    else:
        print(f"[INFO] Court homography view disabled for camera {camera_number} (missing homography or court image).")
    detected_frames = sum(1 for p in data["detections_2d"].values() if p is not None)
    print(f"[INFO] 2D detections found: {detected_frames} frame(s)")

    fig, ax_video, ax_map, ax_3d, status_text = build_axes(layout_mode)

    ax_video.axis("off")
    if layout_mode == "overlay":
        ax_video.set_title("Camera Video + Overlayed 2D/3D", color="white")
    else:
        ax_video.set_title("Video + 2D Detection")
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    im_artist = ax_video.imshow(blank)

    ax_map.set_title("Court 2D Map (X-Y)", color="white" if layout_mode == "overlay" else "black")
    if FLIP_COURT_X_AXIS:
        ax_map.set_xlim(COURT_X_RANGE[1], COURT_X_RANGE[0])
    else:
        ax_map.set_xlim(COURT_X_RANGE)
    if FLIP_COURT_Y_AXIS:
        ax_map.set_ylim(COURT_Y_RANGE[1], COURT_Y_RANGE[0])
    else:
        ax_map.set_ylim(COURT_Y_RANGE)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.grid(alpha=0.35)
    if layout_mode == "overlay":
        ax_map.tick_params(colors="white")
        ax_map.xaxis.label.set_color("white")
        ax_map.yaxis.label.set_color("white")
    draw_court_2d(ax_map, layout_mode, field_corners=field_corners)
    line_2d, = ax_map.plot([], [], color="dodgerblue", lw=2.0, label="Ball Path")
    dot_2d = ax_map.scatter([], [], c="cyan", s=45, label="Ball")
    line_court_h, = ax_map.plot(
        [],
        [],
        color="magenta",
        lw=1.8,
        alpha=0.9,
        label="Court H Path" if court_view_enabled else "_nolegend_",
    )
    dot_court_h = ax_map.scatter(
        [],
        [],
        c="magenta",
        s=55,
        marker="x",
        label="Court H Ball" if court_view_enabled else "_nolegend_",
    )
    ax_map.legend(loc="upper right")

    ax_3d.set_title("Ball 3D Trajectory", color="white" if layout_mode == "overlay" else "black")
    if FLIP_COURT_X_AXIS:
        ax_3d.set_xlim(COURT_X_RANGE[1], COURT_X_RANGE[0])
    else:
        ax_3d.set_xlim(COURT_X_RANGE)
    if FLIP_COURT_Y_AXIS:
        ax_3d.set_ylim(COURT_Y_RANGE[1], COURT_Y_RANGE[0])
    else:
        ax_3d.set_ylim(COURT_Y_RANGE)
    ax_3d.set_zlim(z_range)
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
            p[2] = transform_z_for_plot(p[2], z_sign)
            color = color_map.get(cam_id, "black")
            ax_3d.scatter([p[0]], [p[1]], [p[2]], marker="^", c=color, s=90, label=f"Camera {cam_id}")
            ax_3d.text(p[0], p[1], p[2] + 0.1, f"Cam{cam_id}", color=color)

            d = np.asarray(camera_dirs.get(cam_id, [0.0, 0.0, 0.0]), dtype=float).copy()
            if APPLY_PLOT_Z_SIGN:
                d[2] = z_sign * d[2]
            norm = np.linalg.norm(d)
            if norm > 0:
                d /= norm
                ax_3d.quiver(p[0], p[1], p[2], d[0], d[1], d[2], length=3.0, normalize=True, color=color)

    line_3d, = ax_3d.plot([], [], [], color="blue", lw=2.0, label="Ball Path")
    dot_3d = ax_3d.scatter([], [], [], c="cyan", s=45, label="Ball")
    ax_3d.legend(loc="upper left")

    trail_x, trail_y, trail_z = [], [], []
    trail_court_h_x, trail_court_h_y = [], []
    video_trail = []
    frame_ref = {"idx": start}

    def update(_):
        frame_idx = frame_ref["idx"]
        if frame_idx > end:
            anim.event_source.stop()
            cap.release()
            return im_artist, line_2d, dot_2d, line_court_h, dot_court_h, line_3d, dot_3d, status_text

        ok, frame_bgr = cap.read()
        if not ok:
            anim.event_source.stop()
            cap.release()
            return im_artist, line_2d, dot_2d, line_court_h, dot_court_h, line_3d, dot_3d, status_text

        point_2d = data["detections_2d"].get(frame_idx)
        point_2d_video = triangulation_point_to_video_pixel(point_2d, camera_info_for_display)
        frame_vis = frame_bgr.copy()
        if point_2d_video is not None:
            u, v = int(round(point_2d_video[0])), int(round(point_2d_video[1]))
            video_trail.append((u, v))
            video_trail[:] = video_trail[-VIDEO_TRAIL_LENGTH:]
            if len(video_trail) >= 2:
                pts = np.asarray(video_trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame_vis, [pts], isClosed=False, color=(255, 170, 0), thickness=2)
            cv2.circle(frame_vis, (u, v), 6, (0, 255, 255), -1)
            cv2.putText(frame_vis, "ball", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        else:
            video_trail[:] = video_trail[-VIDEO_TRAIL_LENGTH:]
        frame_vis = resize_for_display(frame_vis)
        frame_rgb = cv2.cvtColor(frame_vis, cv2.COLOR_BGR2RGB)
        im_artist.set_data(frame_rgb)
        ax_video.set_title(f"Camera {camera_number} | Frame {frame_idx}")

        if court_view_enabled and point_2d is not None:
            court_px = project_point_to_court_pixel(point_2d, homography_to_court)
            court_xy = court_pixel_to_metric_xy(court_px, court_shape)
            if court_xy is not None:
                trail_court_h_x.append(float(court_xy[0]))
                trail_court_h_y.append(float(court_xy[1]))

        frame_3d_idx = int(frame_idx + frame_shift_to_3d)
        p3d_raw = first_valid_3d_point(data["points3d_by_frame"].get(frame_3d_idx, []))
        if p3d_raw is not None:
            x = float(p3d_raw[0])
            y = float(p3d_raw[1])
            z = transform_z_for_plot(p3d_raw[2], z_sign)
            trail_x.append(x)
            trail_y.append(y)
            trail_z.append(z)

        trail_x_2d = trail_x[-TRAIL_LENGTH_2D:]
        trail_y_2d = trail_y[-TRAIL_LENGTH_2D:]
        trail_x_3d = trail_x[-TRAIL_LENGTH_3D:]
        trail_y_3d = trail_y[-TRAIL_LENGTH_3D:]
        trail_z_3d = trail_z[-TRAIL_LENGTH_3D:]
        trail_court_h_x_2d = trail_court_h_x[-COURT_H_TRAIL_LENGTH:]
        trail_court_h_y_2d = trail_court_h_y[-COURT_H_TRAIL_LENGTH:]

        line_2d.set_data(trail_x_2d, trail_y_2d)
        line_court_h.set_data(trail_court_h_x_2d, trail_court_h_y_2d)
        line_3d.set_data(trail_x_3d, trail_y_3d)
        line_3d.set_3d_properties(trail_z_3d)

        if trail_court_h_x_2d:
            dot_court_h.set_offsets(np.array([[trail_court_h_x_2d[-1], trail_court_h_y_2d[-1]]], dtype=float))
        else:
            dot_court_h.set_offsets(np.empty((0, 2)))

        if trail_x_3d:
            dot_2d.set_offsets(np.array([[trail_x_3d[-1], trail_y_3d[-1]]], dtype=float))
            dot_3d._offsets3d = ([trail_x_3d[-1]], [trail_y_3d[-1]], [trail_z_3d[-1]])
            status_text.set_text(
                f"Video {frame_idx} | 3D {frame_3d_idx} | "
                f"X={trail_x_3d[-1]:.2f}  Y={trail_y_3d[-1]:.2f}  Z={trail_z_3d[-1]:.2f}"
            )
        else:
            dot_2d.set_offsets(np.empty((0, 2)))
            dot_3d._offsets3d = ([], [], [])
            status_text.set_text(f"Video {frame_idx} | 3D {frame_3d_idx} | No valid 3D point")

        frame_ref["idx"] += 1
        return im_artist, line_2d, dot_2d, line_court_h, dot_court_h, line_3d, dot_3d, status_text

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
        description="Ball visualization: interactive viewer or fused dual-camera annotated export."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="fused",
        choices=["viewer", "fused"],
        help="viewer: interactive matplotlib dashboard, fused: write one combined annotated MP4.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        choices=VALID_CAMERA_NUMBERS,
        help="Camera video to display. Camera 1 is usually the most direct 3D timeline match.",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="split",
        choices=["overlay", "split"],
        help="overlay: draw 2D/3D panels on top of video, split: separate dashboard panels.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PATH_VIDEOS, "annotated_3d", "fused_cam1_cam2.mp4"),
        help="Output path for --mode fused.",
    )
    parser.add_argument("--scale", type=float, default=0.35, help="Top video scale for --mode fused.")
    parser.add_argument("--trail-len", type=int, default=10, help="Ball trail length for --mode fused.")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame for --mode fused.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames for --mode fused.")
    parser.add_argument("--codec", type=str, default="mp4v", help="Output codec for --mode fused.")
    parser.add_argument(
        "--map-panel-scale",
        type=float,
        default=0.9,
        help="Bottom map panel height relative to top row height for --mode fused.",
    )
    parser.add_argument(
        "--map-fill",
        type=float,
        default=0.92,
        help="Fraction of map panel occupied by field image for --mode fused.",
    )
    parser.add_argument(
        "--fusion-map-jsonl",
        type=str,
        default=os.path.join(PATH_VIDEOS, "ball_2d_map_fusion", "ball_range_ownership_smoothed.jsonl"),
        help="Fused 2D map JSONL generated by ball_2d_fusion_map.py.",
    )
    parser.add_argument(
        "--use-fusion-map-for-court",
        type=int,
        default=1,
        help="1: use fusion map ball_court_px for court panel when available; 0: disable.",
    )
    parser.add_argument(
        "--authoritative-fusion-map",
        type=int,
        default=1,
        help="1: fusion rows with null/untrusted ball_court_px hide the court ball instead of falling back.",
    )
    parser.add_argument(
        "--draw-court-debug-candidates",
        type=int,
        default=0,
        help="1: draw cam1/cam2 court candidates and fusion diagnostics text on court panel.",
    )
    parser.add_argument(
        "--court-smooth-alpha",
        type=float,
        default=0.65,
        help="EMA alpha for court point smoothing (0..1).",
    )
    parser.add_argument(
        "--court-max-step-px",
        type=float,
        default=80.0,
        help="Clamp per-frame court-point jump in pixels; <=0 disables clamping.",
    )
    args = parser.parse_args()
    if args.mode == "viewer":
        main(args.camera, args.layout)
    else:
        render_fused_dual_video(
            output_path=args.output,
            scale=args.scale,
            trail_len=args.trail_len,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            codec=args.codec,
            map_panel_scale=args.map_panel_scale,
            map_fill=args.map_fill,
            fusion_map_jsonl=args.fusion_map_jsonl,
            use_fusion_map_for_court=args.use_fusion_map_for_court,
            authoritative_fusion_map=args.authoritative_fusion_map,
            draw_court_debug_candidates=args.draw_court_debug_candidates,
            court_smooth_alpha=args.court_smooth_alpha,
            court_max_step_px=args.court_max_step_px,
        )
