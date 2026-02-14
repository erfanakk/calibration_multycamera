import os
import re
import cv2
import sys
import glob
import json
import pickle
import importlib.util
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import load_pickle, take_info_camera, get_projection_matrix
from utils.config import (
    PATH_CALIBRATION_MATRIX,
    PATH_COURT,
    PATH_DETECTIONS_04,
    PATH_DETECTIONS_WINDOW_04,
    PATH_HOMOGRAPHY_MATRIX,
    PATH_3D_DETECTIONS_04,
    PATH_VIDEOS,
    VALID_CAMERA_NUMBERS,
)

# PowerShell quick config (optional):
#   $env:ANNO_USE_UNDISTORTED_VIEW="1"
#   $env:ANNO_DRAW_2D_DETECTION="1"
#   $env:ANNO_USE_LAST_KNOWN_3D="1"
#   $env:ANNO_LOG_EVERY_N_FRAMES="120"
#   $env:ANNO_MAX_FRAMES="200"                 # 0 = full video
#   $env:ANNO_START_FRAME="0"                  # start index in source video
#   $env:ANNO_COURT_OVERLAY_SCALE="0.28"
#   $env:ANNO_OUTPUT_DIR=""                     # empty => auto path under PATH_VIDEOS
#   $env:ANNO_CAM2_SHIFT_OVERRIDE=""            # empty => read from triangulation report
#   $env:ANNO_VIDEO_CODEC="mp4v"
#   $env:ANNO_COURT_IMAGE_PATH=""               # empty => use PATH_COURT from config
#   $env:ANNO_FORCE_RAW_VIDEO_OVERLAY="1"       # 1 = always draw overlays in raw/distorted video coordinates

os.environ["ANNO_USE_UNDISTORTED_VIEW"] = os.environ.get("ANNO_USE_UNDISTORTED_VIEW", "0")
os.environ["ANNO_DRAW_2D_DETECTION"] = os.environ.get("ANNO_DRAW_2D_DETECTION", "0")
os.environ["ANNO_USE_LAST_KNOWN_3D"] = os.environ.get("ANNO_USE_LAST_KNOWN_3D", "0")
os.environ["ANNO_LOG_EVERY_N_FRAMES"] = os.environ.get("ANNO_LOG_EVERY_N_FRAMES", "120")
os.environ["ANNO_MAX_FRAMES"] = os.environ.get("ANNO_MAX_FRAMES", "0")
os.environ["ANNO_START_FRAME"] = os.environ.get("ANNO_START_FRAME", "0")
os.environ["ANNO_COURT_OVERLAY_SCALE"] = os.environ.get("ANNO_COURT_OVERLAY_SCALE", "0.94")
os.environ["ANNO_OUTPUT_DIR"] = os.environ.get("ANNO_OUTPUT_DIR", "")
os.environ["ANNO_CAM2_SHIFT_OVERRIDE"] = os.environ.get("ANNO_CAM2_SHIFT_OVERRIDE", "")
os.environ["ANNO_VIDEO_CODEC"] = os.environ.get("ANNO_VIDEO_CODEC", "mp4v")
os.environ["ANNO_COURT_IMAGE_PATH"] = os.environ.get("ANNO_COURT_IMAGE_PATH", "")
os.environ["ANNO_FORCE_RAW_VIDEO_OVERLAY"] = os.environ.get("ANNO_FORCE_RAW_VIDEO_OVERLAY", "0")


def env_flag(name, default=False):
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def env_optional_int(name, default=None):
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        print(f"[WARN] Invalid integer for {name}={raw!r}. Using default={default}.")
        return default


def env_float(name, default):
    raw = os.environ.get(name, "")
    if raw is None or str(raw).strip() == "":
        return float(default)
    try:
        return float(str(raw).strip())
    except ValueError:
        print(f"[WARN] Invalid float for {name}={raw!r}. Using default={default}.")
        return float(default)


ANNO_USE_UNDISTORTED_VIEW = env_flag("ANNO_USE_UNDISTORTED_VIEW", default=True)
ANNO_DRAW_2D_DETECTION = env_flag("ANNO_DRAW_2D_DETECTION", default=True)
ANNO_USE_LAST_KNOWN_3D = env_flag("ANNO_USE_LAST_KNOWN_3D", default=True)
ANNO_LOG_EVERY_N_FRAMES = int(os.environ.get("ANNO_LOG_EVERY_N_FRAMES", "120"))
ANNO_MAX_FRAMES = env_optional_int("ANNO_MAX_FRAMES", default=0)
if ANNO_MAX_FRAMES is None:
    ANNO_MAX_FRAMES = 0
ANNO_START_FRAME = env_optional_int("ANNO_START_FRAME", default=0)
if ANNO_START_FRAME is None:
    ANNO_START_FRAME = 0
ANNO_COURT_OVERLAY_SCALE = env_float("ANNO_COURT_OVERLAY_SCALE", 0.28)
ANNO_CAM2_SHIFT_OVERRIDE = env_optional_int("ANNO_CAM2_SHIFT_OVERRIDE", default=None)
ANNO_VIDEO_CODEC = os.environ.get("ANNO_VIDEO_CODEC", "mp4v").strip() or "mp4v"
ANNO_COURT_IMAGE_PATH = os.environ.get("ANNO_COURT_IMAGE_PATH", "").strip()
ANNO_FORCE_RAW_VIDEO_OVERLAY = env_flag("ANNO_FORCE_RAW_VIDEO_OVERLAY", default=True)

_out_dir_raw = os.environ.get("ANNO_OUTPUT_DIR", "").strip()
if _out_dir_raw:
    ANNO_OUTPUT_DIR = _out_dir_raw
else:
    ANNO_OUTPUT_DIR = os.path.join(PATH_VIDEOS, "annotated_3d")

MAX_FRAME_SHIFT_TO_3D = 400
VIDEO_TRAIL_LENGTH = 60
DETECTIONS_STORED_AS_UNDISTORTED = True
TRAIL_LENGTH_3D = 150
TRAIL_LENGTH_COURT = 150
DEFAULT_WORLD_X_RANGE = (0.0, 45.0)
DEFAULT_WORLD_Y_RANGE = (0.0, 25.0)
DEFAULT_WORLD_Z_RANGE = (0.0, 6.0)
COURT_X_RANGE = (0.0, 45.0)
COURT_Y_RANGE = (0.0, 25.5)
PENALTY_AREA_DEPTH = 7.0
PENALTY_AREA_Y_RANGE = (7.0, 18.5)
CENTER_CIRCLE_RADIUS = 3.0
COURT_VIEW_Y_FLIP = False
FLIP_COURT_X_AXIS = False
FLIP_COURT_Y_AXIS = True


def log(message, level="INFO"):
    print(f"[{level}] {message}")


# Compatibility shim for pickled CameraInfo class path "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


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

def normalize_frame_dict(frame_dict):
    normalized = {}
    if not isinstance(frame_dict, dict):
        return normalized
    for k, v in frame_dict.items():
        try:
            frame_idx = int(k)
        except (TypeError, ValueError):
            continue
        normalized[frame_idx] = parse_point_2d(v)
    return normalized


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


def parse_point_2d(value):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def find_video_file(camera_number):
    candidates = [f"out{camera_number}.mp4", f"cam_{camera_number}.mp4", f"{camera_number}.mp4"]
    candidate_dirs = [
        PATH_VIDEOS,
        os.path.dirname(PATH_VIDEOS),
        os.path.join(parent_path, "data", "videos"),
        os.path.join(parent_path, "data", "videos", "video"),
        os.path.join(parent_path, "data", "videos", "calibration"),
    ]

    for d in candidate_dirs:
        if not d:
            continue
        for fn in candidates:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return p
    return None


def resolve_3d_points_file():
    candidate_dirs = [PATH_3D_DETECTIONS_04]
    legacy_dir = to_legacy_data_path(PATH_3D_DETECTIONS_04)
    if legacy_dir not in candidate_dirs:
        candidate_dirs.append(legacy_dir)

    for d in candidate_dirs:
        preferred_smoothed = os.path.join(d, "points_3d_full_video_smoothed.pkl")
        if os.path.exists(preferred_smoothed):
            return preferred_smoothed

    for d in candidate_dirs:
        preferred = os.path.join(d, "points_3d_full_video.pkl")
        if os.path.exists(preferred):
            return preferred

    for d in candidate_dirs:
        smooth_named = glob.glob(os.path.join(d, "points_3d_full_*smoothed*.pkl"))
        if smooth_named:
            return max(smooth_named, key=os.path.getmtime)

    for d in candidate_dirs:
        full_named = glob.glob(os.path.join(d, "points_3d_full_*.pkl"))
        if full_named:
            return max(full_named, key=os.path.getmtime)

    for d in candidate_dirs:
        action_smoothed = glob.glob(os.path.join(d, "points_3d_action*smoothed*.pkl"))
        if action_smoothed:
            return max(action_smoothed, key=os.path.getmtime)

    for d in candidate_dirs:
        action_named = glob.glob(os.path.join(d, "points_3d_action*.pkl"))
        if action_named:
            return max(action_named, key=os.path.getmtime)
    return None


def normalize_3d_points(raw_points):
    normalized = {}
    if not isinstance(raw_points, dict):
        return normalized
    for k, values in raw_points.items():
        try:
            frame_idx = int(k)
        except (TypeError, ValueError):
            continue
        arrs = []
        if isinstance(values, list):
            for p in values:
                q = np.asarray(p, dtype=float).reshape(-1)
                if q.shape[0] >= 3 and np.all(np.isfinite(q[:3])):
                    arrs.append(q[:3])
        normalized[frame_idx] = arrs
    return normalized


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


def latest_world_point_for_3d_frame(points_3d_by_frame, target_3d_frame):
    """
    Return the latest available 3D point at or before target_3d_frame.
    """
    if not points_3d_by_frame:
        return None, None

    eligible = [f for f, pts in points_3d_by_frame.items() if int(f) <= int(target_3d_frame) and has_valid_3d_point(pts)]
    if not eligible:
        return None, None

    best_frame = int(max(eligible))
    world_pt = first_valid_3d_point(points_3d_by_frame.get(best_frame, []))
    if world_pt is None:
        return None, None
    return world_pt, best_frame


def infer_world_ranges(points_3d_by_frame, z_sign):
    xs = []
    ys = []
    zs = []
    for frame_points in points_3d_by_frame.values():
        p = first_valid_3d_point(frame_points)
        if p is None:
            continue
        x = float(p[0])
        y = float(p[1])
        z = max(0.0, float(z_sign) * float(p[2]))
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            xs.append(x)
            ys.append(y)
            zs.append(z)

    if not xs:
        return DEFAULT_WORLD_X_RANGE, DEFAULT_WORLD_Y_RANGE, DEFAULT_WORLD_Z_RANGE

    x_min = min(DEFAULT_WORLD_X_RANGE[0], float(min(xs)))
    x_max = max(DEFAULT_WORLD_X_RANGE[1], float(max(xs)))
    y_min = min(DEFAULT_WORLD_Y_RANGE[0], float(min(ys)))
    y_max = max(DEFAULT_WORLD_Y_RANGE[1], float(max(ys)))
    z_max = max(DEFAULT_WORLD_Z_RANGE[1], float(max(zs)) * 1.2 if zs else DEFAULT_WORLD_Z_RANGE[1], 3.0)

    if x_max - x_min < 1e-6:
        x_max = x_min + 1.0
    if y_max - y_min < 1e-6:
        y_max = y_min + 1.0
    if z_max < 1e-6:
        z_max = DEFAULT_WORLD_Z_RANGE[1]
    return (x_min, x_max), (y_min, y_max), (0.0, z_max)


def load_cam2_shift(points_3d_path):
    if ANNO_CAM2_SHIFT_OVERRIDE is not None:
        return int(ANNO_CAM2_SHIFT_OVERRIDE)
    report_path = points_3d_path.replace(".pkl", "_report.json")
    if not os.path.exists(report_path):
        return 0
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        return int(report.get("cam2_shift", 0))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 0


def load_homography_to_court(camera_number, homography_infos):
    for h in homography_infos:
        if int(getattr(h, "camera_number_1", -1)) == int(camera_number) and int(getattr(h, "camera_number_2", -1)) == 0:
            return getattr(h, "homography", None)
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
    if not np.isfinite(x_m) or not np.isfinite(y_m):
        return None
    return float(x_m), float(y_m)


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


def infer_z_sign(camera_infos):
    zs = []
    for cam_id in VALID_CAMERA_NUMBERS:
        cam_info, _ = take_info_camera(cam_id, camera_infos)
        if cam_info is None:
            continue
        E = getattr(cam_info, "extrinsic_matrix", None)
        if E is None:
            continue
        e = np.asarray(E, dtype=float)
        if e.shape == (4, 4):
            zs.append(float(e[2, 3]))
    if not zs:
        return 1.0
    return -1.0 if float(np.median(zs)) < 0.0 else 1.0


def get_camera_positions_for_plot(camera_infos, z_sign):
    out = {}
    for cam_id in VALID_CAMERA_NUMBERS:
        cam_info, _ = take_info_camera(cam_id, camera_infos)
        if cam_info is None:
            continue
        E = getattr(cam_info, "extrinsic_matrix", None)
        if E is None:
            continue
        e = np.asarray(E, dtype=float)
        if e.shape != (4, 4):
            continue
        p = e[:3, 3].astype(float)
        p[2] = max(0.0, float(z_sign) * float(p[2]))
        if np.all(np.isfinite(p)):
            out[str(cam_id)] = p[:3]
    return out


def project_world_to_model(cam_info, world_xyz):
    P = get_projection_matrix(cam_info)
    X = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=float).reshape(4, 1)
    p = P @ X
    if abs(float(p[2, 0])) < 1e-9:
        return None
    u = float(p[0, 0] / p[2, 0])
    v = float(p[1, 0] / p[2, 0])
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return np.array([u, v], dtype=np.float32)


def project_world_to_distorted(cam_info, world_xyz):
    E = getattr(cam_info, "extrinsic_matrix", None)
    if E is None:
        return None
    e = np.asarray(E, dtype=float)
    if e.shape != (4, 4):
        return None
    world_to_cam = np.linalg.inv(e)
    R = world_to_cam[:3, :3]
    t = world_to_cam[:3, 3]
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    tvec = t.reshape(3, 1).astype(np.float64)
    obj = np.asarray(world_xyz, dtype=np.float64).reshape(1, 1, 3)
    img_pt, _ = cv2.projectPoints(obj, rvec, tvec, cam_info.mtx, cam_info.dist)
    p = img_pt.reshape(-1, 2)[0]
    if not np.all(np.isfinite(p)):
        return None
    return p.astype(np.float32)


def point_inside_image(pt, width, height):
    return pt is not None and 0 <= float(pt[0]) < width and 0 <= float(pt[1]) < height


def resize_with_letterbox(image, target_w, target_h, bg_color=(24, 24, 24)):
    target_w = max(2, int(target_w))
    target_h = max(2, int(target_h))
    canvas = np.full((target_h, target_w, 3), bg_color, dtype=np.uint8)
    if image is None:
        return canvas, 1.0, 0, 0

    src_h, src_w = image.shape[:2]
    if src_h <= 0 or src_w <= 0:
        return canvas, 1.0, 0, 0

    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    off_x = (target_w - new_w) // 2
    off_y = (target_h - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized
    return canvas, scale, off_x, off_y


def build_split_layout(frame_w, frame_h, scale_hint):
    margin = 12
    gap = 10
    scale_hint = float(min(max(scale_hint, 0.0), 1.0))
    # Keep video dominant; bottom panels stay compact.
    bottom_ratio = 0.12 + 0.10 * scale_hint
    bottom_h = max(130, int(round(frame_h * bottom_ratio)))
    top_h = frame_h - (margin * 2 + gap + bottom_h)
    if top_h < 280:
        top_h = 280
        bottom_h = max(110, frame_h - (margin * 2 + gap + top_h))
    panel_w = max(160, (frame_w - 2 * margin - gap) // 2)
    panel_h = max(100, bottom_h)
    video_w = max(160, frame_w - 2 * margin)
    return {
        "margin": margin,
        "gap": gap,
        "top_h": top_h,
        "video_w": video_w,
        "panel_w": panel_w,
        "panel_h": panel_h,
        "bottom_y": margin + top_h + gap,
    }


def _draw_panel_title(panel, title):
    if panel is None:
        return
    cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (210, 210, 210), 1)
    cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, 28), (18, 18, 18), -1)
    cv2.putText(panel, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)


def _make_iso_mapper(panel_w, panel_h, x_range, y_range, z_range, pad=18):
    x_min, x_max = [float(v) for v in x_range]
    y_min, y_max = [float(v) for v in y_range]
    z_min, z_max = [float(v) for v in z_range]
    x_span = max(1e-6, x_max - x_min)
    y_span = max(1e-6, y_max - y_min)
    z_span = max(1e-6, z_max - z_min)

    def _iso_raw(x, y, z):
        xn = (float(x) - x_min) / x_span
        yn = (float(y) - y_min) / y_span
        zn = (float(z) - z_min) / z_span
        u = xn - 0.65 * yn
        v = 0.30 * xn + 0.28 * yn - 0.95 * zn
        return u, v

    box_points = []
    for xx in [x_min, x_max]:
        for yy in [y_min, y_max]:
            for zz in [z_min, z_max]:
                box_points.append(_iso_raw(xx, yy, zz))
    us = [p[0] for p in box_points]
    vs = [p[1] for p in box_points]
    u_min, u_max = float(min(us)), float(max(us))
    v_min, v_max = float(min(vs)), float(max(vs))
    u_span = max(1e-6, u_max - u_min)
    v_span = max(1e-6, v_max - v_min)
    scale = min(float(panel_w - 2 * pad) / u_span, float(panel_h - 2 * pad) / v_span)

    def _map_point(x, y, z):
        u, v = _iso_raw(x, y, z)
        px = pad + (u - u_min) * scale
        py = panel_h - pad - (v - v_min) * scale
        return int(round(px)), int(round(py))

    return _map_point


def _make_court_metric_mapper(panel_w, panel_h):
    x_min, x_max = COURT_X_RANGE
    y_min, y_max = COURT_Y_RANGE
    x_span = max(1e-6, x_max - x_min)
    y_span = max(1e-6, y_max - y_min)
    left = 12.0
    right = float(panel_w - 12)
    top = 36.0
    bottom = float(panel_h - 12)
    width = max(1.0, right - left)
    height = max(1.0, bottom - top)

    def _map_xy(x, y):
        xn = (float(x) - x_min) / x_span
        yn = (float(y) - y_min) / y_span
        xn = min(max(xn, 0.0), 1.0)
        yn = min(max(yn, 0.0), 1.0)
        px = int(round(left + (1.0 - xn) * width)) if FLIP_COURT_X_AXIS else int(round(left + xn * width))
        py = int(round(top + yn * height)) if FLIP_COURT_Y_AXIS else int(round(top + (1.0 - yn) * height))
        return px, py

    return _map_xy


def _draw_metric_court_lines(panel, map_xy):
    x_min, x_max = COURT_X_RANGE
    y_min, y_max = COURT_Y_RANGE
    mid_x = 0.5 * (x_min + x_max)
    mid_y = 0.5 * (y_min + y_max)
    color = (20, 20, 20)

    border = [map_xy(x_min, y_min), map_xy(x_max, y_min), map_xy(x_max, y_max), map_xy(x_min, y_max)]
    cv2.polylines(panel, [np.asarray(border, dtype=np.int32)], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    p1 = map_xy(mid_x, y_min)
    p2 = map_xy(mid_x, y_max)
    cv2.line(panel, p1, p2, color, 1, cv2.LINE_AA)

    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    circle_pts = np.asarray([map_xy(mid_x + CENTER_CIRCLE_RADIUS * np.cos(t), mid_y + CENTER_CIRCLE_RADIUS * np.sin(t)) for t in theta], dtype=np.int32)
    if len(circle_pts) >= 2:
        cv2.polylines(panel, [circle_pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)

    pa_y_min = max(y_min, float(PENALTY_AREA_Y_RANGE[0]))
    pa_y_max = min(y_max, float(PENALTY_AREA_Y_RANGE[1]))
    left_x = min(x_max, x_min + float(PENALTY_AREA_DEPTH))
    right_x = max(x_min, x_max - float(PENALTY_AREA_DEPTH))
    pa_left = [map_xy(x_min, pa_y_min), map_xy(left_x, pa_y_min), map_xy(left_x, pa_y_max), map_xy(x_min, pa_y_max)]
    pa_right = [map_xy(x_max, pa_y_min), map_xy(right_x, pa_y_min), map_xy(right_x, pa_y_max), map_xy(x_max, pa_y_max)]
    cv2.polylines(panel, [np.asarray(pa_left, dtype=np.int32)], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    cv2.polylines(panel, [np.asarray(pa_right, dtype=np.int32)], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)


def _metric_trail_to_panel_points(trail_xy, map_xy, max_len):
    pts = []
    for point in trail_xy[-int(max_len) :]:
        if point is None or len(point) < 2:
            continue
        x, y = float(point[0]), float(point[1])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        pts.append(map_xy(x, y))
    return pts


def build_court_panel(court_img, panel_w, panel_h, court_point_xy, court_trail_xy, height_value):
    if court_img is not None:
        panel, scale, off_x, off_y = resize_with_letterbox(court_img, panel_w, panel_h, bg_color=(28, 28, 28))
        _draw_panel_title(panel, "Court View")
        mapped_trail = []
        for point in court_trail_xy[-TRAIL_LENGTH_COURT:]:
            if point is None or len(point) < 2:
                continue
            px = int(round(float(point[0]) * scale + off_x))
            py = int(round(float(point[1]) * scale + off_y))
            if 0 <= px < int(panel_w) and 0 <= py < int(panel_h):
                mapped_trail.append((px, py))
        if len(mapped_trail) >= 2:
            cv2.polylines(
                panel,
                [np.asarray(mapped_trail, dtype=np.int32)],
                isClosed=False,
                color=(255, 191, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        if court_point_xy is not None and len(court_point_xy) >= 2:
            px = int(round(float(court_point_xy[0]) * scale + off_x))
            py = int(round(float(court_point_xy[1]) * scale + off_y))
            if 0 <= px < int(panel_w) and 0 <= py < int(panel_h):
                cv2.circle(panel, (px, py), 8, (0, 255, 0), -1)
                cv2.circle(panel, (px, py), 13, (0, 255, 255), 2)
    else:
        panel = np.full((int(panel_h), int(panel_w), 3), 36, dtype=np.uint8)
        _draw_panel_title(panel, "Court View")
        cv2.putText(
            panel,
            "Court image not found",
            (12, max(44, int(panel_h // 2))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "Court H path",
        (12, int(panel_h) - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 191, 0),
        1,
        cv2.LINE_AA,
    )

    if height_value is not None:
        cv2.putText(
            panel,
            f"H={height_value:.2f}m",
            (max(72, int(panel_w) - 140), int(panel_h) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return panel


def _draw_court_lines_3d(ax, x_range, y_range):
    x_min, x_max = [float(v) for v in x_range]
    y_min, y_max = [float(v) for v in y_range]
    mid_x = 0.5 * (x_min + x_max)
    mid_y = 0.5 * (y_min + y_max)
    line_color = "#d0d0d0"
    z0 = 0.0

    ax.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        [z0, z0, z0, z0, z0],
        color=line_color,
        lw=1.1,
        alpha=0.95,
    )
    ax.plot([mid_x, mid_x], [y_min, y_max], [z0, z0], color=line_color, lw=1.0, alpha=0.9)

    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    radius = 3.0
    ax.plot(
        mid_x + radius * np.cos(theta),
        mid_y + radius * np.sin(theta),
        np.zeros_like(theta),
        color=line_color,
        lw=0.9,
        alpha=0.9,
    )

    pa_depth = 7.0
    pa_y_min = max(y_min, 7.0)
    pa_y_max = min(y_max, 18.5)
    left_x = min(x_max, x_min + pa_depth)
    right_x = max(x_min, x_max - pa_depth)
    ax.plot([x_min, left_x, left_x, x_min], [pa_y_min, pa_y_min, pa_y_max, pa_y_max], [z0, z0, z0, z0], color=line_color, lw=0.9)
    ax.plot([x_max, right_x, right_x, x_max], [pa_y_min, pa_y_min, pa_y_max, pa_y_max], [z0, z0, z0, z0], color=line_color, lw=0.9)


def create_3d_plot_context(panel_w, panel_h, x_range, y_range, z_range, camera_positions=None):
    try:
        dpi = 100
        fig_w = max(2.0, float(panel_w) / float(dpi))
        fig_h = max(1.5, float(panel_h) / float(dpi))
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
        fig.patch.set_facecolor((22 / 255.0, 22 / 255.0, 22 / 255.0, 1.0))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor((16 / 255.0, 16 / 255.0, 16 / 255.0, 1.0))

        ax.set_xlim(x_range)
        # Match viewer convention where Y axis is visually flipped.
        ax.set_ylim((float(y_range[1]), float(y_range[0])))
        ax.set_zlim(z_range)
        ax.set_xlabel("X", color="white", fontsize=7)
        ax.set_ylabel("Y", color="white", fontsize=7)
        ax.set_zlabel("Z", color="white", fontsize=7)
        ax.tick_params(axis="x", colors="white", labelsize=6)
        ax.tick_params(axis="y", colors="white", labelsize=6)
        ax.tick_params(axis="z", colors="white", labelsize=6)
        ax.set_title("3D Trajectory", color="white", fontsize=9, pad=6)
        ax.view_init(elev=24, azim=-58)
        ax.grid(True, alpha=0.25)

        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_facecolor((0.08, 0.08, 0.08, 0.85))
            pane.set_edgecolor((0.55, 0.55, 0.55, 0.7))

        _draw_court_lines_3d(ax, x_range, y_range)

        if camera_positions:
            color_map = {"1": "#2ca02c", "2": "#ff8c00"}
            for cam_id in sorted(camera_positions.keys()):
                p = np.asarray(camera_positions[cam_id], dtype=float).reshape(-1)
                if p.size < 3 or not np.all(np.isfinite(p[:3])):
                    continue
                ax.scatter([p[0]], [p[1]], [p[2]], marker="^", c=color_map.get(str(cam_id), "#bbbbbb"), s=28)
                ax.text(float(p[0]), float(p[1]), float(p[2]) + 0.08, f"Cam{cam_id}", color=color_map.get(str(cam_id), "#bbbbbb"), fontsize=6)

        line3d, = ax.plot([], [], [], color="#00b7ff", lw=1.8, alpha=0.95)
        dot3d = ax.scatter([], [], [], c="#00ffff", s=38)
        fig.tight_layout(pad=0.2)

        return {
            "fig": fig,
            "ax": ax,
            "line3d": line3d,
            "dot3d": dot3d,
            "panel_w": int(panel_w),
            "panel_h": int(panel_h),
        }
    except Exception:
        return None


def render_3d_panel_matplotlib(ctx, world_trail, world_point):
    if not ctx:
        return None
    try:
        line3d = ctx["line3d"]
        dot3d = ctx["dot3d"]
        fig = ctx["fig"]

        if world_trail:
            tx = [float(p[0]) for p in world_trail[-TRAIL_LENGTH_3D:]]
            ty = [float(p[1]) for p in world_trail[-TRAIL_LENGTH_3D:]]
            tz = [float(p[2]) for p in world_trail[-TRAIL_LENGTH_3D:]]
            line3d.set_data(tx, ty)
            line3d.set_3d_properties(tz)
        else:
            line3d.set_data([], [])
            line3d.set_3d_properties([])

        if world_point is not None:
            dot3d._offsets3d = ([float(world_point[0])], [float(world_point[1])], [float(world_point[2])])
        else:
            dot3d._offsets3d = ([], [], [])

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        panel_rgb = cv2.cvtColor(buf, cv2.COLOR_RGBA2RGB)
        panel_bgr = cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR)
        if panel_bgr.shape[1] != ctx["panel_w"] or panel_bgr.shape[0] != ctx["panel_h"]:
            panel_bgr = cv2.resize(panel_bgr, (ctx["panel_w"], ctx["panel_h"]), interpolation=cv2.INTER_AREA)
        return panel_bgr
    except Exception:
        return None


def build_3d_panel(panel_w, panel_h, world_trail, world_point, x_range, y_range, z_range):
    panel = np.full((panel_h, panel_w, 3), 22, dtype=np.uint8)
    _draw_panel_title(panel, "3D Trajectory")
    map_point = _make_iso_mapper(panel_w, panel_h, x_range, y_range, z_range)
    x_min, x_max = [float(v) for v in x_range]
    y_min, y_max = [float(v) for v in y_range]
    z_min, z_max = [float(v) for v in z_range]

    # Draw field box and verticals.
    p000 = map_point(x_min, y_min, z_min)
    p100 = map_point(x_max, y_min, z_min)
    p110 = map_point(x_max, y_max, z_min)
    p010 = map_point(x_min, y_max, z_min)
    p001 = map_point(x_min, y_min, z_max)
    p101 = map_point(x_max, y_min, z_max)
    p111 = map_point(x_max, y_max, z_max)
    p011 = map_point(x_min, y_max, z_max)
    cv2.polylines(panel, [np.array([p000, p100, p110, p010], dtype=np.int32)], isClosed=True, color=(90, 90, 90), thickness=1)
    cv2.polylines(panel, [np.array([p001, p101, p111, p011], dtype=np.int32)], isClosed=True, color=(60, 60, 60), thickness=1)
    for a, b in [(p000, p001), (p100, p101), (p110, p111), (p010, p011)]:
        cv2.line(panel, a, b, (65, 65, 65), 1)

    if world_trail:
        pts = [map_point(p[0], p[1], p[2]) for p in world_trail[-TRAIL_LENGTH_3D:]]
        if len(pts) >= 2:
            cv2.polylines(panel, [np.asarray(pts, dtype=np.int32)], isClosed=False, color=(255, 200, 0), thickness=2)

    if world_point is not None:
        px, py = map_point(world_point[0], world_point[1], world_point[2])
        cv2.circle(panel, (px, py), 8, (0, 255, 255), -1)
        cv2.circle(panel, (px, py), 13, (255, 0, 255), 2)
        cv2.putText(
            panel,
            f"X={world_point[0]:.2f}  Y={world_point[1]:.2f}  Z={world_point[2]:.2f}",
            (10, panel_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            panel,
            "No 3D point",
            (10, panel_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 180, 255),
            1,
            cv2.LINE_AA,
        )
    return panel


def compose_split_frame(video_frame, court_panel, panel_3d, layout, out_w, out_h):
    canvas = np.full((out_h, out_w, 3), 20, dtype=np.uint8)
    m = int(layout["margin"])
    g = int(layout["gap"])
    top_h = int(layout["top_h"])
    video_w = int(layout["video_w"])
    panel_w = int(layout["panel_w"])
    panel_h = int(layout["panel_h"])
    bottom_y = int(layout["bottom_y"])

    video_block, _, _, _ = resize_with_letterbox(video_frame, video_w, top_h, bg_color=(18, 18, 18))
    canvas[m : m + top_h, m : m + video_w] = video_block

    if court_panel is None:
        court_panel = np.full((panel_h, panel_w, 3), 25, dtype=np.uint8)
    if panel_3d is None:
        panel_3d = np.full((panel_h, panel_w, 3), 25, dtype=np.uint8)
    if court_panel.shape[:2] != (panel_h, panel_w):
        court_panel = cv2.resize(court_panel, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    if panel_3d.shape[:2] != (panel_h, panel_w):
        panel_3d = cv2.resize(panel_3d, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    x_left = m
    x_right = m + panel_w + g
    canvas[bottom_y : bottom_y + panel_h, x_left : x_left + panel_w] = court_panel
    canvas[bottom_y : bottom_y + panel_h, x_right : x_right + panel_w] = panel_3d
    return canvas


def annotate_camera_video(
    camera_number,
    camera_info,
    hom_cam_to_court,
    detections_by_frame,
    points_3d_by_cam1_frame,
    cam2_shift,
    frame_shift_to_3d,
    z_sign,
    court_img,
    x_range,
    y_range,
    z_range,
    camera_positions=None,
    frame_start_hint=0,
    frame_end_hint=None,
):
    video_path = find_video_file(camera_number)
    if video_path is None:
        log(f"Video not found for camera {camera_number}. Skipping.", level="WARN")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log(f"Failed to open video for camera {camera_number}: {video_path}", level="ERROR")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    layout = build_split_layout(frame_w, frame_h, ANNO_COURT_OVERLAY_SCALE)
    if int(ANNO_START_FRAME) > 0:
        start_frame = max(0, int(ANNO_START_FRAME))
    else:
        start_frame = max(0, int(frame_start_hint))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    if frame_end_hint is None:
        max_end_frame = max(0, total_frames - 1)
    else:
        max_end_frame = min(max(0, total_frames - 1), max(0, int(frame_end_hint)))

    os.makedirs(ANNO_OUTPUT_DIR, exist_ok=True)
    stem = sanitize_name(os.path.splitext(os.path.basename(video_path))[0])
    suffix = ""
    if start_frame > 0:
        suffix += f"_from{start_frame}"
    if int(ANNO_MAX_FRAMES) > 0:
        suffix += f"_first{ANNO_MAX_FRAMES}f"
    out_path = os.path.join(ANNO_OUTPUT_DIR, f"annotated_cam{camera_number}_{stem}{suffix}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*ANNO_VIDEO_CODEC)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        cap.release()
        log(f"Failed to open output writer: {out_path}", level="ERROR")
        return None

    remaining = max(0, total_frames - start_frame)
    span_from_hints = max(0, max_end_frame - start_frame + 1)
    frames_target = min(remaining, span_from_hints if span_from_hints > 0 else remaining)
    if int(ANNO_MAX_FRAMES) > 0:
        frames_target = min(frames_target, int(ANNO_MAX_FRAMES))
    log(
        f"Annotating cam{camera_number} | input={video_path} | output={out_path} | "
        f"fps={fps:.3f} | size=({frame_w}x{frame_h}) | total_frames={total_frames} | "
        f"start_frame={start_frame} | end_frame={max_end_frame} | target_frames={frames_target} | "
        f"frame_shift_to_3d={frame_shift_to_3d} | cam2_shift_hint={cam2_shift} | "
        f"split(top_h={layout['top_h']}, panel={layout['panel_w']}x{layout['panel_h']})"
    )

    last_world = None
    last_world_frame = None
    if ANNO_USE_LAST_KNOWN_3D:
        last_world, last_world_frame = latest_world_point_for_3d_frame(
            points_3d_by_cam1_frame, start_frame + int(frame_shift_to_3d)
        )
        if last_world is not None:
            log(
                f"cam{camera_number} warm-start hold point at 3d_frame={last_world_frame} "
                f"for requested start_frame={start_frame}"
            )

    stats = {
        "frames_processed": 0,
        "frames_with_world_3d": 0,
        "frames_with_held_3d": 0,
        "frames_with_no_3d": 0,
        "frames_with_2d_detection": 0,
        "frames_with_2d_video_point": 0,
        "frames_with_3d_onscreen": 0,
        "frames_with_3d_offscreen": 0,
        "frames_with_3d_fallback_to_2d": 0,
    }
    video_trail = []
    world_trail = []
    court_trail = []
    plot3d_ctx = create_3d_plot_context(
        panel_w=layout["panel_w"],
        panel_h=layout["panel_h"],
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
        camera_positions=camera_positions,
    )
    if plot3d_ctx is None:
        log("Matplotlib 3D panel initialization failed; using fallback 3D renderer.", level="WARN")

    while stats["frames_processed"] < frames_target:
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx > max_end_frame:
            break
        stats["frames_processed"] += 1

        use_raw_video_overlay = bool(ANNO_FORCE_RAW_VIDEO_OVERLAY) or (not ANNO_USE_UNDISTORTED_VIEW)
        if use_raw_video_overlay:
            frame_view = frame.copy()
        elif ANNO_USE_UNDISTORTED_VIEW:
            frame_view = cv2.undistort(frame, camera_info.mtx, camera_info.dist, None, camera_info.newcameramtx)
        else:
            frame_view = frame.copy()

        det_pt = detections_by_frame.get(frame_idx)
        det_pt_video = triangulation_point_to_video_pixel(det_pt, camera_info)
        det_pt_draw = det_pt_video if use_raw_video_overlay else det_pt
        if det_pt is not None:
            stats["frames_with_2d_detection"] += 1
        if det_pt_draw is not None and point_inside_image(det_pt_draw, frame_w, frame_h):
            stats["frames_with_2d_video_point"] += 1
            u, v = int(round(det_pt_draw[0])), int(round(det_pt_draw[1]))
            video_trail.append((u, v))
            video_trail[:] = video_trail[-VIDEO_TRAIL_LENGTH:]
            if len(video_trail) >= 2:
                pts = np.asarray(video_trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame_view, [pts], isClosed=False, color=(255, 170, 0), thickness=2)
            if ANNO_DRAW_2D_DETECTION:
                cv2.circle(frame_view, (u, v), 6, (0, 255, 255), -1)
                cv2.putText(frame_view, "ball", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        else:
            video_trail[:] = video_trail[-VIDEO_TRAIL_LENGTH:]

        frame_3d_idx = int(frame_idx + int(frame_shift_to_3d))
        world_pt = first_valid_3d_point(points_3d_by_cam1_frame.get(frame_3d_idx, []))
        world_source = "none"
        if world_pt is not None:
            last_world = world_pt.copy()
            last_world_frame = int(frame_3d_idx)
            world_source = "3d"
            stats["frames_with_world_3d"] += 1
        elif ANNO_USE_LAST_KNOWN_3D and last_world is not None:
            world_pt = last_world.copy()
            world_source = "hold"
            stats["frames_with_held_3d"] += 1
        else:
            stats["frames_with_no_3d"] += 1

        display_pt = None
        model_pt = None
        height = None
        court_pt = None
        world_pt_panel = None
        marker_source = "none"

        # Match viewer logic: update court path directly from 2D detection each frame.
        if det_pt is not None and hom_cam_to_court is not None:
            cpt_pixel = project_point_to_court_pixel(det_pt, hom_cam_to_court)
            if cpt_pixel is not None:
                court_pt = np.asarray(cpt_pixel, dtype=np.float32)
                court_trail.append(court_pt.copy())
                court_trail[:] = court_trail[-TRAIL_LENGTH_COURT:]

        if world_pt is not None:
            model_pt = project_world_to_model(camera_info, world_pt)
            projected_pt = project_world_to_distorted(camera_info, world_pt) if use_raw_video_overlay else model_pt

            height = max(0.0, z_sign * float(world_pt[2]))
            world_pt_panel = np.asarray([float(world_pt[0]), float(world_pt[1]), float(height)], dtype=float)
            if np.all(np.isfinite(world_pt_panel)):
                world_trail.append(world_pt_panel)
                world_trail[:] = world_trail[-TRAIL_LENGTH_3D:]
            # Viewer-like behavior: prefer observed 2D detection location for on-video marker.
            if det_pt_draw is not None and point_inside_image(det_pt_draw, frame_w, frame_h):
                display_pt = det_pt_draw
                marker_source = "detection_2d"
            elif point_inside_image(projected_pt, frame_w, frame_h):
                stats["frames_with_3d_onscreen"] += 1
                display_pt = projected_pt
                marker_source = "projected_3d"
            else:
                stats["frames_with_3d_offscreen"] += 1

            if display_pt is not None:
                px, py = int(display_pt[0]), int(display_pt[1])
                cv2.circle(frame_view, (px, py), 10, (255, 0, 255), -1)
                cv2.circle(frame_view, (px, py), 20, (0, 255, 255), 2)
                cv2.line(frame_view, (px - 24, py), (px + 24, py), (0, 255, 255), 2)
                cv2.line(frame_view, (px, py - 24), (px, py + 24), (0, 255, 255), 2)
                cv2.putText(
                    frame_view,
                    f"3D H={height:.2f}m",
                    (px + 14, max(20, py - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # Main text.
        cv2.putText(
            frame_view,
            f"Cam {camera_number} | frame={frame_idx} | 3d_frame={frame_3d_idx} (shift={frame_shift_to_3d:+d})",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if world_pt is not None:
            hold_age = (frame_3d_idx - last_world_frame) if (last_world_frame is not None and world_source == "hold") else 0
            world_label = f"source={world_source}" if world_source == "3d" else f"source=hold({hold_age}f)"
            status = marker_source.upper() if marker_source != "none" else "NO_MARKER"
            cv2.putText(
                frame_view,
                f"H={height:.2f}m | 3D=({world_pt[0]:.2f}, {world_pt[1]:.2f}, {world_pt[2]:.2f}) | {world_label} | {status}",
                (14, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame_view,
                "3D unavailable",
                (14, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        court_panel = build_court_panel(
            court_img=court_img,
            panel_w=layout["panel_w"],
            panel_h=layout["panel_h"],
            court_point_xy=court_pt,
            court_trail_xy=court_trail,
            height_value=height,
        )
        panel_3d = render_3d_panel_matplotlib(plot3d_ctx, world_trail, world_pt_panel)
        if panel_3d is None:
            panel_3d = build_3d_panel(
                panel_w=layout["panel_w"],
                panel_h=layout["panel_h"],
                world_trail=world_trail,
                world_point=world_pt_panel,
                x_range=x_range,
                y_range=y_range,
                z_range=z_range,
            )
        frame_out = compose_split_frame(
            video_frame=frame_view,
            court_panel=court_panel,
            panel_3d=panel_3d,
            layout=layout,
            out_w=frame_w,
            out_h=frame_h,
        )
        writer.write(frame_out)

        if stats["frames_processed"] % max(1, ANNO_LOG_EVERY_N_FRAMES) == 0:
            log(
                f"cam{camera_number} progress: {stats['frames_processed']}/{frames_target} | "
                f"3d={stats['frames_with_world_3d']} hold={stats['frames_with_held_3d']} "
                f"no3d={stats['frames_with_no_3d']} on={stats['frames_with_3d_onscreen']} off={stats['frames_with_3d_offscreen']} "
                f"2d={stats['frames_with_2d_video_point']} fallback={stats['frames_with_3d_fallback_to_2d']}"
            )

    cap.release()
    writer.release()
    if plot3d_ctx is not None:
        try:
            plt.close(plot3d_ctx["fig"])
        except Exception:
            pass

    log(
        f"Saved cam{camera_number} annotated video: {out_path} | "
        f"frames={stats['frames_processed']} | 3d={stats['frames_with_world_3d']} | "
        f"hold={stats['frames_with_held_3d']} | no3d={stats['frames_with_no_3d']} | "
        f"2d_det={stats['frames_with_2d_detection']} | 2d_on={stats['frames_with_2d_video_point']} | "
        f"3d_onscreen={stats['frames_with_3d_onscreen']} | 3d_offscreen={stats['frames_with_3d_offscreen']} | "
        f"fallback_2d={stats['frames_with_3d_fallback_to_2d']}"
    )
    return out_path


def run():
    log(
        "Annotation config | "
        f"undistorted_view={ANNO_USE_UNDISTORTED_VIEW} | draw_2d_detection={ANNO_DRAW_2D_DETECTION} | "
        f"force_raw_video_overlay={ANNO_FORCE_RAW_VIDEO_OVERLAY} | "
        f"use_last_known_3d={ANNO_USE_LAST_KNOWN_3D} | start_frame={ANNO_START_FRAME} | max_frames={ANNO_MAX_FRAMES} | "
        f"court_overlay_scale={ANNO_COURT_OVERLAY_SCALE} | "
        f"log_every={ANNO_LOG_EVERY_N_FRAMES} | output_dir={ANNO_OUTPUT_DIR}"
    )

    points_3d_path = resolve_3d_points_file()
    if points_3d_path is None:
        raise FileNotFoundError("3D points file not found. Run saveTriangulations.py first.")

    with open(points_3d_path, "rb") as f:
        points_3d_raw = pickle.load(f)
    points_3d = normalize_3d_points(points_3d_raw)
    nonempty_frames = sorted([f for f, pts in points_3d.items() if pts])
    cam2_shift = load_cam2_shift(points_3d_path)
    log(f"Using 3D points: {points_3d_path}")
    if "smoothed" in os.path.basename(points_3d_path).lower():
        log("3D source is smoothed trajectory file.")
    else:
        log("3D source is raw trajectory file (smoothed file not found).", level="WARN")
    log(f"Using cam2 shift for timeline mapping: {cam2_shift}")
    log(
        f"3D frames with points: {len(nonempty_frames)}"
        + (f" | first={nonempty_frames[:5]} | last={nonempty_frames[-5:]}" if nonempty_frames else "")
    )

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    homography_infos = load_pickle(PATH_HOMOGRAPHY_MATRIX)
    z_sign = infer_z_sign(camera_infos)
    camera_positions = get_camera_positions_for_plot(camera_infos, z_sign)
    x_range, y_range, z_range = infer_world_ranges(points_3d, z_sign)
    log(f"Height sign factor (from camera pose convention): {z_sign:+.1f}")
    log(
        f"3D panel ranges | X=({x_range[0]:.2f},{x_range[1]:.2f}) "
        f"Y=({y_range[0]:.2f},{y_range[1]:.2f}) Z=({z_range[0]:.2f},{z_range[1]:.2f})"
    )
    if camera_positions:
        cam_pos_txt = ", ".join(
            [f"{k}=({float(v[0]):.2f},{float(v[1]):.2f},{float(v[2]):.2f})" for k, v in sorted(camera_positions.items())]
        )
        log(f"3D panel camera markers: {cam_pos_txt}")

    court_image_path = ANNO_COURT_IMAGE_PATH if ANNO_COURT_IMAGE_PATH else PATH_COURT
    court_img = cv2.imread(court_image_path) if os.path.exists(court_image_path) else None
    if court_img is None:
        log(f"Court image not found or unreadable at: {court_image_path}. Overlay will be skipped.", level="WARN")
    else:
        log(f"Using court image: {court_image_path}")

    outputs = []
    for camera_number in VALID_CAMERA_NUMBERS:
        cam_info, _ = take_info_camera(camera_number, camera_infos)
        if cam_info is None:
            log(f"Calibration missing for camera {camera_number}. Skipping.", level="WARN")
            continue
        if getattr(cam_info, "extrinsic_matrix", None) is None:
            log(f"Extrinsic matrix missing for camera {camera_number}. Run extrinsics.py first.", level="WARN")
            continue

        det_file = find_latest_detection_file(camera_number)
        detections_by_frame = {}
        det_start = 0
        det_end = max(0, int(nonempty_frames[-1]) if nonempty_frames else 0)
        if det_file is not None:
            with open(det_file, "rb") as f:
                raw_det = pickle.load(f)
            detections_by_frame, det_start, det_end = extract_detections(raw_det, camera_number)
            log(
                f"Using detections for cam{camera_number}: {det_file} | "
                f"frames={len(detections_by_frame)} | range=[{det_start}, {det_end}]"
            )
        else:
            log(f"No detection file found for cam{camera_number}. 2D markers will be skipped.", level="WARN")

        frame_shift_to_3d, overlap_frames = estimate_frame_shift_to_3d(detections_by_frame, points_3d)
        if overlap_frames <= 0 and int(camera_number) != 1 and int(cam2_shift) != 0:
            frame_shift_to_3d = int(cam2_shift)
            log(
                f"cam{camera_number} fallback to cam2_shift={cam2_shift} because overlap-based shift has 0 overlap.",
                level="WARN",
            )
        log(
            f"cam{camera_number} 3D alignment shift={frame_shift_to_3d:+d} frame(s), "
            f"overlap={overlap_frames} frame(s)"
        )

        H_cam_to_court = load_homography_to_court(camera_number, homography_infos)
        if H_cam_to_court is None:
            log(f"Homography cam{camera_number}->court not found. Court marker may be unavailable.", level="WARN")

        out = annotate_camera_video(
            camera_number=camera_number,
            camera_info=cam_info,
            hom_cam_to_court=H_cam_to_court,
            detections_by_frame=detections_by_frame,
            points_3d_by_cam1_frame=points_3d,
            cam2_shift=cam2_shift,
            frame_shift_to_3d=frame_shift_to_3d,
            z_sign=z_sign,
            court_img=court_img,
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            camera_positions=camera_positions,
            frame_start_hint=det_start,
            frame_end_hint=det_end,
        )
        if out is not None:
            outputs.append(out)

    if outputs:
        log("Annotation finished. Output files:")
        for p in outputs:
            log(f"  {p}")
    else:
        log("No annotated videos were produced.", level="WARN")


if __name__ == "__main__":
    run()
