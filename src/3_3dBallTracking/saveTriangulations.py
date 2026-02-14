#saveTriangulations.py
import glob
import os
import re
import sys
import cv2
import pickle
import json
import numpy as np
import importlib.util

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *  # noqa: F403
from utils.config import *  # noqa: F403

# PowerShell quick config (optional):
#   $env:TRI_AUTO_ESTIMATE_FRAME_OFFSET="0"  # 1 = auto estimate cam2 frame shift
#   $env:TRI_MANUAL_FRAME_OFFSET_CAM2=""     # e.g. "5" overrides auto shift
#   $env:TRI_MAX_FRAME_SHIFT="5"
#   $env:TRI_LOG_EVERY_N_FRAMES="200"
#   $env:TRI_VERBOSE_FRAME_LOG="0"           # 1 = log every frame
#   $env:TRI_WRITE_REPORT="1"                # save *_report.json
#   $env:TRI_SHIFT_TOPK="5"
#   $env:TRI_MAX_REJECTED_SAMPLES="10"
#   $env:TRI_ENABLE_MONO_FALLBACK="1"        # 1 = use one-camera fallback when stereo is missing
#   $env:TRI_MONO_PREFERRED_CAMERA="1"       # 1 or 2
#   $env:TRI_MONO_MAX_Z="6.0"                # clamp estimated mono Z to [0, TRI_MONO_MAX_Z]
#   $env:TRI_MONO_CONF_DECAY_FRAMES="20"     # confidence decays with distance from last stereo point
#   $env:TRI_MONO_SAVE_FLAGS="1"             # save per-frame confidence/source flags json
#   $env:TRI_MONO_USE_GRAVITY="1"            # 1 = apply gravity in mono Z estimate
#   $env:TRI_MONO_GRAVITY_MPS2="9.81"        # gravity magnitude (m/s^2)
#   $env:TRI_MONO_FPS="25.0"                 # frame rate used for mono physics
#   $env:TRI_MONO_MAX_VZ_MPS="20.0"          # clamp |vertical speed| in mono estimate
#   $env:TRI_MONO_SOFT_LAND_EPS="0.03"       # small Z snaps to 0.0





os.environ["TRI_AUTO_ESTIMATE_FRAME_OFFSET"] = os.environ.get("TRI_AUTO_ESTIMATE_FRAME_OFFSET", "0")
os.environ["TRI_MANUAL_FRAME_OFFSET_CAM2"] = os.environ.get("TRI_MANUAL_FRAME_OFFSET_CAM2", "")
os.environ["TRI_MAX_FRAME_SHIFT"] = os.environ.get("TRI_MAX_FRAME_SHIFT", "10")
os.environ["TRI_LOG_EVERY_N_FRAMES"] = os.environ.get("TRI_LOG_EVERY_N_FRAMES", "200")
os.environ["TRI_VERBOSE_FRAME_LOG"] = os.environ.get("TRI_VERBOSE_FRAME_LOG", "0")
os.environ["TRI_WRITE_REPORT"] = os.environ.get("TRI_WRITE_REPORT", "1")
os.environ["TRI_SHIFT_TOPK"] = os.environ.get("TRI_SHIFT_TOPK", "5")
os.environ["TRI_MAX_REJECTED_SAMPLES"] = os.environ.get("TRI_MAX_REJECTED_SAMPLES", "20")
os.environ["TRI_ENABLE_MONO_FALLBACK"] = os.environ.get("TRI_ENABLE_MONO_FALLBACK", "1")
os.environ["TRI_MONO_PREFERRED_CAMERA"] = os.environ.get("TRI_MONO_PREFERRED_CAMERA", "1")
os.environ["TRI_MONO_MAX_Z"] = os.environ.get("TRI_MONO_MAX_Z", "6.0")
os.environ["TRI_MONO_CONF_DECAY_FRAMES"] = os.environ.get("TRI_MONO_CONF_DECAY_FRAMES", "20")
os.environ["TRI_MONO_SAVE_FLAGS"] = os.environ.get("TRI_MONO_SAVE_FLAGS", "1")
os.environ["TRI_MONO_USE_GRAVITY"] = os.environ.get("TRI_MONO_USE_GRAVITY", "1")
os.environ["TRI_MONO_GRAVITY_MPS2"] = os.environ.get("TRI_MONO_GRAVITY_MPS2", "9.81")
os.environ["TRI_MONO_FPS"] = os.environ.get("TRI_MONO_FPS", "25.0")
os.environ["TRI_MONO_MAX_VZ_MPS"] = os.environ.get("TRI_MONO_MAX_VZ_MPS", "20.0")
os.environ["TRI_MONO_SOFT_LAND_EPS"] = os.environ.get("TRI_MONO_SOFT_LAND_EPS", "0.03")

# Compatibility shim for pickled CameraInfo class path "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

camerasInfo = load_pickle(PATH_CALIBRATION_MATRIX)
cam = {}
for n in VALID_CAMERA_NUMBERS:
    info, _ = take_info_camera(n, camerasInfo)
    cam[n] = info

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


AUTO_ESTIMATE_FRAME_OFFSET = env_flag("TRI_AUTO_ESTIMATE_FRAME_OFFSET", default=False)
MAX_FRAME_SHIFT = int(os.environ.get("TRI_MAX_FRAME_SHIFT", "5"))
MANUAL_FRAME_OFFSET_CAM2 = env_optional_int("TRI_MANUAL_FRAME_OFFSET_CAM2", default=None)
MAX_SHIFT_EVAL_SAMPLES = 5
WORLD_X_BOUNDS = (0.0, 55.0)
WORLD_Y_BOUNDS = (0.0, 35.0)
# Keep lower Z slightly below zero because camera-pose convention can yield mirrored
# but internally consistent trajectories before visualization sign correction.
WORLD_Z_BOUNDS = (-3.0, 15.0)
FILTER_OUTLIER_3D_POINTS = True
TRI_LOG_EVERY_N_FRAMES = int(os.environ.get("TRI_LOG_EVERY_N_FRAMES", "200"))
TRI_VERBOSE_FRAME_LOG = os.environ.get("TRI_VERBOSE_FRAME_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
TRI_WRITE_REPORT = os.environ.get("TRI_WRITE_REPORT", "1").strip().lower() in {"1", "true", "yes", "on"}
TRI_SHIFT_TOPK = int(os.environ.get("TRI_SHIFT_TOPK", "5"))
TRI_MAX_REJECTED_SAMPLES = int(os.environ.get("TRI_MAX_REJECTED_SAMPLES", "10"))
TRI_ENABLE_MONO_FALLBACK = env_flag("TRI_ENABLE_MONO_FALLBACK", default=True)
TRI_MONO_PREFERRED_CAMERA = env_optional_int("TRI_MONO_PREFERRED_CAMERA", default=1)
if TRI_MONO_PREFERRED_CAMERA not in {1, 2}:
    TRI_MONO_PREFERRED_CAMERA = 1
TRI_MONO_MAX_Z = max(0.0, env_float("TRI_MONO_MAX_Z", 6.0))
TRI_MONO_CONF_DECAY_FRAMES = max(1, int(env_optional_int("TRI_MONO_CONF_DECAY_FRAMES", default=20)))
TRI_MONO_SAVE_FLAGS = env_flag("TRI_MONO_SAVE_FLAGS", default=True)
TRI_MONO_USE_GRAVITY = env_flag("TRI_MONO_USE_GRAVITY", default=True)
TRI_MONO_GRAVITY_MPS2 = max(0.0, env_float("TRI_MONO_GRAVITY_MPS2", 9.81))
TRI_MONO_FPS = max(1.0, env_float("TRI_MONO_FPS", 25.0))
TRI_MONO_MAX_VZ_MPS = max(0.1, env_float("TRI_MONO_MAX_VZ_MPS", 20.0))
TRI_MONO_SOFT_LAND_EPS = max(0.0, env_float("TRI_MONO_SOFT_LAND_EPS", 0.03))


def log(message, level="INFO"):
    print(f"[{level}] {message}")


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def to_legacy_data_path(path_value):
    normalized = path_value.replace("\\", "/")
    normalized = normalized.replace("/src/data/", "/data/")
    log(f"Legacy path fallback: {path_value} -> {normalized}", level="DEBUG")
    return os.path.normpath(normalized)


def candidate_detection_dirs():
    # Keep legacy windows path as fallback.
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
        log(f"Searching detection files in: {d} | pattern: {pattern}", level="DEBUG")
        if not os.path.isdir(d):
            continue
        candidates.extend(glob.glob(os.path.join(d, pattern)))
        legacy = os.path.join(d, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)

    if not candidates:
        return None
    candidates = sorted(candidates, key=os.path.getmtime, reverse=True)
    log(f"Candidate detection files for camera {camera_number}: {len(candidates)}")
    for candidate in candidates:
        if file_has_camera_detections(candidate, camera_number):
            log(f"Selected detection file for camera {camera_number}: {candidate}")
            return candidate
    return None


def file_has_camera_detections(file_path, camera_number):
    data = load_existing_detections(file_path)
    if not isinstance(data, dict):
        return False

    if isinstance(data.get("detections"), dict):
        cam_num = data.get("camera_number")
        if cam_num is None:
            return True
        try:
            return int(cam_num) == int(camera_number)
        except (TypeError, ValueError):
            return False

    cam_blob = data.get(str(camera_number), None)
    if not isinstance(cam_blob, dict) or not cam_blob:
        return False

    for value in cam_blob.values():
        if isinstance(value, dict) and len(value) > 0:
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
        normalized[frame_idx] = v
    return normalized


def extract_camera_detections(raw_obj, camera_number):
    # New format from saveDetections.py
    if isinstance(raw_obj, dict) and isinstance(raw_obj.get("detections"), dict):
        return normalize_frame_dict(raw_obj["detections"]), raw_obj.get("video_name", "unknown")

    # Legacy nested format: {"1": {"1": {frame: point}, ...}, "2": ...}
    if isinstance(raw_obj, dict):
        cam_key = str(camera_number)
        cam_blob = raw_obj.get(cam_key, None)
        if isinstance(cam_blob, dict):
            merged = {}
            for maybe_action_data in cam_blob.values():
                if isinstance(maybe_action_data, dict):
                    merged.update(maybe_action_data)
            return normalize_frame_dict(merged), f"legacy_cam{camera_number}"

    return {}, f"cam{camera_number}_unknown"


def triangulate(cam1, cam2, point2d1, point2d2):
    proj1 = get_projection_matrix(cam1)
    proj2 = get_projection_matrix(cam2)
    point2d1 = np.array([point2d1], dtype=np.float32)
    point2d2 = np.array([point2d2], dtype=np.float32)
    point4d = cv2.triangulatePoints(proj1, proj2, point2d1.T, point2d2.T)
    point3d = cv2.convertPointsFromHomogeneous(point4d.T)[0][0]
    return point3d


def parse_point(value):
    """
    Accepts multiple detection formats and returns (x, y) or None.
    Supported:
      - tuple/list (x, y)
      - list with one detection (x_center, y_center, w, h, conf)
      - None
    """
    if value is None:
        return None

    if not isinstance(value, (tuple, list)):
        return None

    # Legacy camera2 format: [[x, y, w, h, conf]]
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return int(value[0][0]), int(value[0][1])

    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return int(value[0]), int(value[1])

    return None


def non_none_frame_indices(detections_by_frame):
    return {int(f) for f, v in detections_by_frame.items() if parse_point(v) is not None}


def is_plausible_3d(point3d):
    x, y, z = float(point3d[0]), float(point3d[1]), float(point3d[2])
    return (
        WORLD_X_BOUNDS[0] <= x <= WORLD_X_BOUNDS[1]
        and WORLD_Y_BOUNDS[0] <= y <= WORLD_Y_BOUNDS[1]
        and WORLD_Z_BOUNDS[0] <= z <= WORLD_Z_BOUNDS[1]
    )


def confidence_flag_from_score(score):
    s = float(score)
    if s >= 0.75:
        return "high"
    if s >= 0.5:
        return "medium"
    return "low"


def world_ground_intersection_from_image(camera_info, point2d, ground_z=0.0):
    """
    Back-project one image point to the world plane z=ground_z.
    Detection points in this pipeline are already in undistorted/full-frame coordinates
    compatible with newcameramtx.
    """
    if camera_info is None or point2d is None:
        return None
    E = getattr(camera_info, "extrinsic_matrix", None)
    K = getattr(camera_info, "newcameramtx", None)
    if E is None or K is None:
        return None

    e = np.asarray(E, dtype=float)
    k = np.asarray(K, dtype=float)
    if e.shape != (4, 4) or k.shape != (3, 3):
        return None

    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        return None

    u = float(point2d[0])
    v = float(point2d[1])
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
    ray_cam_norm = np.linalg.norm(ray_cam)
    if ray_cam_norm <= 1e-12:
        return None
    ray_cam = ray_cam / ray_cam_norm

    # extrinsic_matrix in this project is camera->world transform.
    R_cw = e[:3, :3]
    C_w = e[:3, 3]
    # Some calibration conventions here can flip the camera forward direction.
    # Try both ray signs and keep the nearest valid forward intersection.
    best = None
    for sign in (1.0, -1.0):
        ray_world = R_cw @ (sign * ray_cam)
        denom = float(ray_world[2])
        if abs(denom) < 1e-9:
            continue
        t = (float(ground_z) - float(C_w[2])) / denom
        if t <= 0.0:
            continue
        p = C_w + t * ray_world
        if not np.all(np.isfinite(p)):
            continue
        if best is None or t < best[0]:
            best = (float(t), p)

    if best is None:
        return None
    p = np.asarray(best[1], dtype=float)
    p[2] = float(ground_z)
    return p[:3]


def estimate_mono_z_and_confidence(frame_idx, mono_xy_ground, accepted_history, last_stereo_frame):
    """
    Estimate Z for mono fallback and return confidence metadata.
    """
    z_est = 0.0
    z_method = "zero"
    gravity_per_frame2 = 0.0
    if TRI_MONO_USE_GRAVITY and TRI_MONO_FPS > 1e-6:
        gravity_per_frame2 = float(TRI_MONO_GRAVITY_MPS2) / float(TRI_MONO_FPS * TRI_MONO_FPS)
    max_vz_per_frame = float(TRI_MONO_MAX_VZ_MPS) / float(TRI_MONO_FPS)

    if accepted_history:
        recent = accepted_history[-2:]
        if len(recent) >= 2:
            (f_prev, p_prev), (f_last, p_last) = recent[0], recent[1]
            df = int(f_last) - int(f_prev)
            dt_frames = max(1, int(frame_idx) - int(f_last))
            if df > 0:
                vz = (float(p_last[2]) - float(p_prev[2])) / float(df)
                vz = float(np.clip(vz, -max_vz_per_frame, max_vz_per_frame))
                z_est = float(p_last[2]) + vz * float(dt_frames)
                if gravity_per_frame2 > 0.0:
                    z_est -= 0.5 * float(gravity_per_frame2) * float(dt_frames * dt_frames)
                    z_method = "velocity_gravity"
                else:
                    z_method = "velocity"
            else:
                z_est = float(p_last[2])
                if gravity_per_frame2 > 0.0:
                    z_est -= 0.5 * float(gravity_per_frame2)
                    z_method = "carry_gravity"
                else:
                    z_method = "carry"
        else:
            f_last, p_last = recent[-1]
            dt_frames = max(1, int(frame_idx) - int(f_last))
            z_est = float(p_last[2])
            if gravity_per_frame2 > 0.0:
                z_est -= 0.5 * float(gravity_per_frame2) * float(dt_frames * dt_frames)
                z_method = "carry_gravity"
            else:
                z_method = "carry"

    z_est = max(0.0, min(float(TRI_MONO_MAX_Z), float(z_est)))
    if z_est <= float(TRI_MONO_SOFT_LAND_EPS):
        z_est = 0.0
    out = np.asarray([float(mono_xy_ground[0]), float(mono_xy_ground[1]), float(z_est)], dtype=float)

    score = 0.58
    if z_method == "velocity_gravity":
        score = 0.72
    elif z_method == "velocity":
        score = 0.68
    elif z_method == "carry_gravity":
        score = 0.60
    elif z_method == "carry":
        score = 0.53
    elif z_method == "zero":
        score = 0.42

    if last_stereo_frame is None:
        score -= 0.15
        frames_since_stereo = None
    else:
        frames_since_stereo = int(frame_idx) - int(last_stereo_frame)
        decay = min(0.35, max(0.0, float(max(0, frames_since_stereo)) / float(TRI_MONO_CONF_DECAY_FRAMES)) * 0.35)
        score -= decay

    # Penalize if fallback XY is outside expected field area.
    if not (
        WORLD_X_BOUNDS[0] <= out[0] <= WORLD_X_BOUNDS[1]
        and WORLD_Y_BOUNDS[0] <= out[1] <= WORLD_Y_BOUNDS[1]
    ):
        score -= 0.15

    score = max(0.05, min(0.85, float(score)))
    return out, score, confidence_flag_from_score(score), z_method, frames_since_stereo


def estimate_cam2_frame_shift(cam1_detections, cam2_detections, cam1_info, cam2_info, max_shift=MAX_FRAME_SHIFT):
    """
    Estimate frame shift for cam2 relative to cam1.
    Positive shift means: cam2_frame = cam1_frame - shift.
    """
    n1 = non_none_frame_indices(cam1_detections)
    n2 = non_none_frame_indices(cam2_detections)
    if not n1 or not n2:
        return 0, 0, 0, 0.0, []

    best_score = (-1, -1.0, -1, 0)  # plausible_count, plausible_ratio, overlap_count, -abs(shift)
    best_shift = 0
    shift_details = []
    for shift in range(-max_shift, max_shift + 1):
        overlap_frames = sorted(n1.intersection({f + shift for f in n2}))
        overlap_count = len(overlap_frames)
        shift_record = {
            "shift": int(shift),
            "overlap_non_none_frames": int(overlap_count),
            "evaluated_frames": 0,
            "triangulated_samples": 0,
            "plausible_samples": 0,
            "plausible_ratio": 0.0,
            "skipped_low_overlap": bool(overlap_count < 6),
        }
        if overlap_count < 6:
            shift_details.append(shift_record)
            continue

        if overlap_count > MAX_SHIFT_EVAL_SAMPLES:
            idx = np.linspace(0, overlap_count - 1, MAX_SHIFT_EVAL_SAMPLES).astype(int)
            eval_frames = [overlap_frames[i] for i in idx]
        else:
            eval_frames = overlap_frames
        shift_record["evaluated_frames"] = int(len(eval_frames))

        plausible_count = 0
        total_triangulated = 0
        for frame in eval_frames:
            p1 = parse_point(cam1_detections.get(frame))
            p2 = parse_point(cam2_detections.get(frame - shift))
            if p1 is None or p2 is None:
                continue
            point3d = triangulate(cam1_info, cam2_info, p1, p2)
            if not np.all(np.isfinite(point3d)):
                continue
            total_triangulated += 1
            if is_plausible_3d(point3d):
                plausible_count += 1

        shift_record["triangulated_samples"] = int(total_triangulated)
        shift_record["plausible_samples"] = int(plausible_count)
        if total_triangulated == 0:
            shift_details.append(shift_record)
            continue
        plausible_ratio = plausible_count / float(total_triangulated)
        shift_record["plausible_ratio"] = float(plausible_ratio)
        score = (plausible_count, plausible_ratio, overlap_count, -abs(shift))
        if score > best_score:
            best_score = score
            best_shift = shift
        shift_details.append(shift_record)

    return best_shift, best_score[2], best_score[0], best_score[1], shift_details


def update_point_range_stats(stats, point3d):
    px, py, pz = float(point3d[0]), float(point3d[1]), float(point3d[2])
    stats["x_min"] = px if stats["x_min"] is None else min(float(stats["x_min"]), px)
    stats["x_max"] = px if stats["x_max"] is None else max(float(stats["x_max"]), px)
    stats["y_min"] = py if stats["y_min"] is None else min(float(stats["y_min"]), py)
    stats["y_max"] = py if stats["y_max"] is None else max(float(stats["y_max"]), py)
    stats["z_min"] = pz if stats["z_min"] is None else min(float(stats["z_min"]), pz)
    stats["z_max"] = pz if stats["z_max"] is None else max(float(stats["z_max"]), pz)


def triangulate_full_video():
    os.makedirs(PATH_3D_DETECTIONS_04, exist_ok=True)
    log(
        "Triangulation config | "
        f"auto_shift={AUTO_ESTIMATE_FRAME_OFFSET} | manual_shift={MANUAL_FRAME_OFFSET_CAM2} | "
        f"max_shift={MAX_FRAME_SHIFT} | bounds_x={WORLD_X_BOUNDS} bounds_y={WORLD_Y_BOUNDS} bounds_z={WORLD_Z_BOUNDS} | "
        f"filter_outliers={FILTER_OUTLIER_3D_POINTS} | verbose_per_frame={TRI_VERBOSE_FRAME_LOG} | "
        f"mono_fallback={TRI_ENABLE_MONO_FALLBACK} preferred_cam={TRI_MONO_PREFERRED_CAMERA} "
        f"mono_max_z={TRI_MONO_MAX_Z} mono_gravity={TRI_MONO_USE_GRAVITY} "
        f"g={TRI_MONO_GRAVITY_MPS2} fps={TRI_MONO_FPS}"
    )

    cam1_file = find_latest_detection_file(1)
    cam2_file = find_latest_detection_file(2)
    if cam1_file is None and cam2_file is None:
        log("No detection files found for camera 1 or 2. Run saveDetections.py first.", level="ERROR")
        return

    detections_cam1, cam1_video = {}, "cam_1_unknown"
    detections_cam2, cam2_video = {}, "cam_2_unknown"
    if cam1_file is not None:
        raw_cam1 = load_existing_detections(cam1_file)
        detections_cam1, cam1_video = extract_camera_detections(raw_cam1, 1)
        log(f"Using camera 1 detections: {cam1_file}")
    else:
        log("Camera 1 detection file missing.", level="WARN")
    if cam2_file is not None:
        raw_cam2 = load_existing_detections(cam2_file)
        detections_cam2, cam2_video = extract_camera_detections(raw_cam2, 2)
        log(f"Using camera 2 detections: {cam2_file}")
    else:
        log("Camera 2 detection file missing.", level="WARN")

    log(f"Available 2D frames: cam1={len(detections_cam1)}, cam2={len(detections_cam2)}")
    non_none_cam1 = non_none_frame_indices(detections_cam1)
    non_none_cam2 = non_none_frame_indices(detections_cam2)
    log(f"Frames with non-null 2D detections: cam1={len(non_none_cam1)}, cam2={len(non_none_cam2)}")

    if not detections_cam1 and not detections_cam2:
        log("No usable detections loaded from camera files.", level="ERROR")
        return

    has_cam1_calib = (
        cam.get(1) is not None
        and getattr(cam[1], "extrinsic_matrix", None) is not None
        and getattr(cam[1], "newcameramtx", None) is not None
    )
    has_cam2_calib = (
        cam.get(2) is not None
        and getattr(cam[2], "extrinsic_matrix", None) is not None
        and getattr(cam[2], "newcameramtx", None) is not None
    )
    if not has_cam1_calib:
        log("Camera 1 calibration/extrinsic/newcameramtx missing.", level="WARN")
    if not has_cam2_calib:
        log("Camera 2 calibration/extrinsic/newcameramtx missing.", level="WARN")

    can_stereo = bool(detections_cam1 and detections_cam2 and has_cam1_calib and has_cam2_calib)
    if not can_stereo and not TRI_ENABLE_MONO_FALLBACK:
        log(
            "Stereo triangulation unavailable and mono fallback disabled. "
            "Enable TRI_ENABLE_MONO_FALLBACK=1 or provide both calibrated cameras.",
            level="ERROR",
        )
        return
    if not can_stereo and TRI_ENABLE_MONO_FALLBACK:
        log("Stereo unavailable. Running in mono fallback mode only.", level="WARN")

    shift_details = []
    if can_stereo:
        if MANUAL_FRAME_OFFSET_CAM2 is not None:
            cam2_shift = int(MANUAL_FRAME_OFFSET_CAM2)
            log(f"Using manual cam2 frame shift: {cam2_shift}")
        elif AUTO_ESTIMATE_FRAME_OFFSET:
            cam2_shift, overlap, plausible_n, plausible_ratio, shift_details = estimate_cam2_frame_shift(
                detections_cam1, detections_cam2, cam[1], cam[2]
            )
            log(
                f"Auto-estimated cam2 frame shift: {cam2_shift} "
                f"(non-none overlap={overlap}, plausible={plausible_n}, "
                f"plausible_ratio={plausible_ratio:.3f}, max_shift={MAX_FRAME_SHIFT})"
            )
            if shift_details:
                ranked = sorted(
                    shift_details,
                    key=lambda s: (
                        float(s.get("plausible_ratio", 0.0)),
                        int(s.get("plausible_samples", 0)),
                        int(s.get("overlap_non_none_frames", 0)),
                        -abs(int(s.get("shift", 0))),
                    ),
                    reverse=True,
                )
                log("Top frame-shift candidates:")
                for item in ranked[: max(1, TRI_SHIFT_TOPK)]:
                    log(
                        f"  shift={item['shift']:+d} | overlap={item['overlap_non_none_frames']} "
                        f"| eval={item['evaluated_frames']} | plausible="
                        f"{item['plausible_samples']}/{max(1, item['triangulated_samples'])} "
                        f"({item['plausible_ratio']:.3f})"
                    )
        else:
            cam2_shift = 0
            log("Cam2 frame shift disabled: using shift=0")
    else:
        cam2_shift = 0
        log("Stereo shift estimation skipped (stereo unavailable). Using cam2_shift=0.", level="WARN")

    cam2_frames_on_cam1_axis = {int(f) + cam2_shift for f in detections_cam2.keys()}
    if detections_cam1 and detections_cam2:
        common_frames = sorted(set(detections_cam1.keys()).intersection(cam2_frames_on_cam1_axis))
    elif detections_cam1:
        common_frames = sorted(int(f) for f in detections_cam1.keys())
    else:
        common_frames = sorted(int(f) for f in detections_cam2.keys())

    if not common_frames:
        log("No usable frame indices from detections.", level="ERROR")
        return

    frame_start, frame_end = int(common_frames[0]), int(common_frames[-1])
    overlap_non_none_shifted = len(non_none_cam1.intersection({int(f) + cam2_shift for f in non_none_cam2}))
    log(
        f"Triangulating full common range: frames {frame_start} -> {frame_end} "
        f"| frame_count={frame_end - frame_start + 1} | non_none_overlap_shifted={overlap_non_none_shifted}"
    )

    points_3d = {frame: [] for frame in range(frame_start, frame_end + 1)}
    frame_flags = {}
    accepted_history = []  # (frame_idx, np.array([x,y,z]))
    last_stereo_frame = None
    total_triangulated = 0
    stats = {
        "frames_processed": 0,
        "frames_missing_cam1_detection": 0,
        "frames_missing_cam2_detection": 0,
        "frames_with_both_detections": 0,
        "frames_skipped_nonfinite_3d": 0,
        "frames_filtered_outlier_bounds": 0,
        "frames_filtered_outlier_bounds_stereo": 0,
        "frames_filtered_outlier_bounds_mono": 0,
        "frames_triangulated": 0,
        "triangulated_points": 0,
        "frames_with_stereo_3d": 0,
        "frames_with_mono_fallback": 0,
        "frames_mono_fallback_no_source": 0,
        "frames_mono_projection_failed": 0,
        "frames_mono_conf_high": 0,
        "frames_mono_conf_medium": 0,
        "frames_mono_conf_low": 0,
        "x_min": None,
        "x_max": None,
        "y_min": None,
        "y_max": None,
        "z_min": None,
        "z_max": None,
    }
    rejected_out_of_bounds_samples = []

    for frame in range(frame_start, frame_end + 1):
        stats["frames_processed"] += 1
        p1 = parse_point(detections_cam1.get(frame))
        cam2_frame = frame - cam2_shift
        p2 = parse_point(detections_cam2.get(cam2_frame))
        has_p1 = p1 is not None
        has_p2 = p2 is not None
        if not has_p1:
            stats["frames_missing_cam1_detection"] += 1
            if TRI_VERBOSE_FRAME_LOG:
                log(f"Frame {frame}: skipped (missing cam1 detection)", level="DEBUG")
        if not has_p2:
            stats["frames_missing_cam2_detection"] += 1
            if TRI_VERBOSE_FRAME_LOG:
                log(
                    f"Frame {frame}: skipped (missing cam2 detection at shifted frame {cam2_frame})",
                    level="DEBUG",
                )
        if has_p1 and has_p2:
            stats["frames_with_both_detections"] += 1

        accepted_point = None
        accepted_source = None
        accepted_flag = None

        # 1) Stereo path (preferred).
        if can_stereo and has_p1 and has_p2:
            point3d = triangulate(cam[1], cam[2], p1, p2)
            if not np.all(np.isfinite(point3d)):
                stats["frames_skipped_nonfinite_3d"] += 1
                if TRI_VERBOSE_FRAME_LOG:
                    log(f"Frame {frame}: non-finite stereo 3D point {point3d}", level="DEBUG")
            elif FILTER_OUTLIER_3D_POINTS and not is_plausible_3d(point3d):
                stats["frames_filtered_outlier_bounds"] += 1
                stats["frames_filtered_outlier_bounds_stereo"] += 1
                if len(rejected_out_of_bounds_samples) < max(0, TRI_MAX_REJECTED_SAMPLES):
                    rejected_out_of_bounds_samples.append(
                        {
                            "source": "stereo",
                            "frame_cam1": int(frame),
                            "frame_cam2_shifted": int(cam2_frame),
                            "p1": [int(p1[0]), int(p1[1])],
                            "p2": [int(p2[0]), int(p2[1])],
                            "point3d": [float(point3d[0]), float(point3d[1]), float(point3d[2])],
                        }
                    )
                if TRI_VERBOSE_FRAME_LOG:
                    log(
                        f"Frame {frame}: stereo filtered by bounds | p1={p1} p2={p2} "
                        f"-> point3d={[float(point3d[0]), float(point3d[1]), float(point3d[2])]}",
                        level="DEBUG",
                    )
            else:
                accepted_point = np.asarray(point3d, dtype=float)
                accepted_source = "stereo"
                accepted_flag = {
                    "source": "stereo",
                    "camera_used": "1+2",
                    "confidence_score": 1.0,
                    "confidence_flag": "high",
                    "z_method": "triangulation",
                    "frames_since_last_stereo": 0,
                    "frame_cam2_shifted": int(cam2_frame),
                }
                last_stereo_frame = int(frame)

        # 2) Mono fallback path (only if stereo was not accepted).
        if accepted_point is None and TRI_ENABLE_MONO_FALLBACK:
            candidates = []
            if has_p1 and has_cam1_calib:
                candidates.append((1, p1))
            if has_p2 and has_cam2_calib:
                candidates.append((2, p2))
            if not candidates:
                stats["frames_mono_fallback_no_source"] += 1
            else:
                if TRI_MONO_PREFERRED_CAMERA in {1, 2}:
                    candidates.sort(key=lambda item: 0 if item[0] == TRI_MONO_PREFERRED_CAMERA else 1)

                for cam_id, point2d in candidates:
                    mono_ground = world_ground_intersection_from_image(cam[cam_id], point2d, ground_z=0.0)
                    if mono_ground is None:
                        stats["frames_mono_projection_failed"] += 1
                        continue
                    mono_point, conf_score, conf_flag, z_method, frames_since_stereo = estimate_mono_z_and_confidence(
                        frame, mono_ground, accepted_history, last_stereo_frame
                    )
                    if FILTER_OUTLIER_3D_POINTS and not is_plausible_3d(mono_point):
                        stats["frames_filtered_outlier_bounds"] += 1
                        stats["frames_filtered_outlier_bounds_mono"] += 1
                        if len(rejected_out_of_bounds_samples) < max(0, TRI_MAX_REJECTED_SAMPLES):
                            rejected_out_of_bounds_samples.append(
                                {
                                    "source": f"mono_cam{cam_id}",
                                    "frame_cam1": int(frame),
                                    "frame_cam2_shifted": int(cam2_frame),
                                    "p1": [int(p1[0]), int(p1[1])] if has_p1 else None,
                                    "p2": [int(p2[0]), int(p2[1])] if has_p2 else None,
                                    "point3d": [float(mono_point[0]), float(mono_point[1]), float(mono_point[2])],
                                }
                            )
                        continue

                    accepted_point = mono_point
                    accepted_source = f"mono_cam{cam_id}"
                    accepted_flag = {
                        "source": accepted_source,
                        "camera_used": int(cam_id),
                        "confidence_score": float(conf_score),
                        "confidence_flag": str(conf_flag),
                        "z_method": str(z_method),
                        "frames_since_last_stereo": None if frames_since_stereo is None else int(frames_since_stereo),
                        "frame_cam2_shifted": int(cam2_frame),
                    }
                    break

        if accepted_point is not None:
            accepted_point = np.asarray(accepted_point, dtype=np.float32)
            points_3d[frame].append(accepted_point)
            frame_flags[str(int(frame))] = accepted_flag
            total_triangulated += 1
            stats["frames_triangulated"] += 1
            stats["triangulated_points"] += 1
            update_point_range_stats(stats, accepted_point)
            accepted_history.append((int(frame), np.asarray(accepted_point, dtype=float)))
            accepted_history = accepted_history[-30:]

            if accepted_source == "stereo":
                stats["frames_with_stereo_3d"] += 1
            elif accepted_source is not None and accepted_source.startswith("mono_cam"):
                stats["frames_with_mono_fallback"] += 1
                conf_label = str(accepted_flag.get("confidence_flag", "low"))
                if conf_label == "high":
                    stats["frames_mono_conf_high"] += 1
                elif conf_label == "medium":
                    stats["frames_mono_conf_medium"] += 1
                else:
                    stats["frames_mono_conf_low"] += 1

            if TRI_VERBOSE_FRAME_LOG:
                px, py, pz = float(accepted_point[0]), float(accepted_point[1]), float(accepted_point[2])
                log(
                    f"Frame {frame}: accepted {accepted_source} -> 3D=({px:.3f}, {py:.3f}, {pz:.3f}) "
                    f"| conf={accepted_flag.get('confidence_flag')}",
                    level="DEBUG",
                )
        elif TRI_VERBOSE_FRAME_LOG:
            log(f"Frame {frame}: no accepted 3D point (stereo + mono fallback)", level="DEBUG")

        if (not TRI_VERBOSE_FRAME_LOG) and stats["frames_processed"] % max(1, TRI_LOG_EVERY_N_FRAMES) == 0:
            success_rate = stats["frames_triangulated"] / float(max(1, stats["frames_processed"]))
            log(
                f"Progress frame={frame} | processed={stats['frames_processed']}/{frame_end - frame_start + 1} "
                f"| triangulated={stats['frames_triangulated']} ({success_rate:.2%})"
            )

    cam1_stem = sanitize_name(os.path.splitext(os.path.basename(cam1_video))[0])
    cam2_stem = sanitize_name(os.path.splitext(os.path.basename(cam2_video))[0])
    named_output = os.path.join(PATH_3D_DETECTIONS_04, f"points_3d_full_{cam1_stem}_vs_{cam2_stem}.pkl")
    latest_output = os.path.join(PATH_3D_DETECTIONS_04, "points_3d_full_video.pkl")

    with open(named_output, "wb") as f:
        pickle.dump(points_3d, f)
    with open(latest_output, "wb") as f:
        pickle.dump(points_3d, f)

    success_rate = stats["frames_triangulated"] / float(max(1, stats["frames_processed"]))
    log(f"Saved named 3D points to: {named_output}")
    log(f"Saved latest 3D points to: {latest_output}")
    log(
        f"Triangulated points={total_triangulated} | cam2_shift={cam2_shift} | "
        f"success_rate={success_rate:.2%}"
    )
    log(
        f"Skip summary | missing_cam1={stats['frames_missing_cam1_detection']} | "
        f"missing_cam2={stats['frames_missing_cam2_detection']} | "
        f"both_2d={stats['frames_with_both_detections']} | "
        f"nonfinite={stats['frames_skipped_nonfinite_3d']} | "
        f"out_of_bounds={stats['frames_filtered_outlier_bounds']}"
    )
    log(
        f"Source summary | stereo={stats['frames_with_stereo_3d']} | "
        f"mono_fallback={stats['frames_with_mono_fallback']} "
        f"(high={stats['frames_mono_conf_high']}, medium={stats['frames_mono_conf_medium']}, low={stats['frames_mono_conf_low']})"
    )
    if stats["triangulated_points"] > 0:
        log(
            f"3D range | x=[{stats['x_min']:.3f}, {stats['x_max']:.3f}] | "
            f"y=[{stats['y_min']:.3f}, {stats['y_max']:.3f}] | "
            f"z=[{stats['z_min']:.3f}, {stats['z_max']:.3f}]"
        )
    elif rejected_out_of_bounds_samples:
        log("No accepted 3D points. Sample out-of-bounds triangulations:")
        for sample in rejected_out_of_bounds_samples[: min(5, len(rejected_out_of_bounds_samples))]:
            p = sample["point3d"]
            log(
                f"  frame={sample['frame_cam1']} cam2_frame={sample['frame_cam2_shifted']} "
                f"| 3D=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) "
                f"| p1={sample['p1']} p2={sample['p2']}"
            )

    if TRI_MONO_SAVE_FLAGS:
        flags_payload = {
            "description": "Per-frame source and confidence for accepted 3D points.",
            "mono_fallback_enabled": bool(TRI_ENABLE_MONO_FALLBACK),
            "mono_preferred_camera": int(TRI_MONO_PREFERRED_CAMERA),
            "mono_max_z": float(TRI_MONO_MAX_Z),
            "mono_conf_decay_frames": int(TRI_MONO_CONF_DECAY_FRAMES),
            "mono_use_gravity": bool(TRI_MONO_USE_GRAVITY),
            "mono_gravity_mps2": float(TRI_MONO_GRAVITY_MPS2),
            "mono_fps": float(TRI_MONO_FPS),
            "mono_max_vz_mps": float(TRI_MONO_MAX_VZ_MPS),
            "mono_soft_land_eps": float(TRI_MONO_SOFT_LAND_EPS),
            "cam2_shift": int(cam2_shift),
            "frame_range": [int(frame_start), int(frame_end)],
            "flags_by_frame": frame_flags,
        }
        flags_path_named = named_output.replace(".pkl", "_flags.json")
        flags_path_latest = latest_output.replace(".pkl", "_flags.json")
        with open(flags_path_named, "w", encoding="utf-8") as ff:
            json.dump(flags_payload, ff, indent=2)
        with open(flags_path_latest, "w", encoding="utf-8") as ff:
            json.dump(flags_payload, ff, indent=2)
        log(f"3D flags saved to: {flags_path_named}")
        log(f"3D flags saved to: {flags_path_latest}")

    if TRI_WRITE_REPORT:
        report = {
            "detections_cam1_file": cam1_file,
            "detections_cam2_file": cam2_file,
            "video_cam1": cam1_video,
            "video_cam2": cam2_video,
            "cam2_shift": int(cam2_shift),
            "stereo_available": bool(can_stereo),
            "mono_fallback_enabled": bool(TRI_ENABLE_MONO_FALLBACK),
            "mono_preferred_camera": int(TRI_MONO_PREFERRED_CAMERA),
            "mono_max_z": float(TRI_MONO_MAX_Z),
            "mono_conf_decay_frames": int(TRI_MONO_CONF_DECAY_FRAMES),
            "mono_use_gravity": bool(TRI_MONO_USE_GRAVITY),
            "mono_gravity_mps2": float(TRI_MONO_GRAVITY_MPS2),
            "mono_fps": float(TRI_MONO_FPS),
            "mono_max_vz_mps": float(TRI_MONO_MAX_VZ_MPS),
            "mono_soft_land_eps": float(TRI_MONO_SOFT_LAND_EPS),
            "frame_range": [int(frame_start), int(frame_end)],
            "common_frames_count": int(len(common_frames)),
            "non_none_cam1": int(len(non_none_cam1)),
            "non_none_cam2": int(len(non_none_cam2)),
            "non_none_overlap_shifted": int(overlap_non_none_shifted),
            "filter_outlier_3d_points": bool(FILTER_OUTLIER_3D_POINTS),
            "bounds": {
                "x": [float(WORLD_X_BOUNDS[0]), float(WORLD_X_BOUNDS[1])],
                "y": [float(WORLD_Y_BOUNDS[0]), float(WORLD_Y_BOUNDS[1])],
                "z": [float(WORLD_Z_BOUNDS[0]), float(WORLD_Z_BOUNDS[1])],
            },
            "stats": {
                k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                for k, v in stats.items()
            },
            "shift_candidates": shift_details,
            "out_of_bounds_samples": rejected_out_of_bounds_samples,
            "flags_saved": bool(TRI_MONO_SAVE_FLAGS),
            "flags_count": int(len(frame_flags)),
        }
        report_path_named = named_output.replace(".pkl", "_report.json")
        report_path_latest = latest_output.replace(".pkl", "_report.json")
        with open(report_path_named, "w", encoding="utf-8") as rf:
            json.dump(report, rf, indent=2)
        with open(report_path_latest, "w", encoding="utf-8") as rf:
            json.dump(report, rf, indent=2)
        log(f"Triangulation report saved to: {report_path_named}")
        log(f"Triangulation report saved to: {report_path_latest}")

    if total_triangulated == 0:
        log(
            "No 3D points were accepted. Check detections, calibration, bounds, and mono fallback settings.",
            level="WARN",
        )


if __name__ == "__main__":
    triangulate_full_video()
