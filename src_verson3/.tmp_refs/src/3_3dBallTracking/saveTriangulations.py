#saveTriangulations.py
import glob
import os
import re
import sys
import cv2
import pickle
import numpy as np
import importlib.util

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *  # noqa: F403
from utils.config import *  # noqa: F403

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

AUTO_ESTIMATE_FRAME_OFFSET = False
MAX_FRAME_SHIFT = 5
MANUAL_FRAME_OFFSET_CAM2 = None  # If set (int), overrides auto-estimation.
MAX_SHIFT_EVAL_SAMPLES = 5
WORLD_X_BOUNDS = (0.0, 55.0)
WORLD_Y_BOUNDS = (0.0, 35.0)
WORLD_Z_BOUNDS = (0, 15.0)
FILTER_OUTLIER_3D_POINTS = True


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def to_legacy_data_path(path_value):
    normalized = path_value.replace("\\", "/")
    normalized = normalized.replace("/src/data/", "/data/")
    print(f"Legacy path fallback: {path_value} -> {normalized}")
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
        print(f"Searching for detection files in: {d} with pattern: {pattern}")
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
        if file_has_camera_detections(candidate, camera_number):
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


def estimate_cam2_frame_shift(cam1_detections, cam2_detections, cam1_info, cam2_info, max_shift=MAX_FRAME_SHIFT):
    """
    Estimate frame shift for cam2 relative to cam1.
    Positive shift means: cam2_frame = cam1_frame - shift.
    """
    n1 = non_none_frame_indices(cam1_detections)
    n2 = non_none_frame_indices(cam2_detections)
    if not n1 or not n2:
        return 0, 0

    best_score = (-1, -1.0, -1, 0)  # plausible_count, plausible_ratio, overlap_count, -abs(shift)
    best_shift = 0
    for shift in range(-max_shift, max_shift + 1):
        overlap_frames = sorted(n1.intersection({f + shift for f in n2}))
        overlap_count = len(overlap_frames)
        if overlap_count < 6:
            continue

        if overlap_count > MAX_SHIFT_EVAL_SAMPLES:
            idx = np.linspace(0, overlap_count - 1, MAX_SHIFT_EVAL_SAMPLES).astype(int)
            eval_frames = [overlap_frames[i] for i in idx]
        else:
            eval_frames = overlap_frames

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

        if total_triangulated == 0:
            continue
        plausible_ratio = plausible_count / float(total_triangulated)
        score = (plausible_count, plausible_ratio, overlap_count, -abs(shift))
        if score > best_score:
            best_score = score
            best_shift = shift
    return best_shift, best_score[2], best_score[0], best_score[1]


def triangulate_full_video():
    os.makedirs(PATH_3D_DETECTIONS_04, exist_ok=True)

    cam1_file = find_latest_detection_file(1)
    cam2_file = find_latest_detection_file(2)
    if cam1_file is None or cam2_file is None:
        print("[ERROR] Missing detection file(s). Run saveDetections.py for camera 1 and camera 2 first.")
        return

    raw_cam1 = load_existing_detections(cam1_file)
    raw_cam2 = load_existing_detections(cam2_file)
    detections_cam1, cam1_video = extract_camera_detections(raw_cam1, 1)
    detections_cam2, cam2_video = extract_camera_detections(raw_cam2, 2)

    print(f"Using camera 1 detections: {cam1_file}")
    print(f"Using camera 2 detections: {cam2_file}")
    print(f"Available 2D frames: cam1={len(detections_cam1)}, cam2={len(detections_cam2)}")

    if not detections_cam1 or not detections_cam2:
        print("[ERROR] Missing detections for one camera.")
        return

    if MANUAL_FRAME_OFFSET_CAM2 is not None:
        cam2_shift = int(MANUAL_FRAME_OFFSET_CAM2)
        print(f"Using manual cam2 frame shift: {cam2_shift}")
    elif AUTO_ESTIMATE_FRAME_OFFSET:
        cam2_shift, overlap, plausible_n, plausible_ratio = estimate_cam2_frame_shift(
            detections_cam1, detections_cam2, cam[1], cam[2]
        )
        print(
            f"Auto-estimated cam2 frame shift: {cam2_shift} "
            f"(non-none overlap={overlap}, plausible={plausible_n}, "
            f"plausible_ratio={plausible_ratio:.3f}, max_shift={MAX_FRAME_SHIFT})"
        )
    else:
        cam2_shift = 0
        print("Cam2 frame shift disabled: using shift=0")

    cam2_frames_on_cam1_axis = {int(f) + cam2_shift for f in detections_cam2.keys()}
    common_frames = sorted(set(detections_cam1.keys()).intersection(cam2_frames_on_cam1_axis))
    if not common_frames:
        print("[ERROR] No overlapping frame indices between camera detections.")
        return

    frame_start, frame_end = common_frames[0], common_frames[-1]
    print(f"Triangulating full common range: frames {frame_start} -> {frame_end}")

    points_3d = {frame: [] for frame in range(frame_start, frame_end + 1)}
    total_triangulated = 0

    for frame in range(frame_start, frame_end + 1):
        p1 = parse_point(detections_cam1.get(frame))
        cam2_frame = frame - cam2_shift
        p2 = parse_point(detections_cam2.get(cam2_frame))
        if p1 is None or p2 is None:
            continue
        if cam.get(1) is None or cam.get(2) is None:
            continue

        point3d = triangulate(cam[1], cam[2], p1, p2)
        if not np.all(np.isfinite(point3d)):
            continue
        if FILTER_OUTLIER_3D_POINTS and not is_plausible_3d(point3d):
            continue
        points_3d[frame].append(point3d)
        total_triangulated += 1

    cam1_stem = sanitize_name(os.path.splitext(os.path.basename(cam1_video))[0])
    cam2_stem = sanitize_name(os.path.splitext(os.path.basename(cam2_video))[0])
    named_output = os.path.join(PATH_3D_DETECTIONS_04, f"points_3d_full_{cam1_stem}_vs_{cam2_stem}.pkl")
    latest_output = os.path.join(PATH_3D_DETECTIONS_04, "points_3d_full_video.pkl")

    with open(named_output, "wb") as f:
        pickle.dump(points_3d, f)
    with open(latest_output, "wb") as f:
        pickle.dump(points_3d, f)

    print(f"Saved named 3D points to: {named_output}")
    print(f"Saved latest 3D points to: {latest_output}")
    print(f"Triangulated points={total_triangulated} | cam2_shift={cam2_shift}")
    if total_triangulated == 0:
        print("[WARN] No 3D points were triangulated. Check overlapping ball detections across both cameras.")


if __name__ == "__main__":
    triangulate_full_video()
