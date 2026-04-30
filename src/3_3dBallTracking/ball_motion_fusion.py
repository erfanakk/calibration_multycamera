"""
Calibrated 3D/ray-based ball motion fusion.

This module consumes the existing per-camera detection PKLs and calibration
pickle, then writes a court-map-ready JSONL derived from 3D world XY rather
than single-camera ground-plane homography.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)

# Compatibility shim for pickled CameraInfo objects stored as module "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.config import (  # type: ignore
    PATH_CALIBRATION_MATRIX,
    PATH_COURT,
    PATH_DETECTIONS_04,
    PATH_DETECTIONS_WINDOW_04,
    PATH_HOMOGRAPHY_MATRIX,
    PATH_VIDEOS,
)
from utils.utils import load_pickle, take_info_camera  # type: ignore


WORLD_X_BOUNDS = (0.0, 55.0)
WORLD_Y_BOUNDS = (0.0, 35.0)
WORLD_Z_BOUNDS = (-3.0, 15.0)
MONO_MEASUREMENT_WEIGHT = 0.35
MONO_VELOCITY_BLEND = 0.50
STEREO_BASE_CONFIDENCE = 0.92
MONO_BASE_CONFIDENCE = 0.58
PREDICTED_BASE_CONFIDENCE = 0.45
SAMPLE_ROWS_LIMIT = 12


@dataclass
class TrackState:
    position_xyz: np.ndarray
    velocity_xyz: np.ndarray
    last_frame_idx: int
    last_source: str
    missing_age: int
    mode: str


def log(message: str) -> None:
    print(f"[BALL-MOTION-FUSION] {message}")


def to_legacy_data_path(path_value: str) -> str:
    normalized = path_value.replace("\\", "/").replace("/src/data/", "/data/")
    return os.path.normpath(normalized)


def candidate_detection_dirs() -> List[str]:
    return [
        PATH_DETECTIONS_04,
        PATH_DETECTIONS_WINDOW_04,
        to_legacy_data_path(PATH_DETECTIONS_04),
        to_legacy_data_path(PATH_DETECTIONS_WINDOW_04),
    ]


def parse_point_2d(value: Any) -> Optional[Tuple[float, float]]:
    if value is None:
        return None

    if isinstance(value, dict):
        for key in ("center_undist_newK", "center", "point", "xy"):
            if key in value:
                return parse_point_2d(value.get(key))
        return None

    if not isinstance(value, (tuple, list)):
        return None

    # Legacy nested format: [[x, y, w, h, conf]]
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])

    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])

    return None


def normalize_frame_dict(frame_dict: Any) -> Dict[int, Optional[Tuple[float, float]]]:
    out: Dict[int, Optional[Tuple[float, float]]] = {}
    if not isinstance(frame_dict, dict):
        return out
    for k, v in frame_dict.items():
        try:
            frame_idx = int(k)
        except (TypeError, ValueError):
            continue
        out[frame_idx] = parse_point_2d(v)
    return out


def detection_file_matches_camera(file_path: str, camera_number: int) -> bool:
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

    return isinstance(payload, dict) and str(camera_number) in payload


def find_latest_detection_file(camera_number: int) -> Optional[str]:
    pattern = f"detections_cam{camera_number}_*_full.pkl"
    candidates: List[str] = []
    for directory in candidate_detection_dirs():
        if not os.path.isdir(directory):
            continue
        candidates.extend(glob.glob(os.path.join(directory, pattern)))
        legacy = os.path.join(directory, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)

    for candidate in sorted(candidates, key=os.path.getmtime, reverse=True):
        if detection_file_matches_camera(candidate, camera_number):
            return candidate
    return None


def load_detection_map(camera_number: int, explicit_path: str = "") -> Tuple[Dict[int, Optional[Tuple[float, float]]], str]:
    path = explicit_path.strip() or find_latest_detection_file(camera_number)
    if not path:
        raise FileNotFoundError(f"No detection PKL found for camera {camera_number}.")
    with open(path, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        detections = normalize_frame_dict(payload["detections"])
    elif isinstance(payload, dict):
        merged: Dict[Any, Any] = {}
        cam_blob = payload.get(str(camera_number), {})
        if isinstance(cam_blob, dict):
            for maybe_action_dict in cam_blob.values():
                if isinstance(maybe_action_dict, dict):
                    merged.update(maybe_action_dict)
        detections = normalize_frame_dict(merged)
    else:
        detections = {}

    if not detections:
        raise RuntimeError(f"Detection file has no usable rows for camera {camera_number}: {path}")
    return detections, str(path)


def load_track_2d_map(path: str) -> Tuple[Dict[int, Dict[str, Any]], str]:
    track_path = path.strip()
    if not track_path:
        return {}, ""
    if not os.path.exists(track_path):
        return {}, ""
    rows: Dict[int, Dict[str, Any]] = {}
    with open(track_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                frame_idx = int(row.get("frame_idx"))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            rows[frame_idx] = row
    return rows, track_path


def track_point_for_frame(track_map: Dict[int, Dict[str, Any]], frame_idx: int) -> Tuple[Optional[Tuple[float, float]], str, float, int]:
    row = track_map.get(int(frame_idx))
    if not isinstance(row, dict):
        return None, "missing", 0.0, 0
    source = str(row.get("source", "missing"))
    if source == "missing":
        return None, source, 0.0, int(row.get("gap_age") or 0)
    point = parse_point_2d(row.get("center_undist_newK"))
    if point is None:
        return None, "missing", 0.0, int(row.get("gap_age") or 0)
    try:
        confidence = float(row.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return point, source, float(np.clip(confidence, 0.0, 1.0)), int(row.get("gap_age") or 0)


def attach_track_2d_info(
    row: Dict[str, Any],
    cam1_source: str,
    cam2_source: str,
    cam1_confidence: float,
    cam2_confidence: float,
    bridge_only: bool,
) -> None:
    row["cam1_track_2d_source"] = str(cam1_source)
    row["cam2_track_2d_source"] = str(cam2_source)
    row["cam1_track_2d_confidence"] = finite_float(float(cam1_confidence))
    row["cam2_track_2d_confidence"] = finite_float(float(cam2_confidence))
    row["track_2d_bridge_only"] = bool(bridge_only)


def track_sources_are_bridge_only(sources: Sequence[str]) -> bool:
    used = [str(source) for source in sources if str(source) in {"detected", "short_gap_predicted"}]
    return bool(used) and all(source == "short_gap_predicted" for source in used)


def track_confidence_scale(sources: Sequence[str], confidences: Sequence[float]) -> float:
    used_conf = [float(conf) for source, conf in zip(sources, confidences) if str(source) in {"detected", "short_gap_predicted"}]
    if not used_conf:
        return 1.0
    if any(str(source) == "short_gap_predicted" for source in sources):
        return max(0.15, min(0.45, min(used_conf)))
    return 1.0


def select_ground_point(
    raw_point: Optional[Tuple[float, float]],
    track_point: Optional[Tuple[float, float]],
    track_source: str,
    prefer_track_2d: bool,
    allow_predicted_2d_as_measurement: bool,
) -> Optional[Tuple[float, float]]:
    if prefer_track_2d and track_point is not None and str(track_source) == "detected":
        return track_point
    if raw_point is not None:
        return raw_point
    if (
        allow_predicted_2d_as_measurement
        and prefer_track_2d
        and track_point is not None
        and str(track_source) == "short_gap_predicted"
    ):
        return track_point
    return raw_point


def ground_measurement_source(
    raw_point: Optional[Tuple[float, float]],
    track_point: Optional[Tuple[float, float]],
    track_source: str,
    prefer_track_2d: bool,
    allow_predicted_2d_as_measurement: bool,
) -> str:
    if prefer_track_2d and track_point is not None:
        if str(track_source) == "detected":
            return "track_detected"
        if str(track_source) == "short_gap_predicted" and allow_predicted_2d_as_measurement:
            return "track_short_gap_predicted"
    if raw_point is not None:
        return "raw_detected"
    return "missing"


def ground_source_is_real(source: str) -> bool:
    return str(source) in {"raw_detected", "track_detected"}


def ground_owner_sources(row: Dict[str, Any]) -> List[str]:
    owner = str(row.get("owner_camera") or row.get("ground_owner_candidate") or row.get("ground_owner") or "")
    cam1_source = str(row.get("ground_cam1_measurement_source", "missing"))
    cam2_source = str(row.get("ground_cam2_measurement_source", "missing"))
    if owner == "cam1":
        return [cam1_source]
    if owner == "cam2":
        return [cam2_source]
    if owner in {"both", "overlap"}:
        return [cam1_source, cam2_source]
    return [cam1_source, cam2_source]


def ground_owner_uses_real_measurement(row: Dict[str, Any]) -> bool:
    sources = ground_owner_sources(row)
    return bool(sources) and any(ground_source_is_real(source) for source in sources)


def ground_owner_uses_predicted_measurement(row: Dict[str, Any]) -> bool:
    return any(str(source) == "track_short_gap_predicted" for source in ground_owner_sources(row))


def air_source_is_real_measurement(source: str) -> bool:
    return str(source) in {"raw_detected", "track_detected"}


def bool_arg(args: argparse.Namespace, name: str, default: int = 0) -> bool:
    try:
        return bool(int(getattr(args, name, default)))
    except (TypeError, ValueError):
        return bool(default)


def real_observation_only_enabled(args: argparse.Namespace) -> bool:
    return bool_arg(args, "real_observations_only", 1)


def predicted_2d_measurements_allowed(args: argparse.Namespace) -> bool:
    return (not real_observation_only_enabled(args)) and bool_arg(args, "allow_predicted_2d_as_measurement", 0)


def predicted_final_output_allowed(args: argparse.Namespace) -> bool:
    return (not real_observation_only_enabled(args)) and bool_arg(args, "allow_predicted_final_output", 0)


def mono_ray_transition_output_allowed(args: argparse.Namespace) -> bool:
    return (not real_observation_only_enabled(args)) and bool_arg(args, "allow_mono_ray_transition_output", 0)


def row_uses_short_gap_track(row: Dict[str, Any]) -> bool:
    return (
        str(row.get("cam1_track_2d_source", "missing")) == "short_gap_predicted"
        or str(row.get("cam2_track_2d_source", "missing")) == "short_gap_predicted"
        or str(row.get("ground_cam1_measurement_source", "missing")) == "track_short_gap_predicted"
        or str(row.get("ground_cam2_measurement_source", "missing")) == "track_short_gap_predicted"
        or str(row.get("air_cam1_measurement_source", "missing")) == "short_gap_predicted"
        or str(row.get("air_cam2_measurement_source", "missing")) == "short_gap_predicted"
    )


def row_has_two_real_air_measurements(row: Dict[str, Any]) -> bool:
    return (
        air_source_is_real_measurement(str(row.get("air_cam1_measurement_source", "missing")))
        and air_source_is_real_measurement(str(row.get("air_cam2_measurement_source", "missing")))
    )


def row_has_one_real_air_measurement(row: Dict[str, Any]) -> bool:
    return (
        air_source_is_real_measurement(str(row.get("air_cam1_measurement_source", "missing")))
        ^ air_source_is_real_measurement(str(row.get("air_cam2_measurement_source", "missing")))
    )


def strict_mono_ray_final_gate(
    row: Dict[str, Any],
    args: argparse.Namespace,
    last_final_court_px: Optional[Tuple[float, float]],
    previous_trusted_frame_idx: Optional[int],
) -> Tuple[bool, str]:
    if str(row.get("source")) != "mono_ray_prior":
        return False, "not_mono_ray_prior"
    if not row_has_one_real_air_measurement(row) and not row_has_two_real_air_measurements(row):
        return False, "mono_ray_no_real_detection"
    if row_uses_short_gap_track(row):
        return False, "mono_ray_short_gap_track_rejected"
    if last_final_court_px is None:
        return False, "mono_ray_no_previous_trusted_point"

    current_px = parse_point_2d(row.get("motion_3d_court_px")) or parse_point_2d(row.get("motion_court_px"))
    step_px = court_px_distance(last_final_court_px, current_px)
    if current_px is None or step_px is None:
        return False, "mono_ray_step_unavailable"
    max_step_px = min(float(args.ground_source_max_step_px), float(args.ownership_max_step_px))
    if float(step_px) > max_step_px:
        return False, f"mono_ray_step_rejected_{finite_float(step_px)}_gt_{finite_float(max_step_px)}"

    if previous_trusted_frame_idx is None:
        return False, "mono_ray_previous_frame_unavailable"
    try:
        frame_gap = int(row.get("frame_idx", 0)) - int(previous_trusted_frame_idx)
    except (TypeError, ValueError):
        frame_gap = 999999
    max_frame_gap = max(1, int(args.transition_frames))
    if frame_gap < 1 or frame_gap > max_frame_gap:
        return False, f"mono_ray_frame_gap_rejected_{frame_gap}_gt_{max_frame_gap}"

    speed = row.get("speed_mps")
    if speed is not None:
        try:
            if float(speed) > float(args.max_speed_mps):
                return False, "mono_ray_speed_rejected"
        except (TypeError, ValueError):
            return False, "mono_ray_speed_invalid"

    return True, "mono_ray_strict_real_observation_gate"


def select_air_measurement_point(
    raw_point: Optional[Tuple[float, float]],
    track_point: Optional[Tuple[float, float]],
    track_source: str,
    *,
    raw_detections_only: bool,
    allow_predicted_2d_for_air: bool,
) -> Tuple[Optional[Tuple[float, float]], str, bool]:
    if raw_point is not None:
        return raw_point, "raw_detected", False
    if str(track_source) == "short_gap_predicted" and track_point is not None:
        if raw_detections_only or not allow_predicted_2d_for_air:
            return None, "short_gap_predicted_rejected", False
        return track_point, "short_gap_predicted", True
    if not raw_detections_only and str(track_source) == "detected" and track_point is not None:
        return track_point, "track_detected", False
    return None, "missing", False


def air_measurement_source_bucket(cam1_source: str, cam2_source: str) -> str:
    c1 = str(cam1_source)
    c2 = str(cam2_source)
    c1_real = c1 in {"raw_detected", "track_detected"}
    c2_real = c2 in {"raw_detected", "track_detected"}
    c1_pred = c1 == "short_gap_predicted"
    c2_pred = c2 == "short_gap_predicted"
    c1_rejected_pred = c1 == "short_gap_predicted_rejected"
    c2_rejected_pred = c2 == "short_gap_predicted_rejected"
    if c1_real and c2_real:
        return "both_detected"
    if c1_real and (c2_pred or c2_rejected_pred):
        return "cam1_detected_cam2_short_gap_predicted"
    if (c1_pred or c1_rejected_pred) and c2_real:
        return "cam1_short_gap_predicted_cam2_detected"
    if (c1_pred or c1_rejected_pred) and (c2_pred or c2_rejected_pred):
        return "both_short_gap_predicted"
    if (c1_real and c2 == "missing") or (c2_real and c1 == "missing"):
        return "one_detected_one_missing"
    return "no_real_detection"


def attach_air_measurement_info(
    row: Dict[str, Any],
    policy_name: str,
    cam1_source: str,
    cam2_source: str,
    used_predicted_2d: bool,
) -> None:
    row["air_measurement_policy"] = str(policy_name)
    row["air_used_predicted_2d"] = bool(used_predicted_2d)
    row["air_cam1_measurement_source"] = str(cam1_source)
    row["air_cam2_measurement_source"] = str(cam2_source)


def attach_ground_measurement_points(
    row: Dict[str, Any],
    cam1_point: Optional[Tuple[float, float]],
    cam2_point: Optional[Tuple[float, float]],
    cam1_source: str,
    cam2_source: str,
) -> None:
    row["ground_cam1_center_undist_newK"] = float_list(cam1_point, 2)
    row["ground_cam2_center_undist_newK"] = float_list(cam2_point, 2)
    row["ground_cam1_measurement_source"] = str(cam1_source)
    row["ground_cam2_measurement_source"] = str(cam2_source)
    row["ground_used_short_gap_track"] = bool(
        str(cam1_source) == "track_short_gap_predicted" or str(cam2_source) == "track_short_gap_predicted"
    )


def load_camera_info(camera_number: int) -> Any:
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)
    if camera_info is None:
        raise RuntimeError(f"Camera {camera_number} not found in calibration: {PATH_CALIBRATION_MATRIX}")
    if getattr(camera_info, "newcameramtx", None) is None:
        raise RuntimeError(f"Camera {camera_number} missing newcameramtx.")
    if getattr(camera_info, "extrinsic_matrix", None) is None:
        raise RuntimeError(f"Camera {camera_number} missing extrinsic_matrix.")
    return camera_info


def load_homography_infos() -> List[Any]:
    candidates = [PATH_HOMOGRAPHY_MATRIX, to_legacy_data_path(PATH_HOMOGRAPHY_MATRIX)]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, list):
            return payload
    return []


def get_homography_matrix(
    homography_infos: Iterable[Any],
    camera_src: int,
    camera_dst: int = 0,
) -> Optional[np.ndarray]:
    for info in homography_infos:
        try:
            src_i = int(getattr(info, "camera_number_1", None))
            dst_i = int(getattr(info, "camera_number_2", None))
        except (TypeError, ValueError):
            continue
        if src_i != int(camera_src) or dst_i != int(camera_dst):
            continue
        h = getattr(info, "homography", None)
        if h is None:
            continue
        arr = np.asarray(h, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            return arr
    return None


def get_projection_matrix_from_camera_info(camera_info: Any) -> np.ndarray:
    k = np.asarray(camera_info.newcameramtx, dtype=np.float64)
    extrinsic = np.asarray(camera_info.extrinsic_matrix, dtype=np.float64)
    world_to_camera = np.linalg.inv(extrinsic)
    return k @ world_to_camera[:3, :]


def camera_center_world(camera_info: Any) -> np.ndarray:
    extrinsic = np.asarray(camera_info.extrinsic_matrix, dtype=np.float64)
    return extrinsic[:3, 3].astype(np.float64)


def infer_height_sign(camera_infos: Sequence[Any]) -> float:
    z_values = []
    for camera_info in camera_infos:
        try:
            z_values.append(float(camera_center_world(camera_info)[2]))
        except Exception:
            continue
    if not z_values:
        return 1.0
    return -1.0 if float(np.median(np.asarray(z_values, dtype=np.float64))) < 0.0 else 1.0


def height_from_world_z(world_z: float, height_sign: float) -> float:
    return max(0.0, float(height_sign) * float(world_z))


def camera_ray_from_undist_newK(point_xy: Tuple[float, float], camera_info: Any) -> Tuple[np.ndarray, np.ndarray]:
    k = np.asarray(camera_info.newcameramtx, dtype=np.float64)
    extrinsic = np.asarray(camera_info.extrinsic_matrix, dtype=np.float64)
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        raise ValueError("Invalid camera matrix focal length.")

    u, v = float(point_xy[0]), float(point_xy[1])
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_cam /= max(1e-12, float(np.linalg.norm(ray_cam)))

    # In this project extrinsic_matrix is treated as camera->world.
    ray_world = extrinsic[:3, :3] @ ray_cam
    ray_world /= max(1e-12, float(np.linalg.norm(ray_world)))
    return camera_center_world(camera_info), ray_world


def triangulate_stereo_point(
    point1_xy: Tuple[float, float],
    point2_xy: Tuple[float, float],
    cam1_info: Any,
    cam2_info: Any,
) -> np.ndarray:
    proj1 = get_projection_matrix_from_camera_info(cam1_info)
    proj2 = get_projection_matrix_from_camera_info(cam2_info)
    p1 = np.asarray([point1_xy], dtype=np.float32)
    p2 = np.asarray([point2_xy], dtype=np.float32)
    point4d = cv2.triangulatePoints(proj1, proj2, p1.T, p2.T)
    return cv2.convertPointsFromHomogeneous(point4d.T)[0][0].astype(np.float64)


def project_world_to_camera_newK(world_xyz: Sequence[float], camera_info: Any) -> Optional[Tuple[float, float]]:
    p = get_projection_matrix_from_camera_info(camera_info)
    x = np.asarray([float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]), 1.0], dtype=np.float64)
    proj = p @ x
    if not np.all(np.isfinite(proj)) or abs(float(proj[2])) < 1e-9:
        return None
    return float(proj[0] / proj[2]), float(proj[1] / proj[2])


def compute_reprojection_errors(
    world_xyz: Sequence[float],
    point1_xy: Optional[Tuple[float, float]],
    point2_xy: Optional[Tuple[float, float]],
    cam1_info: Any,
    cam2_info: Any,
) -> Tuple[Optional[float], Optional[float]]:
    err1 = None
    err2 = None
    if point1_xy is not None:
        proj1 = project_world_to_camera_newK(world_xyz, cam1_info)
        if proj1 is not None:
            err1 = float(math.hypot(proj1[0] - float(point1_xy[0]), proj1[1] - float(point1_xy[1])))
    if point2_xy is not None:
        proj2 = project_world_to_camera_newK(world_xyz, cam2_info)
        if proj2 is not None:
            err2 = float(math.hypot(proj2[0] - float(point2_xy[0]), proj2[1] - float(point2_xy[1])))
    return err1, err2


def closest_point_on_ray_to_prediction(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    predicted_xyz: Sequence[float],
) -> np.ndarray:
    origin = np.asarray(ray_origin, dtype=np.float64)
    direction = np.asarray(ray_dir, dtype=np.float64)
    direction /= max(1e-12, float(np.linalg.norm(direction)))
    predicted = np.asarray(predicted_xyz, dtype=np.float64)
    t = float(np.dot(predicted - origin, direction))
    t = max(0.0, t)
    return origin + t * direction


def court_shape_from_image() -> Tuple[int, int]:
    if PATH_COURT and os.path.exists(PATH_COURT):
        image = cv2.imread(PATH_COURT)
        if image is not None:
            h, w = image.shape[:2]
            if h > 1 and w > 1:
                return int(h), int(w)
    return 0, 0


def world_xy_to_court_px(
    world_xy: Optional[Sequence[float]],
    court_width_m: float,
    court_height_m: float,
    court_shape: Tuple[int, int],
) -> Optional[Tuple[float, float]]:
    if world_xy is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1 or court_width_m <= 0.0 or court_height_m <= 0.0:
        return None
    x = float(world_xy[0])
    y = float(world_xy[1])
    x_norm = np.clip(x / float(court_width_m), 0.0, 1.0)
    y_norm = np.clip(y / float(court_height_m), 0.0, 1.0)
    return float(x_norm * float(w - 1)), float(y_norm * float(h - 1))


def project_point_to_court_px(
    point_xy: Optional[Tuple[float, float]],
    homography: Optional[np.ndarray],
) -> Optional[Tuple[float, float]]:
    if point_xy is None or homography is None:
        return None
    try:
        pt = np.asarray([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, homography).reshape(-1, 2)[0]
        if np.all(np.isfinite(projected)):
            return float(projected[0]), float(projected[1])
    except Exception:
        return None
    return None


def court_px_distance_m(
    a: Optional[Tuple[float, float]],
    b: Optional[Tuple[float, float]],
    court_width_m: float,
    court_height_m: float,
    court_shape: Tuple[int, int],
) -> Optional[float]:
    if a is None or b is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None
    dx_m = (float(a[0]) - float(b[0])) * float(court_width_m) / float(w - 1)
    dy_m = (float(a[1]) - float(b[1])) * float(court_height_m) / float(h - 1)
    return float(math.hypot(dx_m, dy_m))


def blend_court_px(
    homography_court_px: Tuple[float, float],
    motion_court_px: Tuple[float, float],
    alpha: float,
) -> Tuple[float, float]:
    a = float(np.clip(alpha, 0.0, 1.0))
    return (
        a * float(homography_court_px[0]) + (1.0 - a) * float(motion_court_px[0]),
        a * float(homography_court_px[1]) + (1.0 - a) * float(motion_court_px[1]),
    )


def court_px_distance(
    a: Optional[Tuple[float, float]],
    b: Optional[Tuple[float, float]],
) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def court_px_to_field_m(
    court_px: Optional[Tuple[float, float]],
    court_width_m: float,
    court_height_m: float,
    court_shape: Tuple[int, int],
) -> Optional[Tuple[float, float]]:
    if court_px is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1 or court_width_m <= 0.0 or court_height_m <= 0.0:
        return None
    x_m = float(court_px[0]) * float(court_width_m) / float(w - 1)
    y_m = float(court_px[1]) * float(court_height_m) / float(h - 1)
    if not np.isfinite(x_m) or not np.isfinite(y_m):
        return None
    return x_m, y_m


def determine_ground_owner(field_x_m: Optional[float], previous_owner: str, args: argparse.Namespace) -> str:
    if field_x_m is None or not np.isfinite(float(field_x_m)):
        return "unknown"
    if str(args.ownership_axis).lower() != "x":
        return "unknown"

    x = float(field_x_m)
    split = float(args.ownership_split_m)
    overlap_half = max(0.0, float(args.ownership_overlap_m)) * 0.5
    hysteresis = max(0.0, float(args.ownership_hysteresis_m))

    cam1_side = str(args.cam1_side).lower()
    cam2_side = str(args.cam2_side).lower()
    right_owner = "cam1" if cam1_side == "right" else "cam2" if cam2_side == "right" else "cam1"
    left_owner = "cam1" if cam1_side == "left" else "cam2" if cam2_side == "left" else "cam2"

    if previous_owner in {"cam1", "cam2"} and split - overlap_half - hysteresis <= x <= split + overlap_half + hysteresis:
        return previous_owner
    if x > split + overlap_half:
        return right_owner
    if x < split - overlap_half:
        return left_owner
    return "overlap"


def choose_field_position_for_ownership(
    row: Dict[str, Any],
    cam1_h_px: Optional[Tuple[float, float]],
    cam2_h_px: Optional[Tuple[float, float]],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
    previous_field_m: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    motion_field_m = parse_point_2d(row.get("ball_field_m"))
    if motion_field_m is not None:
        return motion_field_m

    homography_points = [p for p in (cam1_h_px, cam2_h_px) if p is not None]
    if homography_points:
        avg_court_px = (
            float(sum(float(p[0]) for p in homography_points)) / float(len(homography_points)),
            float(sum(float(p[1]) for p in homography_points)) / float(len(homography_points)),
        )
        field_m = court_px_to_field_m(avg_court_px, args.court_width_m, args.court_height_m, court_shape)
        if field_m is not None:
            return field_m

    return previous_field_m


def ownership_candidate_is_plausible(
    candidate_px: Optional[Tuple[float, float]],
    previous_court_px: Optional[Tuple[float, float]],
    max_step_px: float,
) -> bool:
    if candidate_px is None:
        return False
    step_px = court_px_distance(previous_court_px, candidate_px)
    return step_px is None or step_px <= float(max_step_px)


def smooth_ownership_candidate(
    candidate_px: Tuple[float, float],
    previous_court_px: Optional[Tuple[float, float]],
    alpha: float,
) -> Tuple[float, float]:
    if previous_court_px is None:
        return float(candidate_px[0]), float(candidate_px[1])
    return interpolate_court_px(previous_court_px, candidate_px, alpha)


def interpolate_court_px(
    start_px: Tuple[float, float],
    target_px: Tuple[float, float],
    alpha: float,
) -> Tuple[float, float]:
    a = float(np.clip(alpha, 0.0, 1.0))
    return (
        float(start_px[0]) + a * (float(target_px[0]) - float(start_px[0])),
        float(start_px[1]) + a * (float(target_px[1]) - float(start_px[1])),
    )


def limited_interpolate_court_px(
    start_px: Tuple[float, float],
    target_px: Tuple[float, float],
    alpha: float,
    max_step_px: float,
) -> Tuple[float, float]:
    distance = court_px_distance(start_px, target_px)
    if distance is None or distance <= 1e-9:
        return float(start_px[0]), float(start_px[1])
    max_step = max(0.0, float(max_step_px) - 1e-6)
    limited_alpha = min(float(np.clip(alpha, 0.0, 1.0)), max_step / distance)
    return interpolate_court_px(start_px, target_px, limited_alpha)


def classify_ground_air(
    z_m: Optional[float],
    speed_mps: Optional[float],
    previous_mode: str,
    homography_disagreement_m: Optional[float] = None,
    *,
    air_z_threshold_m: float = 0.25,
    ground_z_threshold_m: float = 0.25,
) -> str:
    del speed_mps, homography_disagreement_m
    if z_m is None or not np.isfinite(float(z_m)):
        return "unknown"
    z = max(0.0, float(z_m))
    if z > float(air_z_threshold_m):
        return "air"
    if previous_mode == "air" and z > float(ground_z_threshold_m):
        return "air"
    if z <= float(ground_z_threshold_m):
        return "ground"
    return "unknown"


def is_in_world_bounds(point_xyz: Sequence[float]) -> bool:
    p = np.asarray(point_xyz, dtype=np.float64).reshape(-1)
    if p.size < 3 or not np.all(np.isfinite(p[:3])):
        return False
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return (
        WORLD_X_BOUNDS[0] <= x <= WORLD_X_BOUNDS[1]
        and WORLD_Y_BOUNDS[0] <= y <= WORLD_Y_BOUNDS[1]
        and WORLD_Z_BOUNDS[0] <= z <= WORLD_Z_BOUNDS[1]
    )


def finite_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    v = float(value)
    return v if np.isfinite(v) else None


def float_list(value: Optional[Sequence[float]], n: int) -> Optional[List[float]]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < n or not np.all(np.isfinite(arr[:n])):
        return None
    return [float(v) for v in arr[:n]]


def speed_from(previous_position: Optional[np.ndarray], current_position: np.ndarray, dt: float) -> Optional[float]:
    if previous_position is None or dt <= 1e-9:
        return None
    return float(np.linalg.norm(np.asarray(current_position, dtype=np.float64) - previous_position) / dt)


def predict_state(state: Optional[TrackState], frame_idx: int, fps: float) -> Tuple[Optional[np.ndarray], float]:
    if state is None:
        return None, 0.0
    frame_delta = int(frame_idx) - int(state.last_frame_idx)
    dt = max(0.0, float(frame_delta) / max(1e-9, float(fps)))
    return state.position_xyz + state.velocity_xyz * dt, dt


def select_mono_ray_point(
    point_xy: Tuple[float, float],
    camera_info: Any,
    predicted_xyz: np.ndarray,
) -> Tuple[np.ndarray, float]:
    origin, direction = camera_ray_from_undist_newK(point_xy, camera_info)
    candidates = [
        closest_point_on_ray_to_prediction(origin, direction, predicted_xyz),
        closest_point_on_ray_to_prediction(origin, -direction, predicted_xyz),
    ]
    distances = [float(np.linalg.norm(candidate - predicted_xyz)) for candidate in candidates]
    best_idx = int(np.argmin(np.asarray(distances, dtype=np.float64)))
    return candidates[best_idx], distances[best_idx]


def update_state_from_measurement(
    state: Optional[TrackState],
    frame_idx: int,
    measured_xyz: np.ndarray,
    source: str,
    mode: str,
    fps: float,
    *,
    velocity_blend: float = 1.0,
) -> TrackState:
    measured = np.asarray(measured_xyz, dtype=np.float64)
    if state is None:
        velocity = np.zeros(3, dtype=np.float64)
    else:
        dt = max(1e-9, float(frame_idx - state.last_frame_idx) / max(1e-9, float(fps)))
        measured_velocity = (measured - state.position_xyz) / dt
        blend = float(np.clip(velocity_blend, 0.0, 1.0))
        velocity = (1.0 - blend) * state.velocity_xyz + blend * measured_velocity
    return TrackState(
        position_xyz=measured,
        velocity_xyz=velocity,
        last_frame_idx=int(frame_idx),
        last_source=str(source),
        missing_age=0,
        mode=str(mode),
    )


def make_output_row(
    frame_idx: int,
    source: str,
    world_xyz: Optional[Sequence[float]],
    court_shape: Tuple[int, int],
    court_width_m: float,
    court_height_m: float,
    cam1_point: Optional[Tuple[float, float]],
    cam2_point: Optional[Tuple[float, float]],
    reproj1: Optional[float],
    reproj2: Optional[float],
    speed_mps: Optional[float],
    mode: str,
    confidence: float,
    trusted_for_display: bool,
    reason: str,
    height_sign: float,
) -> Dict[str, Any]:
    world_list = float_list(world_xyz, 3)
    field_m = float_list(world_xyz, 2)
    court_px = world_xy_to_court_px(field_m, court_width_m, court_height_m, court_shape)
    height = None
    if world_list is not None:
        height = height_from_world_z(float(world_list[2]), height_sign)
    motion_court_px = float_list(court_px, 2)
    court_source = "motion_3d" if str(mode) == "air" else "motion_3d_fallback"
    predicted_court_px = motion_court_px if str(source) == "predicted_only" else None
    return {
        "frame_idx": int(frame_idx),
        "source": str(source),
        "ball_world_m": world_list,
        "ball_field_m": field_m,
        "ball_court_px": motion_court_px,
        "height_m": finite_float(height),
        "confidence": float(np.clip(float(confidence), 0.0, 1.0)),
        "cam1_center_undist_newK": float_list(cam1_point, 2),
        "cam2_center_undist_newK": float_list(cam2_point, 2),
        "ground_cam1_center_undist_newK": float_list(cam1_point, 2),
        "ground_cam2_center_undist_newK": float_list(cam2_point, 2),
        "ground_cam1_measurement_source": "raw_detected" if cam1_point is not None else "missing",
        "ground_cam2_measurement_source": "raw_detected" if cam2_point is not None else "missing",
        "ground_used_short_gap_track": False,
        "ground_hidden_reason": "",
        "reproj_error_cam1_px": finite_float(reproj1),
        "reproj_error_cam2_px": finite_float(reproj2),
        "speed_mps": finite_float(speed_mps),
        "mode": str(mode),
        "trusted_for_display": bool(trusted_for_display),
        "reason": str(reason),
        "court_source": court_source,
        "motion_court_px": motion_court_px,
        "motion_3d_court_px": motion_court_px,
        "predicted_court_px": predicted_court_px,
        "homography_court_px": None,
        "owner_homography_court_px": None,
        "owner_camera": "unknown",
        "cam1_homography_court_px": None,
        "cam2_homography_court_px": None,
        "homography_agreement_m": None,
        "homography_assist_used": False,
        "homography_assist_reason": "",
        "ground_continuity_used": False,
        "ground_continuity_reason": "none",
        "pre_continuity_court_px": None,
        "pre_continuity_court_source": None,
        "ground_owner": "unknown",
        "ground_owner_previous": "unknown",
        "ground_owner_candidate": "none",
        "ground_owner_reason": "",
        "ownership_assist_used": False,
        "pre_ownership_court_px": None,
        "pre_ownership_court_source": "",
        "ground_air_transition_blend_used": False,
        "ground_air_transition_age": 0,
        "physical_mode": str(mode),
        "selected_family": "unknown",
        "homography_allowed_for_final": False,
        "motion_allowed_for_final": False,
        "source_selection_reason": "",
        "air_measurement_policy": "raw_detected_only",
        "air_used_predicted_2d": False,
        "air_cam1_measurement_source": "missing",
        "air_cam2_measurement_source": "missing",
    }


def apply_ground_homography_assist(
    row: Dict[str, Any],
    cam1_homography: Optional[np.ndarray],
    cam2_homography: Optional[np.ndarray],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
    previous_trusted_court_px: Optional[Tuple[float, float]],
    previous_trusted_frame_idx: Optional[int],
    previous_ground_owner: str,
    previous_field_m: Optional[Tuple[float, float]],
    assist_stats: Counter,
    ownership_stats: Counter,
    homography_agreements_m: List[float],
) -> Dict[str, Any]:
    motion_court_px = parse_point_2d(row.get("motion_court_px"))
    mode = str(row.get("mode", "unknown"))
    source = str(row.get("source", "missing"))
    row["pre_ownership_court_px"] = float_list(parse_point_2d(row.get("ball_court_px")), 2)
    row["pre_ownership_court_source"] = str(row.get("court_source", ""))
    row["ground_owner_previous"] = previous_ground_owner if previous_ground_owner in {"cam1", "cam2"} else "unknown"
    row["mono_ray_ground_homography_override"] = False
    row["mono_ray_ground_homography_override_reason"] = ""

    cam1_h_px = project_point_to_court_px(
        parse_point_2d(row.get("ground_cam1_center_undist_newK")) or parse_point_2d(row.get("cam1_center_undist_newK")),
        cam1_homography,
    )
    cam2_h_px = project_point_to_court_px(
        parse_point_2d(row.get("ground_cam2_center_undist_newK")) or parse_point_2d(row.get("cam2_center_undist_newK")),
        cam2_homography,
    )
    row["cam1_homography_court_px"] = float_list(cam1_h_px, 2)
    row["cam2_homography_court_px"] = float_list(cam2_h_px, 2)

    agreement_m = None
    if cam1_h_px is not None and cam2_h_px is not None:
        agreement_m = court_px_distance_m(
            cam1_h_px,
            cam2_h_px,
            args.court_width_m,
            args.court_height_m,
            court_shape,
        )
        row["homography_agreement_m"] = finite_float(agreement_m)

    if mode == "air":
        if (
            bool(int(getattr(args, "prefer_ground_homography_over_mono_ray", 1)))
            and source == "mono_ray_prior"
        ):
            cam1_air_real = air_source_is_real_measurement(str(row.get("air_cam1_measurement_source", "missing")))
            cam2_air_real = air_source_is_real_measurement(str(row.get("air_cam2_measurement_source", "missing")))
            camera_label = ""
            candidate_px: Optional[Tuple[float, float]] = None
            candidate_source = "missing"
            if cam1_air_real ^ cam2_air_real:
                camera_label = "cam1" if cam1_air_real else "cam2"
                candidate_px = cam1_h_px if camera_label == "cam1" else cam2_h_px
                candidate_source = str(row.get(f"ground_{camera_label}_measurement_source", "missing"))

            margin_px = max(0.0, float(getattr(args, "mono_ray_ground_override_margin_px", 180.0)))
            h, w = int(court_shape[0]), int(court_shape[1])
            in_extended_court = (
                candidate_px is not None
                and -margin_px <= float(candidate_px[0]) <= float(w - 1) + margin_px
                and -margin_px <= float(candidate_px[1]) <= float(h - 1) + margin_px
            )
            step_px = court_px_distance(previous_trusted_court_px, candidate_px)
            max_step_px = max(0.0, float(getattr(args, "mono_ray_ground_override_max_step_px", 120.0)))
            frame_gap = 1
            if previous_trusted_frame_idx is not None:
                try:
                    frame_gap = max(1, int(row.get("frame_idx", 0)) - int(previous_trusted_frame_idx))
                except (TypeError, ValueError):
                    frame_gap = 1
            gap_scale = min(4, max(1, frame_gap))
            effective_max_step_px = max_step_px * float(gap_scale)
            temporal_ok = step_px is None or max_step_px <= 0.0 or float(step_px) <= effective_max_step_px
            if (
                camera_label
                and candidate_px is not None
                and ground_source_is_real(candidate_source)
                and in_extended_court
                and temporal_ok
            ):
                row["homography_court_px"] = float_list(candidate_px, 2)
                row["owner_homography_court_px"] = float_list(candidate_px, 2)
                row["owner_camera"] = camera_label
                row["ground_owner"] = camera_label
                row["ground_owner_candidate"] = camera_label
                row["ground_owner_reason"] = "mono_ray_single_camera_ground_homography_override"
                row["homography_assist_reason"] = "mono_ray_single_camera_ground_homography_override"
                row["homography_assist_used"] = True
                row["ownership_assist_used"] = True
                row["mono_ray_ground_homography_override"] = True
                row["mono_ray_ground_homography_override_reason"] = (
                    f"{camera_label}_real_detection_ground_homography"
                )
                assist_stats["used"] += 1
                assist_stats["mono_ray_ground_override"] += 1
                assist_stats["single_camera_used"] += 1
                ownership_stats["used"] += 1
                ownership_stats[f"{camera_label}_used"] += 1
            elif camera_label and candidate_px is not None and not temporal_ok:
                row["mono_ray_ground_homography_override_reason"] = (
                    f"candidate_step_rejected_{finite_float(step_px)}_gt_{finite_float(effective_max_step_px)}"
                )
                assist_stats["mono_ray_ground_override_step_rejected"] += 1
            elif camera_label and candidate_px is not None and not in_extended_court:
                row["mono_ray_ground_homography_override_reason"] = "candidate_outside_extended_court"
                assist_stats["mono_ray_ground_override_bounds_rejected"] += 1
            elif camera_label:
                row["mono_ray_ground_homography_override_reason"] = "ground_homography_unavailable_or_not_real"
                assist_stats["mono_ray_ground_override_unavailable"] += 1
        row["court_source"] = "motion_3d"
        if not bool(row.get("mono_ray_ground_homography_override")):
            row["homography_assist_reason"] = "air_motion_only"
        return row

    row["court_source"] = "motion_3d_fallback"
    has_ground_measurement = cam1_h_px is not None or cam2_h_px is not None
    if mode != "ground" and not has_ground_measurement:
        row["homography_assist_reason"] = "not_ground"
        return row
    if not bool(int(args.enable_ground_homography_assist)):
        row["homography_assist_reason"] = "assist_disabled"
        return row

    if agreement_m is not None:
        homography_agreements_m.append(float(agreement_m))

    homography_court_px: Optional[Tuple[float, float]] = None
    assist_reason = "homography_unavailable"

    if bool(int(args.enable_ground_camera_ownership)):
        field_m = choose_field_position_for_ownership(row, cam1_h_px, cam2_h_px, court_shape, args, previous_field_m)
        owner = determine_ground_owner(None if field_m is None else float(field_m[0]), previous_ground_owner, args)
        row["ground_owner"] = owner

        def owned_candidate(camera_label: str) -> Optional[Tuple[float, float]]:
            return cam1_h_px if camera_label == "cam1" else cam2_h_px

        def accept_owned_candidate(
            candidate_px: Tuple[float, float],
            candidate_label: str,
            reason: str,
            *,
            nonowner: bool = False,
        ) -> Dict[str, Any]:
            row["homography_court_px"] = float_list(candidate_px, 2)
            row["owner_homography_court_px"] = float_list(candidate_px, 2)
            row["owner_camera"] = "overlap" if candidate_label == "both" else candidate_label
            row["homography_assist_reason"] = reason
            row["ground_owner_candidate"] = candidate_label
            row["ground_owner_reason"] = reason
            row["ownership_assist_used"] = True
            row["ball_court_px"] = float_list(candidate_px, 2)
            row["court_source"] = "ground_homography_assist"
            row["homography_assist_used"] = True
            assist_stats["used"] += 1
            ownership_stats["used"] += 1
            if candidate_label == "both":
                assist_stats["both_camera_agree_used"] += 1
                ownership_stats["overlap_both_used"] += 1
            elif candidate_label in {"cam1", "cam2"}:
                assist_stats["single_camera_used"] += 1
                ownership_stats[f"{candidate_label}_used"] += 1
                if previous_ground_owner in {"cam1", "cam2"} and candidate_label != previous_ground_owner:
                    ownership_stats["owner_switch_count"] += 1
            if nonowner:
                ownership_stats["nonowner_fallback_used"] += 1
            return row

        def candidate_plausible_for_owner(candidate_px: Optional[Tuple[float, float]]) -> bool:
            return ownership_candidate_is_plausible(
                candidate_px,
                previous_trusted_court_px,
                args.ownership_max_step_px,
            )

        def candidate_plausible_for_nonowner(candidate_px: Optional[Tuple[float, float]]) -> bool:
            return previous_trusted_court_px is not None and ownership_candidate_is_plausible(
                candidate_px,
                previous_trusted_court_px,
                args.ownership_max_step_px,
            )

        if owner in {"cam1", "cam2"}:
            owner_px = owned_candidate(owner)
            nonowner = "cam2" if owner == "cam1" else "cam1"
            nonowner_px = owned_candidate(nonowner)

            if candidate_plausible_for_owner(owner_px):
                return accept_owned_candidate(owner_px, owner, f"{owner}_owner_homography")

            if (
                owner_px is not None
                and cam1_h_px is not None
                and cam2_h_px is not None
                and agreement_m is not None
                and agreement_m <= float(args.ground_homography_agreement_m)
                and (
                    court_px_distance(previous_trusted_court_px, owner_px) is None
                    or float(court_px_distance(previous_trusted_court_px, owner_px) or 0.0)
                    <= float(args.ownership_max_step_px) * 1.5
                )
            ):
                return accept_owned_candidate(owner_px, owner, f"{owner}_owner_homography_both_camera_agree")

            if owner_px is None:
                assist_reason = f"{owner}_owner_candidate_missing"
            else:
                assist_reason = f"{owner}_owner_step_rejected"
                ownership_stats["candidate_step_rejected"] += 1

            if bool(int(args.allow_nonowner_ground_fallback)) and candidate_plausible_for_nonowner(nonowner_px):
                return accept_owned_candidate(
                    nonowner_px,
                    nonowner,
                    f"{owner}_owner_{nonowner}_nonowner_fallback",
                    nonowner=True,
                )
            if bool(int(args.allow_nonowner_ground_fallback)) and nonowner_px is not None:
                ownership_stats["candidate_step_rejected"] += 1
                assist_reason = f"{assist_reason}|{nonowner}_nonowner_step_rejected"

            row["homography_assist_reason"] = assist_reason
            row["ground_owner_reason"] = assist_reason
            return row

        if owner == "overlap":
            if cam1_h_px is not None and cam2_h_px is not None and agreement_m is not None:
                if agreement_m <= float(args.ground_homography_agreement_m):
                    both_px = (
                        0.5 * (float(cam1_h_px[0]) + float(cam2_h_px[0])),
                        0.5 * (float(cam1_h_px[1]) + float(cam2_h_px[1])),
                    )
                    return accept_owned_candidate(both_px, "both", "overlap_both_homography_agree")

                assist_reason = "overlap_homography_disagreement"
                assist_stats["rejected_disagreement"] += 1
                previous_owner_px = owned_candidate(previous_ground_owner) if previous_ground_owner in {"cam1", "cam2"} else None
                if candidate_plausible_for_nonowner(previous_owner_px):
                    return accept_owned_candidate(
                        previous_owner_px,
                        previous_ground_owner,
                        "overlap_previous_owner_after_disagreement",
                    )

                plausible: List[Tuple[str, Tuple[float, float], float]] = []
                for label, candidate_px in (("cam1", cam1_h_px), ("cam2", cam2_h_px)):
                    if candidate_plausible_for_nonowner(candidate_px):
                        step = court_px_distance(previous_trusted_court_px, candidate_px)
                        plausible.append((label, candidate_px, float(step or 0.0)))
                if plausible:
                    plausible.sort(key=lambda item: item[2])
                    label, candidate_px, _ = plausible[0]
                    return accept_owned_candidate(candidate_px, label, "overlap_closer_to_previous_after_disagreement")

            single_candidates = [(label, px) for label, px in (("cam1", cam1_h_px), ("cam2", cam2_h_px)) if px is not None]
            if len(single_candidates) == 1:
                label, candidate_px = single_candidates[0]
                if candidate_plausible_for_nonowner(candidate_px):
                    return accept_owned_candidate(candidate_px, label, "overlap_single_temporal")
                ownership_stats["candidate_step_rejected"] += 1
                assist_reason = "overlap_single_step_rejected"

            row["homography_assist_reason"] = assist_reason
            row["ground_owner_reason"] = assist_reason
            return row

        row["ground_owner_reason"] = "owner_unknown_using_conservative_assist"

    if cam1_h_px is not None and cam2_h_px is not None:
        if agreement_m is not None and agreement_m <= float(args.ground_homography_agreement_m):
            homography_court_px = (
                0.5 * (float(cam1_h_px[0]) + float(cam2_h_px[0])),
                0.5 * (float(cam1_h_px[1]) + float(cam2_h_px[1])),
            )
            assist_reason = "both_homography_agree"
            assist_stats["both_camera_agree_used"] += 1
        else:
            assist_reason = "homography_disagreement"
            assist_stats["rejected_disagreement"] += 1
    else:
        single = cam1_h_px if cam1_h_px is not None else cam2_h_px
        if single is not None and source in {"mono_ray_prior", "predicted_only"}:
            if previous_trusted_court_px is None:
                assist_reason = "single_homography_no_previous_trusted_point"
                assist_stats["rejected_step"] += 1
            else:
                step_px = float(
                    math.hypot(
                        float(single[0]) - float(previous_trusted_court_px[0]),
                        float(single[1]) - float(previous_trusted_court_px[1]),
                    )
                )
                if step_px <= float(args.ground_homography_max_step_px):
                    homography_court_px = single
                    assist_reason = "single_homography_temporal"
                    assist_stats["single_camera_used"] += 1
                else:
                    assist_reason = "single_homography_step_rejected"
                    assist_stats["rejected_step"] += 1
        elif single is not None:
            assist_reason = "single_homography_source_not_allowed"

    row["homography_court_px"] = float_list(homography_court_px, 2)
    row["owner_homography_court_px"] = float_list(homography_court_px, 2)
    if homography_court_px is not None and row.get("owner_camera") == "unknown":
        row["owner_camera"] = "overlap" if cam1_h_px is not None and cam2_h_px is not None else "cam1" if cam1_h_px is not None else "cam2"
    row["homography_assist_reason"] = assist_reason
    if homography_court_px is None:
        return row

    row["ball_court_px"] = float_list(homography_court_px, 2)
    row["court_source"] = "ground_homography_assist"
    row["homography_assist_used"] = True
    assist_stats["used"] += 1
    return row


def apply_ground_source_continuity(
    row: Dict[str, Any],
    args: argparse.Namespace,
    frame_idx: int,
    last_final_court_px: Optional[Tuple[float, float]],
    last_ground_homography_px: Optional[Tuple[float, float]],
    last_ground_homography_frame: Optional[int],
    last_court_source: str,
    ground_homography_hold_age: int,
    continuity_stats: Counter,
    pre_continuity_steps_px: List[float],
    post_continuity_steps_px: List[float],
) -> Tuple[Dict[str, Any], Optional[Tuple[float, float]], Optional[int], int]:
    pre_source = str(row.get("court_source", ""))
    pre_court_px = parse_point_2d(row.get("ball_court_px"))
    row["ground_continuity_used"] = False
    row["ground_continuity_reason"] = "none"
    row["pre_continuity_court_px"] = float_list(pre_court_px, 2)
    row["pre_continuity_court_source"] = pre_source

    mode = str(row.get("mode", "unknown"))
    if mode == "air":
        return row, None, None, 0

    eligible = mode == "ground" and bool(row.get("trusted_for_display")) and pre_court_px is not None
    if not eligible:
        return row, last_ground_homography_px, last_ground_homography_frame, ground_homography_hold_age

    pre_step = court_px_distance(last_final_court_px, pre_court_px)
    if pre_step is not None:
        pre_continuity_steps_px.append(float(pre_step))

    if not bool(int(args.enable_ground_source_continuity)):
        if pre_step is not None:
            post_continuity_steps_px.append(float(pre_step))
        if pre_source == "ground_homography_assist":
            return row, pre_court_px, int(frame_idx), 0
        return row, last_ground_homography_px, last_ground_homography_frame, ground_homography_hold_age

    max_step_px = float(args.ground_source_max_step_px)
    final_court_px = pre_court_px
    new_last_ground_homography_px = last_ground_homography_px
    new_last_ground_homography_frame = last_ground_homography_frame
    new_hold_age = ground_homography_hold_age

    if pre_source == "ground_homography_assist" and bool(row.get("homography_assist_used")):
        if (
            last_final_court_px is not None
            and last_court_source != "ground_homography_assist"
            and pre_step is not None
            and pre_step > max_step_px
        ):
            final_court_px = limited_interpolate_court_px(
                last_final_court_px,
                pre_court_px,
                args.ground_reentry_blend_alpha,
                max_step_px,
            )
            row["ball_court_px"] = float_list(final_court_px, 2)
            row["court_source"] = "ground_homography_reentry_blend"
            row["ground_continuity_used"] = True
            row["ground_continuity_reason"] = "reentry_blend"
            continuity_stats["used"] += 1
            continuity_stats["reentry_blend"] += 1
        new_last_ground_homography_px = final_court_px
        new_last_ground_homography_frame = int(frame_idx)
        new_hold_age = 0

    elif pre_source == "motion_3d_fallback":
        motion_court_px = parse_point_2d(row.get("motion_court_px")) or pre_court_px
        next_hold_age = int(ground_homography_hold_age) + 1
        recent_homography = (
            last_ground_homography_px is not None
            and last_ground_homography_frame is not None
            and int(frame_idx) - int(last_ground_homography_frame) <= int(args.ground_homography_hold_frames)
            and next_hold_age <= int(args.ground_homography_hold_frames)
        )
        step_to_motion = court_px_distance(last_final_court_px, motion_court_px)
        if recent_homography and step_to_motion is not None and step_to_motion > max_step_px:
            hold_blend_target = interpolate_court_px(
                last_ground_homography_px,
                motion_court_px,
                args.ground_fallback_blend_alpha,
            )
            step_to_hold_blend = court_px_distance(last_final_court_px, hold_blend_target)
            step_to_last_homography = court_px_distance(last_final_court_px, last_ground_homography_px)
            if step_to_hold_blend is not None:
                if step_to_hold_blend <= max_step_px:
                    final_court_px = hold_blend_target
                else:
                    final_court_px = limited_interpolate_court_px(
                        last_final_court_px,
                        hold_blend_target,
                        1.0,
                        max_step_px,
                    )
                row["court_source"] = "ground_homography_hold_blend"
                row["ground_continuity_reason"] = "hold_blend"
                continuity_stats["hold_blend"] += 1
            elif step_to_last_homography is not None and step_to_last_homography <= max_step_px:
                final_court_px = last_ground_homography_px
                row["court_source"] = "ground_homography_hold"
                row["ground_continuity_reason"] = "hold_last_good_homography"
                continuity_stats["hold_last_good_homography"] += 1
            else:
                final_court_px = limited_interpolate_court_px(
                    last_final_court_px,
                    last_ground_homography_px,
                    1.0,
                    max_step_px,
                )
                row["court_source"] = "ground_homography_hold"
                row["ground_continuity_reason"] = "hold_last_good_homography"
                continuity_stats["hold_last_good_homography"] += 1
            row["ball_court_px"] = float_list(final_court_px, 2)
            row["ground_continuity_used"] = True
            continuity_stats["used"] += 1
            new_last_ground_homography_px = final_court_px
            new_hold_age = next_hold_age
        elif last_ground_homography_px is not None:
            new_hold_age = next_hold_age

    post_step = court_px_distance(last_final_court_px, parse_point_2d(row.get("ball_court_px")))
    if post_step is not None:
        post_continuity_steps_px.append(float(post_step))

    return row, new_last_ground_homography_px, new_last_ground_homography_frame, new_hold_age


def apply_ground_air_transition_blend(
    row: Dict[str, Any],
    args: argparse.Namespace,
    last_final_court_px: Optional[Tuple[float, float]],
    last_mode: str,
    transition_age: int,
    transition_stats: Counter,
) -> Tuple[Dict[str, Any], int]:
    row["ground_air_transition_blend_used"] = False
    row["ground_air_transition_age"] = 0
    mode = str(row.get("mode", "unknown"))

    if mode != "air":
        return row, 0
    if not bool(int(args.enable_ground_air_transition_blend)):
        return row, 0

    can_continue_transition = last_mode == "ground" or int(transition_age) > 0
    if not can_continue_transition or last_final_court_px is None:
        return row, 0

    air_motion_px = parse_point_2d(row.get("motion_court_px")) or parse_point_2d(row.get("ball_court_px"))
    step_px = court_px_distance(last_final_court_px, air_motion_px)
    if air_motion_px is None or step_px is None or step_px <= float(args.ownership_max_step_px):
        return row, 0

    blended_px = limited_interpolate_court_px(
        last_final_court_px,
        air_motion_px,
        args.ground_air_transition_alpha,
        args.ownership_max_step_px,
    )
    age = int(transition_age) + 1 if int(transition_age) > 0 else 1
    row["ball_court_px"] = float_list(blended_px, 2)
    row["court_source"] = "ground_to_air_transition_blend"
    row["ground_air_transition_blend_used"] = True
    row["ground_air_transition_age"] = age
    transition_stats["used"] += 1
    return row, age


def target_physical_mode(
    row: Dict[str, Any],
    args: argparse.Namespace,
    stable_mode: str,
    air_evidence_count: int,
    ground_evidence_count: int,
) -> Tuple[str, int, int]:
    if (
        bool(row.get("mono_ray_ground_homography_override"))
        and parse_point_2d(row.get("owner_homography_court_px")) is not None
        and ground_owner_uses_real_measurement(row)
        and not ground_owner_uses_predicted_measurement(row)
    ):
        return "ground", 0, ground_evidence_count + 1

    height = row.get("height_m")
    if height is None:
        if parse_point_2d(row.get("owner_homography_court_px")) is not None and stable_mode != "air":
            return "ground", 0, ground_evidence_count + 1
        return "unknown", 0, 0

    try:
        z = float(height)
    except (TypeError, ValueError):
        if parse_point_2d(row.get("owner_homography_court_px")) is not None and stable_mode != "air":
            return "ground", 0, ground_evidence_count + 1
        return "unknown", 0, 0
    if not np.isfinite(z):
        if parse_point_2d(row.get("owner_homography_court_px")) is not None and stable_mode != "air":
            return "ground", 0, ground_evidence_count + 1
        return "unknown", 0, 0

    hard_air = z >= float(args.air_z_threshold_m)
    air_evidence = hard_air or z >= float(args.mode_air_enter_z_m)
    ground_evidence = z <= float(args.mode_air_exit_z_m)

    next_air_count = air_evidence_count + 1 if air_evidence else 0
    next_ground_count = ground_evidence_count + 1 if ground_evidence else 0
    min_frames = max(1, int(args.mode_min_frames))

    if hard_air:
        return "air", next_air_count, 0
    if stable_mode == "air":
        if next_ground_count >= min_frames:
            return "ground", 0, next_ground_count
        return "air", 0, next_ground_count
    if stable_mode == "ground":
        if next_air_count >= min_frames:
            return "air", next_air_count, 0
        if z <= float(args.ground_z_threshold_m):
            return "ground", 0, next_ground_count
        return "unknown", next_air_count, next_ground_count
    if next_air_count >= min_frames:
        return "air", next_air_count, 0
    if next_ground_count >= 1 or z <= float(args.ground_z_threshold_m):
        return "ground", 0, next_ground_count
    return "unknown", next_air_count, next_ground_count


def transition_alpha(args: argparse.Namespace, age: int) -> float:
    frames = max(1, int(args.transition_frames))
    start = float(np.clip(args.transition_alpha_start, 0.0, 1.0))
    if frames <= 1:
        return 1.0
    progress = float(max(0, int(age) - 1)) / float(frames - 1)
    return float(np.clip(start + progress * (1.0 - start), 0.0, 1.0))


def apply_mode_separated_source_policy(
    row: Dict[str, Any],
    args: argparse.Namespace,
    target_mode: str,
    stable_mode: str,
    transition_target: str,
    transition_age: int,
    last_final_court_px: Optional[Tuple[float, float]],
    previous_trusted_frame_idx: Optional[int],
    transition_stats: Counter,
) -> Tuple[Dict[str, Any], str, str, int]:
    motion_px = parse_point_2d(row.get("motion_3d_court_px")) or parse_point_2d(row.get("motion_court_px"))
    owner_px = parse_point_2d(row.get("owner_homography_court_px"))
    source = str(row.get("source", "missing"))
    trusted_input = bool(row.get("trusted_for_display"))

    row["homography_allowed_for_final"] = target_mode == "ground"
    row["motion_allowed_for_final"] = target_mode == "air"
    row["selected_family"] = "unknown"
    row["source_selection_reason"] = ""

    if source in {"missing", "stereo_rejected"} or (source == "predicted_only" and not predicted_final_output_allowed(args)) or not trusted_input:
        if (
            source != "predicted_only"
            and target_mode == "ground"
            and owner_px is not None
            and ground_owner_uses_real_measurement(row)
            and not ground_owner_uses_predicted_measurement(row)
        ):
            row["physical_mode"] = "ground"
            row["mode"] = "ground"
            row["homography_allowed_for_final"] = True
            row["motion_allowed_for_final"] = False
            row["selected_family"] = "ground_owner_homography"
            row["ball_court_px"] = float_list(owner_px, 2)
            row["court_source"] = "ground_owner_homography"
            row["trusted_for_display"] = True
            if source in {"missing", "stereo_rejected"}:
                row["source"] = "ground_owner_homography_2d"
            row["source_selection_reason"] = "ground_uses_owner_homography_from_2d_track"
            row["ground_hidden_reason"] = ""
            return row, "ground", "", 0
        row["physical_mode"] = "unknown" if target_mode == "unknown" else target_mode
        row["mode"] = row["physical_mode"]
        row["selected_family"] = "hidden"
        row["ball_court_px"] = None
        row["trusted_for_display"] = False
        row["court_source"] = "hidden"
        row["homography_allowed_for_final"] = False
        row["motion_allowed_for_final"] = False
        if source == "predicted_only":
            row["source_selection_reason"] = "predicted_only_not_trusted_as_final"
        elif target_mode == "ground" and not ground_owner_uses_real_measurement(row):
            row["source_selection_reason"] = "ground_no_real_owner_observation"
        else:
            row["source_selection_reason"] = f"{source}_not_trusted_as_final"
        row["ground_hidden_reason"] = row["source_selection_reason"] if row["physical_mode"] == "ground" else ""
        return row, stable_mode, "", 0

    active_transition_target = transition_target
    active_transition_age = int(transition_age)
    from_mode = stable_mode if stable_mode in {"ground", "air"} else ""
    force_ground_homography = bool(row.get("mono_ray_ground_homography_override"))
    if active_transition_target and target_mode != active_transition_target:
        active_transition_target = ""
        active_transition_age = 0
    if (
        not active_transition_target
        and not force_ground_homography
        and target_mode in {"ground", "air"}
        and stable_mode in {"ground", "air"}
        and target_mode != stable_mode
        and last_final_court_px is not None
    ):
        active_transition_target = target_mode
        active_transition_age = 0
        from_mode = stable_mode

    if active_transition_target and not force_ground_homography and active_transition_age < int(args.transition_frames):
        age = active_transition_age + 1
        row["physical_mode"] = (
            "transition_ground_to_air"
            if active_transition_target == "air"
            else "transition_air_to_ground"
        )
        row["mode"] = row["physical_mode"]
        row["ground_air_transition_age"] = int(age)
        candidate_px = owner_px if active_transition_target == "ground" else motion_px
        transition_has_real_anchor = (
            (
                active_transition_target == "ground"
                and owner_px is not None
                and ground_owner_uses_real_measurement(row)
                and not ground_owner_uses_predicted_measurement(row)
            )
            or (
                active_transition_target == "air"
                and source == "stereo_3d"
                and row_has_two_real_air_measurements(row)
                and not row_uses_short_gap_track(row)
            )
        )
        transition_step = court_px_distance(last_final_court_px, candidate_px)
        transition_max_step_px = min(float(args.ground_source_max_step_px), 50.0)
        transition_step_ok = transition_step is None or transition_step <= transition_max_step_px
        weak_transition = (
            not transition_has_real_anchor
            or source == "predicted_only"
            or row_uses_short_gap_track(row)
            or (source == "mono_ray_prior" and not mono_ray_transition_output_allowed(args))
            or not transition_step_ok
        )
        hide_transition = (
            (bool_arg(args, "transition_require_real_anchor", 1) and not transition_has_real_anchor)
            or source == "predicted_only"
            or row_uses_short_gap_track(row)
            or (source == "mono_ray_prior" and not mono_ray_transition_output_allowed(args))
            or not transition_step_ok
            or (bool_arg(args, "hide_weak_transition_rows", 1) and weak_transition)
        )
        if hide_transition:
            row["selected_family"] = "hidden"
            row["ball_court_px"] = None
            row["trusted_for_display"] = False
            row["court_source"] = "hidden"
            row["homography_allowed_for_final"] = False
            row["motion_allowed_for_final"] = False
            row["source_selection_reason"] = "weak_transition_hidden_real_observation_only"
            row["ground_air_transition_blend_used"] = False
            transition_stats["weak_transition_rows_hidden"] += 1
            transition_stats[row["physical_mode"]] += 1
            if age >= int(args.transition_frames):
                return row, active_transition_target, "", 0
            return row, stable_mode, active_transition_target, age

        if candidate_px is not None:
            alpha = transition_alpha(args, age)
            blend_start = last_final_court_px if last_final_court_px is not None else candidate_px
            blended_px = blend_court_px(candidate_px, blend_start, alpha)
            row["selected_family"] = "transition_blend"
            row["ball_court_px"] = float_list(blended_px, 2)
            row["trusted_for_display"] = True
            row["court_source"] = "transition_blend"
            row["homography_allowed_for_final"] = active_transition_target == "ground"
            row["motion_allowed_for_final"] = active_transition_target == "air"
            row["source_selection_reason"] = "transition_blend_real_observation_anchor"
            row["ground_air_transition_blend_used"] = True
            transition_stats["transition_blend_visible"] += 1
            transition_stats[row["physical_mode"]] += 1
            if age >= int(args.transition_frames):
                return row, active_transition_target, "", 0
            return row, stable_mode, active_transition_target, age

    if target_mode == "air":
        row["physical_mode"] = "air"
        row["mode"] = "air"
        row["homography_allowed_for_final"] = False
        row["motion_allowed_for_final"] = True
        if source == "stereo_3d" and motion_px is not None and row_has_two_real_air_measurements(row) and not row_uses_short_gap_track(row):
            row["selected_family"] = "air_3d_motion"
            row["ball_court_px"] = float_list(motion_px, 2)
            row["court_source"] = "motion_3d"
            row["trusted_for_display"] = True
            row["source_selection_reason"] = "air_uses_real_stereo_3d"
            return row, "air", "", 0
        if source == "mono_ray_prior" and motion_px is not None:
            if not real_observation_only_enabled(args):
                row["selected_family"] = "air_3d_motion"
                row["ball_court_px"] = float_list(motion_px, 2)
                row["court_source"] = "motion_3d"
                row["trusted_for_display"] = True
                row["source_selection_reason"] = "air_uses_mono_ray_prior_debug_policy"
                return row, "air", "", 0
            mono_ok, mono_reason = strict_mono_ray_final_gate(
                row,
                args,
                last_final_court_px,
                previous_trusted_frame_idx,
            )
            if mono_ok:
                row["selected_family"] = "air_3d_motion"
                row["ball_court_px"] = float_list(motion_px, 2)
                row["court_source"] = "motion_3d"
                row["trusted_for_display"] = True
                row["source_selection_reason"] = mono_reason
                return row, "air", "", 0
            row["selected_family"] = "hidden"
            row["ball_court_px"] = None
            row["trusted_for_display"] = False
            row["court_source"] = "hidden"
            row["source_selection_reason"] = mono_reason
            return row, stable_mode, "", 0
        if source == "predicted_only" and predicted_final_output_allowed(args) and motion_px is not None:
            row["selected_family"] = "predicted_only"
            row["ball_court_px"] = float_list(motion_px, 2)
            row["court_source"] = "predicted_only"
            row["trusted_for_display"] = True
            row["source_selection_reason"] = "predicted_only_debug_final_output"
            return row, "air", "", 0
        row["selected_family"] = "hidden"
        row["ball_court_px"] = None
        row["trusted_for_display"] = False
        row["court_source"] = "hidden"
        row["source_selection_reason"] = (
            "air_stereo_requires_two_real_detections"
            if source == "stereo_3d"
            else "air_motion_unavailable"
        )
        return row, stable_mode, "", 0

    if target_mode == "ground":
        row["physical_mode"] = "ground"
        row["mode"] = "ground"
        row["homography_allowed_for_final"] = True
        row["motion_allowed_for_final"] = False
        if (
            owner_px is not None
            and ground_owner_uses_real_measurement(row)
            and not ground_owner_uses_predicted_measurement(row)
        ):
            row["selected_family"] = "ground_owner_homography"
            row["ball_court_px"] = float_list(owner_px, 2)
            row["court_source"] = "ground_owner_homography"
            row["trusted_for_display"] = True
            row["source_selection_reason"] = "ground_uses_owner_homography"
            row["ground_hidden_reason"] = ""
            return row, "ground", "", 0
        row["selected_family"] = "hidden"
        row["ball_court_px"] = None
        row["trusted_for_display"] = False
        row["court_source"] = "hidden"
        row["source_selection_reason"] = (
            "ground_owner_homography_predicted_2d_rejected"
            if ground_owner_uses_predicted_measurement(row)
            else "ground_no_real_owner_observation"
            if not ground_owner_uses_real_measurement(row)
            else "ground_owner_homography_unavailable_or_rejected"
        )
        row["ground_hidden_reason"] = row["source_selection_reason"]
        return row, stable_mode, "", 0

    row["physical_mode"] = "unknown"
    row["mode"] = "unknown"
    row["selected_family"] = "hidden"
    row["ball_court_px"] = None
    row["trusted_for_display"] = False
    row["court_source"] = "hidden"
    row["homography_allowed_for_final"] = False
    row["motion_allowed_for_final"] = False
    row["source_selection_reason"] = "physical_mode_unknown"
    return row, stable_mode, "", 0


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    clean = [float(v) for v in values if np.isfinite(float(v))]
    if not clean:
        return None
    return float(np.percentile(np.asarray(clean, dtype=np.float64), q))


def median(values: Sequence[float]) -> Optional[float]:
    return percentile(values, 50.0)


def final_court_step_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    steps: List[float] = []
    for prev, cur in zip(rows, rows[1:]):
        step = court_px_distance(parse_point_2d(prev.get("ball_court_px")), parse_point_2d(cur.get("ball_court_px")))
        if step is not None:
            steps.append(float(step))
    return {
        "median_px": median(steps),
        "p90_px": percentile(steps, 90.0),
        "p95_px": percentile(steps, 95.0),
        "max_px": percentile(steps, 100.0),
        "large_gt_50_count": int(sum(1 for step in steps if step > 50.0)),
        "large_gt_80_count": int(sum(1 for step in steps if step > 80.0)),
        "large_gt_120_count": int(sum(1 for step in steps if step > 120.0)),
    }


def determine_frames(
    cam1_map: Dict[int, Optional[Tuple[float, float]]],
    cam2_map: Dict[int, Optional[Tuple[float, float]]],
    frames_arg: str,
    start_frame: int,
    max_frames: int,
    cam2_shift: int,
) -> List[int]:
    if frames_arg.strip():
        frames: List[int] = []
        for item in frames_arg.split(","):
            item = item.strip()
            if not item:
                continue
            frames.append(int(item))
        return sorted(dict.fromkeys(frames))

    if int(max_frames) > 0:
        return list(range(int(start_frame), int(start_frame) + int(max_frames)))

    all_frames = set(int(f) for f in cam1_map.keys())
    all_frames.update(int(f) - int(cam2_shift) for f in cam2_map.keys())
    if not all_frames:
        return []
    return list(range(min(all_frames), max(all_frames) + 1))


def build_report(
    rows: List[Dict[str, Any]],
    args: argparse.Namespace,
    cam1_path: str,
    cam2_path: str,
    court_shape: Tuple[int, int],
    source_counts: Counter,
    mode_counts: Counter,
    stereo_attempts: int,
    stereo_accepted: int,
    stereo_rejected: int,
    stereo_errors: List[float],
    mono_attempts: int,
    mono_accepted: int,
    mono_rejected: int,
    max_missing_age: int,
    rejection_reasons: Counter,
    height_sign: float,
    court_source_counts: Counter,
    assist_stats: Counter,
    homography_agreements_m: List[float],
    continuity_stats: Counter,
    pre_continuity_steps_px: List[float],
    post_continuity_steps_px: List[float],
    ownership_stats: Counter,
    transition_stats: Counter,
    track_2d_inputs: Dict[str, Any],
    track_2d_source_counts: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    heights = [float(r["height_m"]) for r in rows if r.get("height_m") is not None]
    speeds = [float(r["speed_mps"]) for r in rows if r.get("speed_mps") is not None]
    selected_family_counts = Counter(str(r.get("selected_family", "unknown")) for r in rows)
    physical_mode_counts = Counter(str(r.get("physical_mode", r.get("mode", "unknown"))) for r in rows)
    air_rows_using_homography_final = sum(
        1
        for r in rows
        if str(r.get("physical_mode")) == "air"
        and (
            str(r.get("selected_family")) == "ground_owner_homography"
            or "homography" in str(r.get("court_source", ""))
        )
    )
    ground_rows_using_motion_fallback_final = sum(
        1
        for r in rows
        if str(r.get("physical_mode")) == "ground"
        and str(r.get("court_source")) == "motion_3d_fallback"
        and parse_point_2d(r.get("ball_court_px")) is not None
    )
    hidden_long_gap_count = sum(
        1
        for r in rows
        if str(r.get("selected_family")) == "hidden"
        and str(r.get("source")) in {"missing", "predicted_only", "stereo_rejected"}
    )
    air_measurement_rows = [
        r
        for r in rows
        if str(r.get("physical_mode")) == "air" or str(r.get("selected_family")) == "air_3d_motion"
    ]
    air_measurement_sources = Counter(
        air_measurement_source_bucket(
            str(r.get("air_cam1_measurement_source", "missing")),
            str(r.get("air_cam2_measurement_source", "missing")),
        )
        for r in air_measurement_rows
    )
    for key in (
        "both_detected",
        "cam1_detected_cam2_short_gap_predicted",
        "cam1_short_gap_predicted_cam2_detected",
        "both_short_gap_predicted",
        "one_detected_one_missing",
        "no_real_detection",
    ):
        air_measurement_sources.setdefault(key, 0)

    def air_source_is_real(source: str) -> bool:
        return str(source) in {"raw_detected", "track_detected"}

    def air_source_is_predicted(source: str) -> bool:
        return str(source) == "short_gap_predicted"

    air_rows_using_predicted_2d = sum(1 for r in air_measurement_rows if bool(r.get("air_used_predicted_2d")))
    air_rows_using_raw_stereo = sum(
        1
        for r in air_measurement_rows
        if str(r.get("selected_family")) == "air_3d_motion"
        and str(r.get("source")) == "stereo_3d"
        and str(r.get("air_cam1_measurement_source")) == "raw_detected"
        and str(r.get("air_cam2_measurement_source")) == "raw_detected"
    )
    air_rows_using_one_raw_detection = sum(
        1
        for r in air_measurement_rows
        if air_source_is_real(str(r.get("air_cam1_measurement_source", "missing")))
        ^ air_source_is_real(str(r.get("air_cam2_measurement_source", "missing")))
    )
    air_rows_hidden_due_to_no_raw_detection = sum(
        1
        for r in air_measurement_rows
        if not air_source_is_real(str(r.get("air_cam1_measurement_source", "missing")))
        and not air_source_is_real(str(r.get("air_cam2_measurement_source", "missing")))
        and (not r.get("trusted_for_display") or str(r.get("selected_family")) == "hidden")
    )
    track_2d_usage_by_mode: Dict[str, Counter] = {
        "ground": Counter(),
        "air": Counter(),
        "transition": Counter(),
        "unknown": Counter(),
    }
    for r in rows:
        mode = str(r.get("physical_mode", r.get("mode", "unknown")))
        if mode == "ground":
            mode_key = "ground"
        elif mode == "air":
            mode_key = "air"
        elif mode.startswith("transition_"):
            mode_key = "transition"
        else:
            mode_key = "unknown"
        cam1_source = str(r.get("cam1_track_2d_source", "missing"))
        cam2_source = str(r.get("cam2_track_2d_source", "missing"))
        track_2d_usage_by_mode[mode_key][f"cam1:{cam1_source}"] += 1
        track_2d_usage_by_mode[mode_key][f"cam2:{cam2_source}"] += 1
        track_2d_usage_by_mode[mode_key][f"pair:{cam1_source}|{cam2_source}"] += 1
    raw_detections_only = bool(int(getattr(args, "air_use_raw_detections_only", 1)))
    allow_predicted_2d_for_air = (
        bool(int(getattr(args, "allow_predicted_2d_for_air", 0)))
        and not raw_detections_only
        and not real_observation_only_enabled(args)
    )
    ground_rows = [
        r
        for r in rows
        if str(r.get("physical_mode", r.get("mode", "unknown"))) == "ground"
        or str(r.get("selected_family")) == "ground_owner_homography"
    ]

    def ground_sources(row: Dict[str, Any]) -> Tuple[str, str]:
        return (
            str(row.get("ground_cam1_measurement_source", "missing")),
            str(row.get("ground_cam2_measurement_source", "missing")),
        )

    def owner_ground_sources(row: Dict[str, Any]) -> List[str]:
        owner = str(row.get("owner_camera") or row.get("ground_owner_candidate") or row.get("ground_owner") or "")
        cam1_source, cam2_source = ground_sources(row)
        if owner in {"cam1"}:
            return [cam1_source]
        if owner in {"cam2"}:
            return [cam2_source]
        if owner in {"both", "overlap"}:
            return [cam1_source, cam2_source]
        return [cam1_source, cam2_source]

    def owner_air_sources(row: Dict[str, Any]) -> List[str]:
        owner = str(row.get("owner_camera") or row.get("ground_owner_candidate") or row.get("ground_owner") or "")
        cam1_source = str(row.get("air_cam1_measurement_source", "missing"))
        cam2_source = str(row.get("air_cam2_measurement_source", "missing"))
        if owner in {"cam1"}:
            return [cam1_source]
        if owner in {"cam2"}:
            return [cam2_source]
        if owner in {"both", "overlap"}:
            return [cam1_source, cam2_source]
        return [cam1_source, cam2_source]

    def ground_hidden_reason(row: Dict[str, Any]) -> str:
        return str(
            row.get("ground_hidden_reason")
            or row.get("source_selection_reason")
            or row.get("homography_assist_reason")
            or "unknown"
        )

    ground_hidden_rows = [
        r
        for r in ground_rows
        if str(r.get("selected_family")) == "hidden" or not r.get("trusted_for_display")
    ]
    ground_hidden_by_reason = Counter(ground_hidden_reason(r) for r in ground_hidden_rows)
    ground_regression_diagnosis = {
        "ground_row_has_owner_raw_detection": int(
            sum(1 for r in ground_rows if "raw_detected" in owner_air_sources(r))
        ),
        "ground_row_has_owner_track_detected": int(
            sum(1 for r in ground_rows if "track_detected" in owner_ground_sources(r))
        ),
        "ground_row_has_owner_track_short_gap_predicted": int(
            sum(1 for r in ground_rows if "track_short_gap_predicted" in owner_ground_sources(r))
        ),
        "ground_row_has_owner_homography_point_but_selected_family_hidden": int(
            sum(
                1
                for r in ground_rows
                if parse_point_2d(r.get("owner_homography_court_px")) is not None
                and str(r.get("selected_family")) == "hidden"
            )
        ),
        "ground_row_hidden_because_raw_detection_missing": int(
            sum(
                1
                for r in ground_hidden_rows
                if "raw_detected" not in ground_sources(r)
            )
        ),
        "ground_row_hidden_because_track_source_short_gap_predicted_rejected": int(
            sum(
                1
                for r in ground_hidden_rows
                if "track_short_gap_predicted" in ground_sources(r)
            )
        ),
        "ground_row_hidden_because_owner_candidate_step_rejected": int(
            sum(
                1
                for r in ground_hidden_rows
                if "step_rejected" in (
                    ground_hidden_reason(r)
                    + "|"
                    + str(r.get("homography_assist_reason", ""))
                    + "|"
                    + str(r.get("ground_owner_reason", ""))
                )
            )
        ),
        "ground_row_hidden_because_smoother_filtered_it": 0,
    }
    final_rows = [
        r
        for r in rows
        if r.get("trusted_for_display") and parse_point_2d(r.get("ball_court_px")) is not None
    ]
    predicted_only_visible_final_points = sum(
        1 for r in final_rows if str(r.get("source")) == "predicted_only"
    )
    predicted_final_points_hidden = sum(
        1
        for r in rows
        if str(r.get("source")) == "predicted_only"
        and (not r.get("trusted_for_display") or parse_point_2d(r.get("ball_court_px")) is None)
    )
    short_gap_predicted_as_measurement = sum(
        1
        for r in final_rows
        if bool(r.get("air_used_predicted_2d"))
        or ground_owner_uses_predicted_measurement(r)
    )
    ground_short_gap_owner_rejected = sum(
        1
        for r in ground_rows
        if str(r.get("selected_family")) == "hidden"
        and (
            (
                str(r.get("ground_owner")) == "cam1"
                and str(r.get("cam1_track_2d_source")) == "short_gap_predicted"
            )
            or (
                str(r.get("ground_owner")) == "cam2"
                and str(r.get("cam2_track_2d_source")) == "short_gap_predicted"
            )
            or (
                str(r.get("ground_owner")) not in {"cam1", "cam2"}
                and (
                    str(r.get("cam1_track_2d_source")) == "short_gap_predicted"
                    or str(r.get("cam2_track_2d_source")) == "short_gap_predicted"
                )
            )
        )
    )
    mono_short_gap_measurement_rejected = sum(
        1
        for r in rows
        if str(r.get("air_cam1_measurement_source")) == "short_gap_predicted_rejected"
        or str(r.get("air_cam2_measurement_source")) == "short_gap_predicted_rejected"
    )
    predicted_2d_measurements_rejected = 0
    for r in rows:
        for camera_label in ("cam1", "cam2"):
            if str(r.get(f"{camera_label}_track_2d_source", "missing")) != "short_gap_predicted":
                continue
            ground_used = str(r.get(f"ground_{camera_label}_measurement_source", "missing")) == "track_short_gap_predicted"
            air_used = str(r.get(f"air_{camera_label}_measurement_source", "missing")) == "short_gap_predicted"
            if not ground_used and not air_used:
                predicted_2d_measurements_rejected += 1
    visible_rows_from_short_gap_predicted = sum(
        1
        for r in final_rows
        if bool(r.get("air_used_predicted_2d"))
        or ground_owner_uses_predicted_measurement(r)
        or bool(r.get("track_2d_bridge_only"))
    )
    mono_ray_rows_hidden = sum(
        1
        for r in rows
        if str(r.get("source")) == "mono_ray_prior"
        and (not r.get("trusted_for_display") or parse_point_2d(r.get("ball_court_px")) is None)
    )
    weak_transition_rows_hidden = sum(
        1
        for r in rows
        if str(r.get("source_selection_reason")) == "weak_transition_hidden_real_observation_only"
    )
    return {
        "diagnosis_only": False,
        "module": "ball_motion_fusion.py",
        "inputs": {
            "cam1_detections": cam1_path,
            "cam2_detections": cam2_path,
            "calibration": PATH_CALIBRATION_MATRIX,
            "court_shape": [int(court_shape[0]), int(court_shape[1])],
        },
        "track_2d_inputs": track_2d_inputs,
        "track_2d_source_counts": track_2d_source_counts,
        "config": {
            "fps": float(args.fps),
            "cam2_shift": int(args.cam2_shift),
            "height_sign": float(height_sign),
            "max_stereo_reproj_error_px": float(args.max_stereo_reproj_error_px),
            "max_speed_mps": float(args.max_speed_mps),
            "air_z_threshold_m": float(args.air_z_threshold_m),
            "ground_z_threshold_m": float(args.ground_z_threshold_m),
            "mode_air_enter_z_m": float(args.mode_air_enter_z_m),
            "mode_air_exit_z_m": float(args.mode_air_exit_z_m),
            "mode_min_frames": int(args.mode_min_frames),
            "transition_frames": int(args.transition_frames),
            "transition_alpha_start": float(args.transition_alpha_start),
            "prediction_gap_max_frames": int(args.prediction_gap_max_frames),
            "court_width_m": float(args.court_width_m),
            "court_height_m": float(args.court_height_m),
            "enable_ground_homography_assist": bool(int(args.enable_ground_homography_assist)),
            "ground_homography_agreement_m": float(args.ground_homography_agreement_m),
            "ground_homography_max_step_px": float(args.ground_homography_max_step_px),
            "ground_homography_blend_alpha": float(args.ground_homography_blend_alpha),
            "enable_ground_source_continuity": bool(int(args.enable_ground_source_continuity)),
            "ground_homography_hold_frames": int(args.ground_homography_hold_frames),
            "ground_source_max_step_px": float(args.ground_source_max_step_px),
            "ground_reentry_blend_alpha": float(args.ground_reentry_blend_alpha),
            "ground_fallback_blend_alpha": float(args.ground_fallback_blend_alpha),
            "enable_ground_camera_ownership": bool(int(args.enable_ground_camera_ownership)),
            "ownership_axis": str(args.ownership_axis),
            "cam1_side": str(args.cam1_side),
            "cam2_side": str(args.cam2_side),
            "ownership_split_m": float(args.ownership_split_m),
            "ownership_overlap_m": float(args.ownership_overlap_m),
            "ownership_hysteresis_m": float(args.ownership_hysteresis_m),
            "ownership_max_step_px": float(args.ownership_max_step_px),
            "ownership_smooth_alpha": float(args.ownership_smooth_alpha),
            "allow_nonowner_ground_fallback": bool(int(args.allow_nonowner_ground_fallback)),
            "enable_ground_air_transition_blend": bool(int(args.enable_ground_air_transition_blend)),
            "ground_air_transition_frames": int(args.ground_air_transition_frames),
            "ground_air_transition_alpha": float(args.ground_air_transition_alpha),
            "air_use_raw_detections_only": bool(int(args.air_use_raw_detections_only)),
            "allow_predicted_2d_for_air": bool(int(args.allow_predicted_2d_for_air))
            and not bool(int(args.air_use_raw_detections_only))
            and not real_observation_only_enabled(args),
            "real_observations_only": real_observation_only_enabled(args),
            "allow_predicted_2d_as_measurement": predicted_2d_measurements_allowed(args),
            "allow_predicted_final_output": predicted_final_output_allowed(args),
            "allow_mono_ray_transition_output": mono_ray_transition_output_allowed(args),
            "transition_require_real_anchor": bool_arg(args, "transition_require_real_anchor", 1),
            "hide_weak_transition_rows": bool_arg(args, "hide_weak_transition_rows", 1),
            "prefer_ground_homography_over_mono_ray": bool(
                int(args.prefer_ground_homography_over_mono_ray)
            ),
            "mono_ray_ground_override_max_step_px": float(args.mono_ray_ground_override_max_step_px),
            "mono_ray_ground_override_margin_px": float(args.mono_ray_ground_override_margin_px),
        },
        "frames_processed": int(len(rows)),
        "source_counts": dict(source_counts),
        "court_source_counts": dict(court_source_counts),
        "mode_counts": dict(mode_counts),
        "physical_mode_counts": dict(physical_mode_counts),
        "source_family_counts": dict(selected_family_counts),
        "selected_family_counts": dict(selected_family_counts),
        "air_measurement_sources": dict(air_measurement_sources),
        "air_rows_using_any_short_gap_predicted": int(
            sum(
                1
                for r in air_measurement_rows
                if air_source_is_predicted(str(r.get("air_cam1_measurement_source", "missing")))
                or air_source_is_predicted(str(r.get("air_cam2_measurement_source", "missing")))
            )
        ),
        "air_rows_using_only_short_gap_predicted": int(
            sum(
                1
                for r in air_measurement_rows
                if air_source_is_predicted(str(r.get("air_cam1_measurement_source", "missing")))
                and air_source_is_predicted(str(r.get("air_cam2_measurement_source", "missing")))
            )
        ),
        "air_measurement_policy": {
            "raw_detections_only": raw_detections_only,
            "allow_predicted_2d_for_air": allow_predicted_2d_for_air,
            "air_rows": int(len(air_measurement_rows)),
            "air_rows_using_predicted_2d": int(air_rows_using_predicted_2d),
            "air_rows_using_raw_stereo": int(air_rows_using_raw_stereo),
            "air_rows_using_one_raw_detection": int(air_rows_using_one_raw_detection),
            "air_rows_hidden_due_to_no_raw_detection": int(air_rows_hidden_due_to_no_raw_detection),
        },
        "ground_measurement_policy": {
            "ground_rows": int(len(ground_rows)),
            "ground_owner_homography_rows": int(selected_family_counts.get("ground_owner_homography", 0)),
            "ground_hidden_rows": int(len(ground_hidden_rows)),
            "ground_used_track_detected": int(
                sum(1 for r in ground_rows if "track_detected" in ground_sources(r))
            ),
            "ground_used_track_short_gap_predicted": int(
                sum(1 for r in ground_rows if "track_short_gap_predicted" in ground_sources(r))
            ),
            "ground_hidden_by_reason": dict(ground_hidden_by_reason),
        },
        "real_observation_only_policy": {
            "enabled": real_observation_only_enabled(args),
            "allow_predicted_2d_as_measurement": predicted_2d_measurements_allowed(args),
            "allow_predicted_final_output": predicted_final_output_allowed(args),
            "allow_mono_ray_transition_output": mono_ray_transition_output_allowed(args),
            "transition_require_real_anchor": bool_arg(args, "transition_require_real_anchor", 1),
            "predicted_2d_measurements_rejected": int(predicted_2d_measurements_rejected),
            "predicted_only_rows_hidden": int(predicted_final_points_hidden),
            "short_gap_owner_homography_rejected": int(ground_short_gap_owner_rejected),
            "mono_ray_rows_hidden": int(mono_ray_rows_hidden),
            "weak_transition_rows_hidden": int(weak_transition_rows_hidden),
            "visible_rows_from_short_gap_predicted": int(visible_rows_from_short_gap_predicted),
            "hide_weak_transition_rows": bool_arg(args, "hide_weak_transition_rows", 1),
            "short_gap_predicted_as_measurement": int(short_gap_predicted_as_measurement),
            "predicted_final_points_hidden": int(predicted_final_points_hidden),
            "predicted_only_visible_final_points": int(predicted_only_visible_final_points),
            "ground_short_gap_owner_rejected": int(ground_short_gap_owner_rejected),
            "mono_short_gap_measurement_rejected": int(mono_short_gap_measurement_rejected),
        },
        "ground_regression_diagnosis": ground_regression_diagnosis,
        "track_2d_usage_by_mode": {key: dict(counter) for key, counter in track_2d_usage_by_mode.items()},
        "air_rows_using_homography_final": int(air_rows_using_homography_final),
        "ground_rows_using_motion_fallback_final": int(ground_rows_using_motion_fallback_final),
        "transition_blend_count": int(selected_family_counts.get("transition_blend", 0)),
        "hidden_long_gap_count": int(hidden_long_gap_count),
        "trusted_for_display_count": int(sum(1 for r in rows if r.get("trusted_for_display"))),
        "stereo": {
            "attempts": int(stereo_attempts),
            "accepted": int(stereo_accepted),
            "rejected": int(stereo_rejected),
            "median_reproj_error_px": median(stereo_errors),
            "p90_reproj_error_px": percentile(stereo_errors, 90.0),
        },
        "mono_ray_prior": {
            "attempts": int(mono_attempts),
            "accepted": int(mono_accepted),
            "rejected": int(mono_rejected),
        },
        "prediction": {
            "predicted_only_count": int(source_counts.get("predicted_only", 0)),
            "missing_count": int(source_counts.get("missing", 0)),
            "max_missing_age": int(max_missing_age),
        },
        "height": {
            "min_m": percentile(heights, 0.0),
            "median_m": median(heights),
            "max_m": percentile(heights, 100.0),
        },
        "speed": {
            "median_mps": median(speeds),
            "p90_mps": percentile(speeds, 90.0),
            "max_mps": percentile(speeds, 100.0),
        },
        "ground_homography_assist": {
            "enabled": bool(int(args.enable_ground_homography_assist)),
            "used": int(assist_stats.get("used", 0)),
            "both_camera_agree_used": int(assist_stats.get("both_camera_agree_used", 0)),
            "single_camera_used": int(assist_stats.get("single_camera_used", 0)),
            "mono_ray_ground_override": int(assist_stats.get("mono_ray_ground_override", 0)),
            "mono_ray_ground_override_step_rejected": int(
                assist_stats.get("mono_ray_ground_override_step_rejected", 0)
            ),
            "mono_ray_ground_override_bounds_rejected": int(
                assist_stats.get("mono_ray_ground_override_bounds_rejected", 0)
            ),
            "mono_ray_ground_override_unavailable": int(
                assist_stats.get("mono_ray_ground_override_unavailable", 0)
            ),
            "rejected_disagreement": int(assist_stats.get("rejected_disagreement", 0)),
            "rejected_step": int(assist_stats.get("rejected_step", 0)),
            "median_agreement_m": median(homography_agreements_m),
            "p90_agreement_m": percentile(homography_agreements_m, 90.0),
        },
        "ground_source_continuity": {
            "enabled": bool(int(args.enable_ground_source_continuity)),
            "used": int(continuity_stats.get("used", 0)),
            "reentry_blend": int(continuity_stats.get("reentry_blend", 0)),
            "hold_last_good_homography": int(continuity_stats.get("hold_last_good_homography", 0)),
            "hold_blend": int(continuity_stats.get("hold_blend", 0)),
            "max_pre_continuity_step_px": percentile(pre_continuity_steps_px, 100.0),
            "max_post_continuity_step_px": percentile(post_continuity_steps_px, 100.0),
        },
        "ground_camera_ownership": {
            "enabled": bool(int(args.enable_ground_camera_ownership)),
            "used": int(ownership_stats.get("used", 0)),
            "cam1_used": int(ownership_stats.get("cam1_used", 0)),
            "cam2_used": int(ownership_stats.get("cam2_used", 0)),
            "overlap_both_used": int(ownership_stats.get("overlap_both_used", 0)),
            "nonowner_fallback_used": int(ownership_stats.get("nonowner_fallback_used", 0)),
            "candidate_step_rejected": int(ownership_stats.get("candidate_step_rejected", 0)),
            "owner_switch_count": int(ownership_stats.get("owner_switch_count", 0)),
        },
        "ground_air_transition_blend": {
            "enabled": bool(int(args.enable_ground_air_transition_blend)),
            "used": int(transition_stats.get("used", 0)),
        },
        "final_court_step_stats": final_court_step_stats(rows),
        "rejection_reasons": dict(rejection_reasons),
        "sample_rows": rows[:SAMPLE_ROWS_LIMIT],
    }


def process(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cam1_map, cam1_path = load_detection_map(1, args.cam1_detections)
    cam2_map, cam2_path = load_detection_map(2, args.cam2_detections)
    cam1_track_map, cam1_track_path = load_track_2d_map(args.cam1_track_2d) if bool(int(args.prefer_track_2d)) else ({}, "")
    cam2_track_map, cam2_track_path = load_track_2d_map(args.cam2_track_2d) if bool(int(args.prefer_track_2d)) else ({}, "")
    cam1_info = load_camera_info(1)
    cam2_info = load_camera_info(2)
    height_sign = infer_height_sign([cam1_info, cam2_info])
    court_shape = court_shape_from_image()
    homography_infos = load_homography_infos()
    cam1_homography = get_homography_matrix(homography_infos, 1, 0)
    cam2_homography = get_homography_matrix(homography_infos, 2, 0)
    frames = determine_frames(
        cam1_map,
        cam2_map,
        args.frames,
        args.start_frame,
        args.max_frames,
        args.cam2_shift,
    )

    rows: List[Dict[str, Any]] = []
    source_counts: Counter = Counter()
    court_source_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    rejection_reasons: Counter = Counter()
    assist_stats: Counter = Counter()
    continuity_stats: Counter = Counter()
    ownership_stats: Counter = Counter()
    transition_stats: Counter = Counter()
    cam1_track_source_counts: Counter = Counter()
    cam2_track_source_counts: Counter = Counter()
    homography_agreements_m: List[float] = []
    pre_continuity_steps_px: List[float] = []
    post_continuity_steps_px: List[float] = []
    stereo_attempts = 0
    stereo_accepted = 0
    stereo_rejected = 0
    stereo_errors: List[float] = []
    mono_attempts = 0
    mono_accepted = 0
    mono_rejected = 0
    max_missing_age = 0
    state: Optional[TrackState] = None
    previous_trusted_court_px: Optional[Tuple[float, float]] = None
    previous_trusted_frame_idx: Optional[int] = None
    last_final_court_px: Optional[Tuple[float, float]] = None
    last_ground_homography_px: Optional[Tuple[float, float]] = None
    last_ground_homography_frame: Optional[int] = None
    last_court_source = ""
    ground_homography_hold_age = 0
    previous_ground_owner = "unknown"
    previous_field_m: Optional[Tuple[float, float]] = None
    stable_physical_mode = "unknown"
    transition_target = ""
    transition_age = 0
    air_evidence_count = 0
    ground_evidence_count = 0
    prefer_track_2d = bool(int(args.prefer_track_2d))
    air_raw_detections_only = bool(int(args.air_use_raw_detections_only))
    allow_predicted_2d_for_air = (
        bool(int(args.allow_predicted_2d_for_air))
        and not air_raw_detections_only
        and not real_observation_only_enabled(args)
    )
    allow_predicted_2d_as_measurement = predicted_2d_measurements_allowed(args)
    air_policy_name = "raw_detected_only" if air_raw_detections_only else "raw_detected_preferred"

    for frame_idx in frames:
        raw_cam1_point = cam1_map.get(int(frame_idx))
        cam2_frame = int(frame_idx) + int(args.cam2_shift)
        raw_cam2_point = cam2_map.get(cam2_frame)
        cam1_track_point = raw_cam1_point
        cam2_track_point = raw_cam2_point
        cam1_track_source = "detected" if raw_cam1_point is not None else "missing"
        cam2_track_source = "detected" if raw_cam2_point is not None else "missing"
        cam1_track_confidence = 1.0 if raw_cam1_point is not None else 0.0
        cam2_track_confidence = 1.0 if raw_cam2_point is not None else 0.0
        if cam1_track_map:
            cam1_track_point, cam1_track_source, cam1_track_confidence, _cam1_gap_age = track_point_for_frame(cam1_track_map, int(frame_idx))
        if cam2_track_map:
            cam2_track_point, cam2_track_source, cam2_track_confidence, _cam2_gap_age = track_point_for_frame(cam2_track_map, cam2_frame)
        ground_cam1_point = select_ground_point(
            raw_cam1_point,
            cam1_track_point,
            cam1_track_source,
            prefer_track_2d,
            allow_predicted_2d_as_measurement,
        )
        ground_cam2_point = select_ground_point(
            raw_cam2_point,
            cam2_track_point,
            cam2_track_source,
            prefer_track_2d,
            allow_predicted_2d_as_measurement,
        )
        ground_cam1_source = ground_measurement_source(
            raw_cam1_point,
            cam1_track_point,
            cam1_track_source,
            prefer_track_2d,
            allow_predicted_2d_as_measurement,
        )
        ground_cam2_source = ground_measurement_source(
            raw_cam2_point,
            cam2_track_point,
            cam2_track_source,
            prefer_track_2d,
            allow_predicted_2d_as_measurement,
        )
        air_cam1_point, air_cam1_source, air_cam1_used_predicted = select_air_measurement_point(
            raw_cam1_point,
            cam1_track_point,
            cam1_track_source,
            raw_detections_only=air_raw_detections_only,
            allow_predicted_2d_for_air=allow_predicted_2d_for_air,
        )
        air_cam2_point, air_cam2_source, air_cam2_used_predicted = select_air_measurement_point(
            raw_cam2_point,
            cam2_track_point,
            cam2_track_source,
            raw_detections_only=air_raw_detections_only,
            allow_predicted_2d_for_air=allow_predicted_2d_for_air,
        )
        air_used_predicted_2d = bool(air_cam1_used_predicted or air_cam2_used_predicted)
        cam1_point = air_cam1_point
        cam2_point = air_cam2_point
        cam1_track_source_counts[cam1_track_source] += 1
        cam2_track_source_counts[cam2_track_source] += 1
        predicted_xyz, prediction_dt = predict_state(state, int(frame_idx), float(args.fps))
        previous_position = None if state is None else state.position_xyz.copy()
        previous_mode = "unknown" if state is None else state.mode

        row: Optional[Dict[str, Any]] = None
        stereo_failed_reason = ""
        mono_failed_reason = ""

        if cam1_point is not None and cam2_point is not None:
            stereo_attempts += 1
            point3d = triangulate_stereo_point(cam1_point, cam2_point, cam1_info, cam2_info)
            reproj1, reproj2 = compute_reprojection_errors(point3d, cam1_point, cam2_point, cam1_info, cam2_info)
            cur_speed = speed_from(previous_position, point3d, prediction_dt)
            stereo_errors.extend([e for e in (reproj1, reproj2) if e is not None])
            valid = True
            reasons: List[str] = []
            if not is_in_world_bounds(point3d):
                valid = False
                reasons.append("world_bounds")
            if reproj1 is None or reproj2 is None:
                valid = False
                reasons.append("reprojection_unavailable")
            else:
                if reproj1 > float(args.max_stereo_reproj_error_px):
                    valid = False
                    reasons.append("cam1_reproj_error")
                if reproj2 > float(args.max_stereo_reproj_error_px):
                    valid = False
                    reasons.append("cam2_reproj_error")
            if cur_speed is not None and cur_speed > float(args.max_speed_mps):
                valid = False
                reasons.append("speed")

            if valid:
                height = height_from_world_z(float(point3d[2]), height_sign)
                mode = classify_ground_air(
                    height,
                    cur_speed,
                    previous_mode,
                    air_z_threshold_m=args.air_z_threshold_m,
                    ground_z_threshold_m=args.ground_z_threshold_m,
                )
                confidence = STEREO_BASE_CONFIDENCE
                max_reproj = max(float(reproj1 or 0.0), float(reproj2 or 0.0))
                confidence -= min(0.20, max_reproj / max(1e-9, float(args.max_stereo_reproj_error_px)) * 0.20)
                track_sources = [
                    "short_gap_predicted" if air_cam1_source == "short_gap_predicted" else "detected",
                    "short_gap_predicted" if air_cam2_source == "short_gap_predicted" else "detected",
                ]
                track_confidences = [
                    cam1_track_confidence if air_cam1_source == "short_gap_predicted" else 1.0,
                    cam2_track_confidence if air_cam2_source == "short_gap_predicted" else 1.0,
                ]
                bridge_only = track_sources_are_bridge_only(track_sources)
                confidence = min(confidence, track_confidence_scale(track_sources, track_confidences))
                state = update_state_from_measurement(
                    state,
                    int(frame_idx),
                    point3d,
                    "stereo_3d",
                    mode,
                    float(args.fps),
                    velocity_blend=1.0,
                )
                stereo_accepted += 1
                row = make_output_row(
                    frame_idx,
                    "stereo_3d",
                    point3d,
                    court_shape,
                    args.court_width_m,
                    args.court_height_m,
                    cam1_point,
                    cam2_point,
                    reproj1,
                    reproj2,
                    cur_speed,
                    mode,
                    confidence,
                    not bridge_only,
                    "valid_stereo_reprojection" + ("_track_2d_bridge_only" if bridge_only else ""),
                    height_sign,
                )
                attach_track_2d_info(
                    row,
                    cam1_track_source,
                    cam2_track_source,
                    cam1_track_confidence,
                    cam2_track_confidence,
                    bridge_only,
                )
            else:
                stereo_rejected += 1
                stereo_failed_reason = "|".join(reasons) if reasons else "stereo_invalid"
                rejection_reasons[stereo_failed_reason] += 1

        if row is None and (cam1_point is not None or cam2_point is not None) and predicted_xyz is not None and state is not None:
            ray_candidates: List[Tuple[str, np.ndarray, float, Optional[float], Optional[float]]] = []
            if cam1_point is not None:
                mono_attempts += 1
                try:
                    point, dist_to_prediction = select_mono_ray_point(cam1_point, cam1_info, predicted_xyz)
                    err1, err2 = compute_reprojection_errors(point, cam1_point, None, cam1_info, cam2_info)
                    ray_candidates.append(("cam1", point, dist_to_prediction, err1, err2))
                except Exception:
                    mono_rejected += 1
                    rejection_reasons["mono_cam1_ray_failed"] += 1
            if cam2_point is not None:
                mono_attempts += 1
                try:
                    point, dist_to_prediction = select_mono_ray_point(cam2_point, cam2_info, predicted_xyz)
                    err1, err2 = compute_reprojection_errors(point, None, cam2_point, cam1_info, cam2_info)
                    ray_candidates.append(("cam2", point, dist_to_prediction, err1, err2))
                except Exception:
                    mono_rejected += 1
                    rejection_reasons["mono_cam2_ray_failed"] += 1

            ray_candidates.sort(key=lambda item: item[2])
            for camera_label, ray_point, dist_to_prediction, err1, err2 in ray_candidates:
                mono_track_source = air_cam1_source if camera_label == "cam1" else air_cam2_source
                mono_track_confidence = cam1_track_confidence if camera_label == "cam1" else cam2_track_confidence
                bridge_only = mono_track_source == "short_gap_predicted"
                blended = (1.0 - MONO_MEASUREMENT_WEIGHT) * predicted_xyz + MONO_MEASUREMENT_WEIGHT * ray_point
                cur_speed = speed_from(previous_position, blended, prediction_dt)
                if not is_in_world_bounds(blended):
                    mono_rejected += 1
                    rejection_reasons[f"mono_{camera_label}_world_bounds"] += 1
                    continue
                if cur_speed is not None and cur_speed > float(args.max_speed_mps):
                    mono_rejected += 1
                    rejection_reasons[f"mono_{camera_label}_speed"] += 1
                    continue

                height = height_from_world_z(float(blended[2]), height_sign)
                mode = classify_ground_air(
                    height,
                    cur_speed,
                    previous_mode,
                    air_z_threshold_m=args.air_z_threshold_m,
                    ground_z_threshold_m=args.ground_z_threshold_m,
                )
                confidence = max(0.15, MONO_BASE_CONFIDENCE - min(0.25, dist_to_prediction / 10.0))
                if mono_track_source in {"raw_detected", "track_detected", "short_gap_predicted"}:
                    confidence = min(
                        confidence,
                        1.0
                        if mono_track_source in {"raw_detected", "track_detected"}
                        else max(0.15, min(0.45, mono_track_confidence)),
                    )
                state = update_state_from_measurement(
                    state,
                    int(frame_idx),
                    blended,
                    "mono_ray_prior",
                    mode,
                    float(args.fps),
                    velocity_blend=MONO_VELOCITY_BLEND,
                )
                mono_accepted += 1
                row = make_output_row(
                    frame_idx,
                    "mono_ray_prior",
                    blended,
                    court_shape,
                    args.court_width_m,
                    args.court_height_m,
                    cam1_point,
                    cam2_point,
                    err1,
                    err2,
                    cur_speed,
                    mode,
                    confidence,
                    not bridge_only,
                    f"ray_closest_to_prediction_{camera_label}" + ("_track_2d_bridge_only" if bridge_only else ""),
                    height_sign,
                )
                attach_track_2d_info(
                    row,
                    cam1_track_source,
                    cam2_track_source,
                    cam1_track_confidence,
                    cam2_track_confidence,
                    bridge_only,
                )
                break

            if row is None and ray_candidates:
                mono_failed_reason = "mono_ray_prior_rejected"
                rejection_reasons["mono_all_candidates_rejected"] += 1

        if row is None and cam1_point is None and cam2_point is None and predicted_xyz is not None and state is not None:
            next_missing_age = int(state.missing_age) + 1
            max_missing_age = max(max_missing_age, next_missing_age)
            if next_missing_age <= int(args.prediction_gap_max_frames) and is_in_world_bounds(predicted_xyz):
                mode = classify_ground_air(
                    height_from_world_z(float(predicted_xyz[2]), height_sign),
                    None,
                    previous_mode,
                    air_z_threshold_m=args.air_z_threshold_m,
                    ground_z_threshold_m=args.ground_z_threshold_m,
                )
                confidence = max(
                    0.05,
                    PREDICTED_BASE_CONFIDENCE
                    * (1.0 - float(next_missing_age) / float(max(1, args.prediction_gap_max_frames + 1))),
                )
                state = TrackState(
                    position_xyz=np.asarray(predicted_xyz, dtype=np.float64),
                    velocity_xyz=state.velocity_xyz.copy(),
                    last_frame_idx=int(frame_idx),
                    last_source="predicted_only",
                    missing_age=next_missing_age,
                    mode=mode,
                )
                row = make_output_row(
                    frame_idx,
                    "predicted_only",
                    predicted_xyz,
                    court_shape,
                    args.court_width_m,
                    args.court_height_m,
                    None,
                    None,
                    None,
                    None,
                    float(np.linalg.norm(state.velocity_xyz)),
                    mode,
                    confidence,
                    False,
                    "short_gap_constant_velocity_prediction",
                    height_sign,
                )
            else:
                source = "missing"
                reason = "prediction_gap_exceeded" if next_missing_age > int(args.prediction_gap_max_frames) else "prediction_out_of_bounds"
                row = make_output_row(
                    frame_idx,
                    source,
                    None,
                    court_shape,
                    args.court_width_m,
                    args.court_height_m,
                    None,
                    None,
                    None,
                    None,
                    None,
                    "unknown",
                    0.0,
                    False,
                    reason,
                    height_sign,
                )

        if row is None:
            if cam1_point is not None and cam2_point is not None and stereo_failed_reason:
                source = "stereo_rejected"
                reason = stereo_failed_reason
            elif cam1_point is not None or cam2_point is not None:
                source = "missing"
                reason = mono_failed_reason or ("no_prior_for_mono_ray" if state is None else "mono_ray_prior_unavailable")
                rejection_reasons[reason] += 1
            else:
                source = "missing"
                reason = "no_detection_no_prior"
            row = make_output_row(
                frame_idx,
                source,
                None,
                court_shape,
                args.court_width_m,
                args.court_height_m,
                cam1_point,
                cam2_point,
                None,
                None,
                None,
                "unknown",
                0.0,
                False,
                reason,
                height_sign,
            )

        if "cam1_track_2d_source" not in row:
            attach_track_2d_info(
                row,
                cam1_track_source,
                cam2_track_source,
                cam1_track_confidence,
                cam2_track_confidence,
                False,
            )
        attach_ground_measurement_points(row, ground_cam1_point, ground_cam2_point, ground_cam1_source, ground_cam2_source)
        attach_air_measurement_info(
            row,
            air_policy_name,
            air_cam1_source,
            air_cam2_source,
            air_used_predicted_2d,
        )

        row = apply_ground_homography_assist(
            row,
            cam1_homography,
            cam2_homography,
            court_shape,
            args,
            previous_trusted_court_px,
            previous_trusted_frame_idx,
            previous_ground_owner,
            previous_field_m,
            assist_stats,
            ownership_stats,
            homography_agreements_m,
        )
        target_mode, air_evidence_count, ground_evidence_count = target_physical_mode(
            row,
            args,
            stable_physical_mode,
            air_evidence_count,
            ground_evidence_count,
        )
        row, stable_physical_mode, transition_target, transition_age = apply_mode_separated_source_policy(
            row,
            args,
            target_mode,
            stable_physical_mode,
            transition_target,
            transition_age,
            last_final_court_px,
            previous_trusted_frame_idx,
            transition_stats,
        )
        source_counts[str(row["source"])] += 1
        court_source_counts[str(row.get("court_source", "motion_3d_fallback"))] += 1
        mode_counts[str(row.get("physical_mode", row["mode"]))] += 1
        final_court_px = parse_point_2d(row.get("ball_court_px"))
        if row.get("trusted_for_display") and final_court_px is not None:
            previous_trusted_court_px = final_court_px
            previous_trusted_frame_idx = int(frame_idx)
            last_final_court_px = final_court_px
            last_court_source = str(row.get("court_source", ""))
            field_m = parse_point_2d(row.get("ball_field_m"))
            if field_m is not None:
                previous_field_m = field_m
            if str(row.get("physical_mode")) == "ground":
                owner_candidate = str(row.get("ground_owner_candidate", "none"))
                owner = str(row.get("ground_owner", "unknown"))
                if owner_candidate in {"cam1", "cam2"}:
                    previous_ground_owner = owner_candidate
                elif owner in {"cam1", "cam2"}:
                    previous_ground_owner = owner
            if str(row.get("court_source")) == "ground_owner_homography":
                last_ground_homography_px = final_court_px
                last_ground_homography_frame = int(frame_idx)
                ground_homography_hold_age = 0
        rows.append(row)

    report = build_report(
        rows,
        args,
        cam1_path,
        cam2_path,
        court_shape,
        source_counts,
        mode_counts,
        stereo_attempts,
        stereo_accepted,
        stereo_rejected,
        stereo_errors,
        mono_attempts,
        mono_accepted,
        mono_rejected,
        max_missing_age,
        rejection_reasons,
        height_sign,
        court_source_counts,
        assist_stats,
        homography_agreements_m,
        continuity_stats,
        pre_continuity_steps_px,
        post_continuity_steps_px,
        ownership_stats,
        transition_stats,
        {
            "cam1": cam1_track_path,
            "cam2": cam2_track_path,
            "prefer_track_2d": bool(int(args.prefer_track_2d)),
        },
        {
            "cam1": dict(cam1_track_source_counts),
            "cam2": dict(cam2_track_source_counts),
        },
    )
    return rows, report


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_report(path: str, report: Dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrated 3D/ray ball motion fusion.")
    default_out_dir = os.path.join(PATH_VIDEOS, "ball_2d_map_fusion")
    parser.add_argument("--cam1-detections", default="", help="Optional explicit cam1 detection PKL path.")
    parser.add_argument("--cam2-detections", default="", help="Optional explicit cam2 detection PKL path.")
    parser.add_argument("--cam1-track-2d", default="", help="Optional cam1 2D track JSONL from trackBallDetections2D.py.")
    parser.add_argument("--cam2-track-2d", default="", help="Optional cam2 2D track JSONL from trackBallDetections2D.py.")
    parser.add_argument("--prefer-track-2d", type=int, default=1, help="1: use 2D track rows instead of raw detections when track files exist.")
    parser.add_argument("--air-use-raw-detections-only", type=int, default=1, help="1: air stereo/ray measurements use raw detection PKLs only.")
    parser.add_argument("--allow-predicted-2d-for-air", type=int, default=0, help="Optional comparison mode; default rejects short-gap 2D predictions for air.")
    parser.add_argument("--allow-predicted-2d-as-measurement", type=int, default=0, help="Optional debug mode; default rejects short-gap 2D predictions as final measurements.")
    parser.add_argument("--real-observations-only", type=int, default=1, help="1: real detections anchor final output; predictions remain diagnostic.")
    parser.add_argument("--allow-predicted-final-output", type=int, default=0, help="Optional debug mode; only applies when --real-observations-only 0.")
    parser.add_argument("--allow-mono-ray-transition-output", type=int, default=0, help="Optional debug mode for mono-ray transition visibility.")
    parser.add_argument("--transition-require-real-anchor", type=int, default=1, help="1: transition rows require a real detection-backed anchor.")
    parser.add_argument("--hide-weak-transition-rows", type=int, default=1, help="1: hide weak transition rows for offline interpolation.")
    parser.add_argument(
        "--output-jsonl",
        default=os.path.join(default_out_dir, "ball_motion_fused.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--output-report",
        default=os.path.join(default_out_dir, "ball_motion_fused_report.json"),
        help="Output report JSON path.",
    )
    parser.add_argument("--frames", default="", help="Comma-separated exact frame list, e.g. 151,152,153.")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame for --max-frames mode.")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all available frames.")
    parser.add_argument("--fps", type=float, default=25.0, help="Frame rate for constant-velocity updates.")
    parser.add_argument("--cam2-shift", type=int, default=0, help="cam2 lookup frame = frame_idx + cam2_shift.")
    parser.add_argument("--max-stereo-reproj-error-px", type=float, default=8.0)
    parser.add_argument("--max-speed-mps", type=float, default=45.0)
    parser.add_argument("--air-z-threshold-m", type=float, default=0.25)
    parser.add_argument("--ground-z-threshold-m", type=float, default=0.25)
    parser.add_argument("--mode-air-enter-z-m", type=float, default=0.35)
    parser.add_argument("--mode-air-exit-z-m", type=float, default=0.18)
    parser.add_argument("--mode-min-frames", type=int, default=3)
    parser.add_argument("--transition-frames", type=int, default=3)
    parser.add_argument("--transition-alpha-start", type=float, default=0.35)
    parser.add_argument("--prediction-gap-max-frames", type=int, default=10)
    parser.add_argument("--court-width-m", type=float, default=45.0)
    parser.add_argument("--court-height-m", type=float, default=25.5)
    parser.add_argument("--enable-ground-homography-assist", type=int, default=1)
    parser.add_argument("--ground-homography-agreement-m", type=float, default=1.5)
    parser.add_argument("--ground-homography-max-step-px", type=float, default=80.0)
    parser.add_argument("--ground-homography-blend-alpha", type=float, default=0.75)
    parser.add_argument("--enable-ground-source-continuity", type=int, default=1)
    parser.add_argument("--ground-homography-hold-frames", type=int, default=8)
    parser.add_argument("--ground-source-max-step-px", type=float, default=80.0)
    parser.add_argument("--ground-reentry-blend-alpha", type=float, default=0.35)
    parser.add_argument("--ground-fallback-blend-alpha", type=float, default=0.25)
    parser.add_argument("--enable-ground-camera-ownership", type=int, default=1)
    parser.add_argument("--ownership-axis", default="x")
    parser.add_argument("--cam1-side", default="right")
    parser.add_argument("--cam2-side", default="left")
    parser.add_argument("--ownership-split-m", type=float, default=22.5)
    parser.add_argument("--ownership-overlap-m", type=float, default=3.0)
    parser.add_argument("--ownership-hysteresis-m", type=float, default=1.5)
    parser.add_argument("--ownership-max-step-px", type=float, default=90.0)
    parser.add_argument("--ownership-smooth-alpha", type=float, default=0.70)
    parser.add_argument("--allow-nonowner-ground-fallback", type=int, default=1)
    parser.add_argument("--prefer-ground-homography-over-mono-ray", type=int, default=1)
    parser.add_argument("--mono-ray-ground-override-max-step-px", type=float, default=120.0)
    parser.add_argument("--mono-ray-ground-override-margin-px", type=float, default=180.0)
    parser.add_argument("--enable-ground-air-transition-blend", type=int, default=1)
    parser.add_argument("--ground-air-transition-frames", type=int, default=3)
    parser.add_argument("--ground-air-transition-alpha", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, report = process(args)
    write_jsonl(args.output_jsonl, rows)
    write_report(args.output_report, report)
    log(f"wrote rows={len(rows)} to {args.output_jsonl}")
    log(f"wrote report to {args.output_report}")
    log(f"source_counts={report.get('source_counts')}")
    log(f"court_source_counts={report.get('court_source_counts')}")
    log(f"mode_counts={report.get('mode_counts')}")


if __name__ == "__main__":
    main()
