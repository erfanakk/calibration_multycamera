"""
Create bounded still-frame review sheets for bad 2D court-map fusion frames.

This is a diagnosis-only tool. It reads existing detection/fusion/video assets and
writes still JPG sheets plus a small JSON/TXT report. It does not modify fusion,
calibration, detection, or video pipeline files.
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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)
if current_path not in sys.path:
    sys.path.append(current_path)

# Compatibility shim for loading pickled CameraInfo objects that reference module name "cameraInfo".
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
    PATH_FRAME_DISTORTED,
    PATH_VIDEOS,
    VALID_CAMERA_NUMBERS,
)
from utils.utils import load_pickle, take_info_camera  # type: ignore

import viewBall2D3DVideo as viewer  # noqa: E402


DEFAULT_FRAMES = "151,152,153,154,163,164"
PANEL_W = 640
PANEL_H = 360
DETECTIONS_STORED_AS_UNDISTORTED = True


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
    if value is None or not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def point_to_json(value: Optional[Tuple[float, float]]) -> Optional[List[float]]:
    if value is None:
        return None
    return [float(value[0]), float(value[1])]


def normalize_frame_dict(frame_dict: Any) -> Dict[int, Optional[Tuple[float, float]]]:
    out: Dict[int, Optional[Tuple[float, float]]] = {}
    if not isinstance(frame_dict, dict):
        return out
    for key, value in frame_dict.items():
        try:
            frame_idx = int(key)
        except (TypeError, ValueError):
            continue
        out[frame_idx] = parse_point_2d(value)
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
    if isinstance(payload, dict) and str(camera_number) in payload:
        return True
    return False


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


def load_json_file(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {}


def detection_path_from_report(report: Dict[str, Any], camera_number: int) -> Optional[str]:
    inputs = report.get("inputs", {})
    if not isinstance(inputs, dict):
        return None
    key = f"cam{camera_number}_detection_file"
    path = inputs.get(key)
    if isinstance(path, str) and os.path.exists(path):
        return path
    return None


def load_detection_payload(camera_number: int, root_cause_report: Dict[str, Any], use_report_detections: bool) -> Tuple[Dict[str, Any], str]:
    path = None
    if use_report_detections:
        path = detection_path_from_report(root_cause_report, camera_number)
    path = path or find_latest_detection_file(camera_number)
    if path is None:
        raise FileNotFoundError(f"No detection PKL found for camera {camera_number}.")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unsupported detection payload for camera {camera_number}: {path}")
    return payload, path


def load_viewer_data(camera_number: int, root_cause_report: Dict[str, Any], use_report_detections: bool) -> Dict[str, Any]:
    if not use_report_detections:
        return viewer.prepare_data(camera_number)

    payload, detection_path = load_detection_payload(camera_number, root_cause_report, use_report_detections=True)
    video_path = resolve_video_path(payload, camera_number)
    if video_path is None:
        raise FileNotFoundError(f"No video path found for camera {camera_number}.")
    detections = extract_detections(payload, camera_number)
    keys = sorted(detections.keys())
    return {
        "video_path": video_path,
        "detections_2d": detections,
        "points3d_by_frame": {},
        "frame_start": int(keys[0]) if keys else 0,
        "frame_end": int(keys[-1]) if keys else 0,
        "detection_file": detection_path,
        "points3d_file": "",
    }


def extract_detections(payload: Dict[str, Any], camera_number: int) -> Dict[int, Optional[Tuple[float, float]]]:
    if isinstance(payload.get("detections"), dict):
        return normalize_frame_dict(payload["detections"])

    merged: Dict[Any, Any] = {}
    cam_blob = payload.get(str(camera_number), {})
    if isinstance(cam_blob, dict):
        for maybe_action_dict in cam_blob.values():
            if isinstance(maybe_action_dict, dict):
                merged.update(maybe_action_dict)
    return normalize_frame_dict(merged)


def resolve_video_path(detection_payload: Dict[str, Any], camera_number: int) -> Optional[str]:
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
    for directory in dirs:
        if not directory:
            continue
        for filename in candidates:
            path = os.path.join(directory, filename)
            if os.path.exists(path):
                return path
    return None


def load_fusion_rows(jsonl_path: str) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
                frame_idx = int(row.get("frame_idx"))
            except Exception:
                continue
            rows[frame_idx] = row
    return rows


def find_court_reference_image() -> Optional[str]:
    candidates = [
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.png"),
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, "cam_0.jpeg"),
        os.path.join(PATH_FRAME_DISTORTED, "0.png"),
        os.path.join(PATH_FRAME_DISTORTED, "0.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, "0.jpeg"),
        PATH_COURT,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def load_camera_info(camera_number: int) -> Any:
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    info, _ = take_info_camera(camera_number, camera_infos)
    return info


def triangulation_point_to_video_pixel(point_xy: Optional[Tuple[float, float]], camera_info: Any) -> Optional[Tuple[float, float]]:
    if point_xy is None:
        return None
    if hasattr(viewer, "triangulation_point_to_video_pixel"):
        return viewer.triangulation_point_to_video_pixel(point_xy, camera_info)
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


def read_video_frames(video_path: str, frames: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    output: Dict[int, Dict[str, Any]] = {}
    for frame_idx in sorted(set(int(f) for f in frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        pos_before = cap.get(cv2.CAP_PROP_POS_FRAMES)
        ok, frame = cap.read()
        pos_after = cap.get(cv2.CAP_PROP_POS_FRAMES)
        output[frame_idx] = {
            "frame": frame if ok else None,
            "requested_frame_idx": int(frame_idx),
            "actual_cv2_pos_before_read": float(pos_before),
            "actual_cv2_pos_after_read": float(pos_after),
            "actual_cv2_frame_read": int(round(pos_after - 1)) if ok and pos_after > 0 else None,
            "read_ok": bool(ok),
        }
    cap.release()
    return output


def fit_to_panel(image: np.ndarray, width: int = PANEL_W, height: int = PANEL_H) -> np.ndarray:
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    if image is None:
        return panel
    src_h, src_w = image.shape[:2]
    if src_h <= 0 or src_w <= 0:
        return panel
    scale = min(width / float(src_w), height / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    panel[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return panel


def scale_point_to_panel(
    point_xy: Optional[Tuple[float, float]],
    source_shape: Tuple[int, int],
    width: int = PANEL_W,
    height: int = PANEL_H,
) -> Optional[Tuple[int, int]]:
    if point_xy is None:
        return None
    src_h, src_w = source_shape
    if src_h <= 0 or src_w <= 0:
        return None
    scale = min(width / float(src_w), height / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    x = int(round(x0 + float(point_xy[0]) * scale))
    y = int(round(y0 + float(point_xy[1]) * scale))
    return x, y


def draw_detection_panel(
    frame: Optional[np.ndarray],
    detection_xy: Optional[Tuple[float, float]],
    camera_info: Any,
    title: str,
) -> np.ndarray:
    if frame is None:
        panel = np.full((PANEL_H, PANEL_W, 3), 24, dtype=np.uint8)
        cv2.putText(panel, f"{title}: frame read failed", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2)
        return panel

    source_shape = frame.shape[:2]
    panel = fit_to_panel(frame)
    video_xy = triangulation_point_to_video_pixel(detection_xy, camera_info)
    marker = scale_point_to_panel(video_xy, source_shape)
    if marker is not None and 0 <= marker[0] < PANEL_W and 0 <= marker[1] < PANEL_H:
        cv2.circle(panel, marker, 9, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(panel, marker, 15, (0, 0, 0), 2, lineType=cv2.LINE_AA)
        cv2.putText(panel, "ball", (marker[0] + 10, marker[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(panel, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if detection_xy is None:
        cv2.putText(panel, "detection: missing", (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 2)
    return panel


def draw_court_marker(panel: np.ndarray, point_xy: Optional[Tuple[float, float]], court_shape: Tuple[int, int], label: str, color: Tuple[int, int, int]) -> Optional[Tuple[int, int]]:
    marker = scale_point_to_panel(point_xy, court_shape)
    if marker is None:
        return None
    x, y = marker
    if 0 <= x < PANEL_W and 0 <= y < PANEL_H:
        cv2.circle(panel, (x, y), 8, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(panel, (x, y), 13, (0, 0, 0), 2, lineType=cv2.LINE_AA)
        cv2.putText(panel, label, (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return marker


def draw_court_panel(court_img: np.ndarray, fusion_row: Dict[str, Any], frame_idx: int) -> np.ndarray:
    court_shape = court_img.shape[:2]
    panel = fit_to_panel(court_img)
    c1 = parse_point_2d(fusion_row.get("cam1_court_px"))
    c2 = parse_point_2d(fusion_row.get("cam2_court_px"))
    fused = parse_point_2d(fusion_row.get("ball_court_px"))
    c1_marker = draw_court_marker(panel, c1, court_shape, "c1", (70, 230, 70))
    c2_marker = draw_court_marker(panel, c2, court_shape, "c2", (70, 140, 255))
    draw_court_marker(panel, fused, court_shape, "fused", (0, 255, 255))
    if c1_marker is not None and c2_marker is not None:
        cv2.line(panel, c1_marker, c2_marker, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(panel, f"Court candidates | Frame {frame_idx}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return panel


def nearest_row_source(rows: Dict[int, Dict[str, Any]], frame_idx: int, offsets: Iterable[int]) -> str:
    for offset in offsets:
        row = rows.get(frame_idx + offset)
        if isinstance(row, dict):
            return str(row.get("source", ""))
    return ""


def nearest_ball_point(rows: Dict[int, Dict[str, Any]], frame_idx: int, offsets: Iterable[int]) -> Optional[Tuple[float, float]]:
    for offset in offsets:
        row = rows.get(frame_idx + offset)
        if isinstance(row, dict):
            point = parse_point_2d(row.get("ball_court_px"))
            if point is not None:
                return point
    return None


def distance_px(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def temporal_context(rows: Dict[int, Dict[str, Any]], frame_idx: int, context: int) -> Dict[str, Any]:
    offsets_prev = range(-1, -int(context) - 1, -1)
    offsets_next = range(1, int(context) + 1)
    current = parse_point_2d(rows.get(frame_idx, {}).get("ball_court_px"))
    prev_point = nearest_ball_point(rows, frame_idx, offsets_prev)
    next_point = nearest_ball_point(rows, frame_idx, offsets_next)
    context_rows = []
    for idx in range(frame_idx - int(context), frame_idx + int(context) + 1):
        row = rows.get(idx, {})
        context_rows.append(
            {
                "frame_idx": idx,
                "source": row.get("source"),
                "reason": row.get("reason"),
                "agreement_m": row.get("agreement_m"),
                "ball_court_px": row.get("ball_court_px"),
            }
        )
    return {
        "prev_source": nearest_row_source(rows, frame_idx, offsets_prev),
        "next_source": nearest_row_source(rows, frame_idx, offsets_next),
        "step_from_prev_px": distance_px(prev_point, current),
        "step_to_next_px": distance_px(current, next_point),
        "context_rows": context_rows,
    }


def auto_hint(
    cam1_xy: Optional[Tuple[float, float]],
    cam2_xy: Optional[Tuple[float, float]],
    fusion_row: Dict[str, Any],
) -> str:
    cam1_exists = cam1_xy is not None
    cam2_exists = cam2_xy is not None
    agreement = fusion_row.get("agreement_m")
    ball_court = parse_point_2d(fusion_row.get("ball_court_px"))
    if cam1_exists and cam2_exists and isinstance(agreement, (int, float)) and float(agreement) > 5.0:
        return "uncertain_airborne_or_homography"
    if ball_court is None and (cam1_exists or cam2_exists):
        return "missing_fusion_point_or_fallback_risk"
    if cam1_exists != cam2_exists:
        return "single_camera_coverage_gap"
    if not cam1_exists and not cam2_exists:
        return "actual_missing_detection"
    return "uncertain"


def wrap_text(text: str, max_chars: int = 72) -> List[str]:
    words = str(text).split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def fmt_point(point: Optional[Tuple[float, float]]) -> str:
    if point is None:
        return "null"
    return f"[{point[0]:.2f}, {point[1]:.2f}]"


def basename(path: Any) -> str:
    return os.path.basename(str(path)) if path else ""


def draw_text_panel(frame_report: Dict[str, Any]) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), 245, dtype=np.uint8)
    lines = [
        "viewer-parity source: viewBall2D3DVideo.prepare_data",
        f"cam1 video: {basename(frame_report['source_parity']['cam1_viewer_video_path'])}",
        f"cam2 video: {basename(frame_report['source_parity']['cam2_viewer_video_path'])}",
        f"cam1 det: {basename(frame_report['source_parity']['cam1_viewer_detection_file'])}",
        f"cam2 det: {basename(frame_report['source_parity']['cam2_viewer_detection_file'])}",
        f"anchor frame_idx: {frame_report['frame_idx']}",
        f"cam1 actual cv2 frame read: {frame_report['frame_reads']['cam1'].get('actual_cv2_frame_read')}",
        f"cam2 actual cv2 frame read: {frame_report['frame_reads']['cam2'].get('actual_cv2_frame_read')}",
        f"source: {frame_report['fusion']['source']}",
        f"reason: {frame_report['fusion']['reason']}",
        f"confidence: {frame_report['fusion']['confidence']}",
        f"agreement_m: {frame_report['fusion']['agreement_m']}",
        f"cam2_shift: {frame_report['fusion']['cam2_shift']}",
        f"ball_court_px: {frame_report['fusion']['ball_court_px']}",
        f"cam1_court_px: {frame_report['fusion']['cam1_court_px']}",
        f"cam2_court_px: {frame_report['fusion']['cam2_court_px']}",
        f"cam1 detection: {frame_report['detections']['cam1_exists']} / {frame_report['detections']['cam1_xy']}",
        f"cam2 detection: {frame_report['detections']['cam2_exists']} / {frame_report['detections']['cam2_xy']}",
        f"previous source: {frame_report['temporal_context']['prev_source']}",
        f"next source: {frame_report['temporal_context']['next_source']}",
        f"step_from_prev_px: {frame_report['temporal_context']['step_from_prev_px']}",
        f"step_to_next_px: {frame_report['temporal_context']['step_to_next_px']}",
        f"auto_hint: {frame_report['auto_hint']}",
        "manual question: airborne or floor?",
    ]
    y = 16
    for line in lines:
        for wrapped in wrap_text(line, max_chars=88):
            if y > PANEL_H - 8:
                return panel
            cv2.putText(panel, wrapped, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (20, 20, 20), 1, cv2.LINE_AA)
            y += 15
    return panel


def make_frame_report(
    frame_idx: int,
    sheet_path: str,
    fusion_row: Dict[str, Any],
    cam1_xy: Optional[Tuple[float, float]],
    cam2_xy: Optional[Tuple[float, float]],
    context_info: Dict[str, Any],
    source_parity: Dict[str, Any],
    frame_reads: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "frame_idx": int(frame_idx),
        "sheet": sheet_path.replace("\\", "/"),
        "fusion": {
            "source": str(fusion_row.get("source", "")),
            "reason": str(fusion_row.get("reason", "")),
            "confidence": fusion_row.get("confidence", 0.0),
            "agreement_m": fusion_row.get("agreement_m"),
            "ball_court_px": fusion_row.get("ball_court_px"),
            "cam1_court_px": fusion_row.get("cam1_court_px"),
            "cam2_court_px": fusion_row.get("cam2_court_px"),
            "cam2_shift": fusion_row.get("cam2_shift", 0),
        },
        "detections": {
            "cam1_exists": cam1_xy is not None,
            "cam2_exists": cam2_xy is not None,
            "cam1_xy": point_to_json(cam1_xy),
            "cam2_xy": point_to_json(cam2_xy),
        },
        "temporal_context": context_info,
        "source_parity": source_parity,
        "frame_reads": frame_reads,
        "auto_hint": auto_hint(cam1_xy, cam2_xy, fusion_row),
        "manual_label": "UNLABELED",
        "manual_options": [
            "airborne_parallax",
            "floor_contact_homography_error",
            "source_switch",
            "missing_detection",
            "uncertain",
        ],
        "manual_question": "Is the ball visually airborne/above floor, or on/near the floor?",
    }


def parse_frames(value: str) -> List[int]:
    frames: List[int] = []
    for part in str(value).split(","):
        text = part.strip()
        if not text:
            continue
        frames.append(int(text))
    if len(frames) > 6:
        raise ValueError("Refusing to render more than 6 still-frame sheets.")
    return frames


def create_sheet(
    frame_idx: int,
    cam1_frame: Optional[np.ndarray],
    cam2_frame: Optional[np.ndarray],
    cam1_xy: Optional[Tuple[float, float]],
    cam2_xy: Optional[Tuple[float, float]],
    cam1_info: Any,
    cam2_info: Any,
    court_img: np.ndarray,
    fusion_row: Dict[str, Any],
    frame_report: Dict[str, Any],
) -> np.ndarray:
    cam1_panel = draw_detection_panel(cam1_frame, cam1_xy, cam1_info, f"Camera 1 | Frame {frame_idx}")
    cam2_panel = draw_detection_panel(cam2_frame, cam2_xy, cam2_info, f"Camera 2 | Frame {frame_idx}")
    court_panel = draw_court_panel(court_img, fusion_row, frame_idx)
    text_panel = draw_text_panel(frame_report)
    top = np.hstack([cam1_panel, cam2_panel])
    bottom = np.hstack([court_panel, text_panel])
    return np.vstack([top, bottom])


def write_summary(report: Dict[str, Any], path: Path) -> None:
    lines = [
        "Still-frame fusion review summary",
        f"Frames: {report['frames']}",
        f"Sheets generated: {len(report['reviews'])}",
        "Purpose: decide whether bad court projection frames show airborne/parallax or floor-contact homography error.",
        "Manual decision needed: inspect JPG sheets, especially frames 151-154.",
        "If airborne: ground-plane homography is not valid for the ball center.",
        "If floor-contact: homography/calibration/keypoints are likely wrong.",
        "Auto hints:",
    ]
    for item in report["reviews"]:
        lines.append(f"frame {item['frame_idx']}: {item['auto_hint']} | sheet={item['sheet']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create still-frame review sheets for bad 2D court fusion frames.")
    parser.add_argument("--fusion-jsonl", default=os.path.join("data", "videos", "ball_2d_map_fusion", "ball_2d_map_fused.jsonl"))
    parser.add_argument("--root-cause-report", default=os.path.join("data", "videos", "ball_2d_map_fusion", "fast_fusion_root_cause_report.json"))
    parser.add_argument("--output-dir", default=os.path.join("data", "videos", "ball_2d_map_fusion", "still_frame_review"))
    parser.add_argument("--frames", default=DEFAULT_FRAMES)
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument(
        "--use-report-detections",
        action="store_true",
        help="Use detection paths from --root-cause-report instead of viewBall2D3DVideo.prepare_data().",
    )
    args = parser.parse_args()

    frames = parse_frames(args.frames)
    context = max(0, min(2, int(args.context)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root_report = load_json_file(args.root_cause_report)
    fusion_rows = load_fusion_rows(args.fusion_jsonl)

    detection_paths: Dict[int, str] = {}
    detections: Dict[int, Dict[int, Optional[Tuple[float, float]]]] = {}
    video_paths: Dict[int, str] = {}
    camera_infos: Dict[int, Any] = {}
    frame_ranges: Dict[int, Tuple[int, int]] = {}
    for camera_number in VALID_CAMERA_NUMBERS:
        if int(camera_number) not in (1, 2):
            continue
        data = load_viewer_data(int(camera_number), root_report, use_report_detections=bool(args.use_report_detections))
        detection_paths[int(camera_number)] = str(data["detection_file"])
        detections[int(camera_number)] = data["detections_2d"]
        video_paths[int(camera_number)] = str(data["video_path"])
        camera_infos[int(camera_number)] = load_camera_info(int(camera_number))
        frame_ranges[int(camera_number)] = (int(data.get("frame_start", 0)), int(data.get("frame_end", 0)))

    court_path = find_court_reference_image()
    if court_path is None:
        raise FileNotFoundError("No court reference image found.")
    court_img = cv2.imread(court_path)
    if court_img is None:
        raise FileNotFoundError(f"Failed to read court image: {court_path}")

    frame_images = {
        1: read_video_frames(video_paths[1], frames),
        2: read_video_frames(video_paths[2], frames),
    }

    frame_origin_warnings = []
    for cam_id in (1, 2):
        start, end = frame_ranges[cam_id]
        outside = [idx for idx in frames if idx < start or idx > end]
        if outside:
            frame_origin_warnings.append(f"cam{cam_id} anchors outside viewer frame range {start}-{end}: {outside}")
    frame_origin_warning = "; ".join(frame_origin_warnings)
    source_parity = {
        "mode": "report_detection_override" if args.use_report_detections else "viewer.prepare_data",
        "cam1_viewer_detection_file": detection_paths.get(1, ""),
        "cam2_viewer_detection_file": detection_paths.get(2, ""),
        "cam1_viewer_video_path": video_paths.get(1, ""),
        "cam2_viewer_video_path": video_paths.get(2, ""),
        "cam1_frame_start": frame_ranges.get(1, (0, 0))[0],
        "cam1_frame_end": frame_ranges.get(1, (0, 0))[1],
        "cam2_frame_start": frame_ranges.get(2, (0, 0))[0],
        "cam2_frame_end": frame_ranges.get(2, (0, 0))[1],
        "anchor_frames": frames,
        "frame_origin_warning": frame_origin_warning,
    }

    reviews: List[Dict[str, Any]] = []
    for frame_idx in frames:
        fusion_row = fusion_rows.get(frame_idx, {"frame_idx": frame_idx})
        cam1_xy = detections[1].get(frame_idx)
        cam2_xy = detections[2].get(frame_idx)
        cam1_read = frame_images[1].get(frame_idx, {})
        cam2_read = frame_images[2].get(frame_idx, {})
        sheet_path = output_dir / f"frame_{frame_idx:06d}_still_review.jpg"
        context_info = temporal_context(fusion_rows, frame_idx, context)
        frame_report = make_frame_report(
            frame_idx=frame_idx,
            sheet_path=str(sheet_path),
            fusion_row=fusion_row,
            cam1_xy=cam1_xy,
            cam2_xy=cam2_xy,
            context_info=context_info,
            source_parity=source_parity,
            frame_reads={"cam1": {k: v for k, v in cam1_read.items() if k != "frame"}, "cam2": {k: v for k, v in cam2_read.items() if k != "frame"}},
        )
        sheet = create_sheet(
            frame_idx=frame_idx,
            cam1_frame=cam1_read.get("frame"),
            cam2_frame=cam2_read.get("frame"),
            cam1_xy=cam1_xy,
            cam2_xy=cam2_xy,
            cam1_info=camera_infos[1],
            cam2_info=camera_infos[2],
            court_img=court_img,
            fusion_row=fusion_row,
            frame_report=frame_report,
        )
        ok = cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError(f"Failed to write sheet: {sheet_path}")
        reviews.append(frame_report)

    report = {
        "diagnosis_only": True,
        "frames": frames,
        "context": context,
        "fusion_jsonl": str(args.fusion_jsonl),
        "root_cause_report": str(args.root_cause_report),
        "output_dir": str(output_dir).replace("\\", "/"),
        "detection_files": {str(k): v for k, v in detection_paths.items()},
        "video_files": {str(k): v for k, v in video_paths.items()},
        "court_image": court_path,
        "reviews": reviews,
    }
    report_path = output_dir / "still_frame_review_report.json"
    parity_report_path = output_dir / "still_frame_parity_report.json"
    summary_path = output_dir / "still_frame_review_summary.txt"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    parity_report_path.write_text(json.dumps(source_parity, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(report, summary_path)

    print(f"[OK] sheets_generated={len(reviews)} output_dir={output_dir}")
    print(f"[OK] report={report_path}")
    print(f"[OK] parity_report={parity_report_path}")
    print(f"[OK] summary={summary_path}")


if __name__ == "__main__":
    main()
