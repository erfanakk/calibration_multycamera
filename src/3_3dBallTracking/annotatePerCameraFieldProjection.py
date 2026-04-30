"""
Diagnostic per-camera court projection reviewer.

This tool renders camera detections and that same camera's direct homography
projection onto the court image. It does not use fusion, 3D/ray output, or
smoothed JSONL files.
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress display
    tqdm = None

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)

# Compatibility shim for pickled CameraInfo/HomographyInfo objects.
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
    PATH_HOMOGRAPHY_MATRIX,
    PATH_VIDEOS,
)
from utils.utils import load_pickle, take_info_camera  # type: ignore


OUTPUT_SIZE = (1280, 720)
PANEL_SIZE = (640, 720)
COURT_WIDTH_M = 45.0
COURT_HEIGHT_M = 25.5
DETECTIONS_STORED_AS_UNDISTORTED = True


def log(message: str) -> None:
    print(f"[PER-CAMERA-PROJECTION] {message}", flush=True)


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
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        x = float(value[0])
        y = float(value[1])
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    return None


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


def load_detection_payload(camera_number: int, explicit_path: str = "") -> Tuple[Dict[str, Any], str]:
    path = explicit_path.strip() or find_latest_detection_file(camera_number)
    if not path:
        raise FileNotFoundError(f"No detection PKL found for camera {camera_number}.")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Detection payload is not a dict: {path}")
    return payload, str(path)


def extract_detections(payload: Dict[str, Any], camera_number: int) -> Tuple[Dict[int, Optional[Tuple[float, float]]], int, int]:
    if isinstance(payload.get("detections"), dict):
        detections = normalize_frame_dict(payload["detections"])
        frame_range = payload.get("frame_range")
        if isinstance(frame_range, (list, tuple)) and len(frame_range) == 2:
            try:
                return detections, int(frame_range[0]), int(frame_range[1])
            except (TypeError, ValueError):
                pass
        keys = sorted(detections.keys())
        return detections, (keys[0] if keys else 0), (keys[-1] if keys else 0)

    merged: Dict[Any, Any] = {}
    cam_blob = payload.get(str(camera_number), {})
    if isinstance(cam_blob, dict):
        for maybe_action_dict in cam_blob.values():
            if isinstance(maybe_action_dict, dict):
                merged.update(maybe_action_dict)
    detections = normalize_frame_dict(merged)
    keys = sorted(detections.keys())
    return detections, (keys[0] if keys else 0), (keys[-1] if keys else 0)


def resolve_video_path(payload: Dict[str, Any], camera_number: int, explicit_path: str = "") -> str:
    if explicit_path.strip():
        path = explicit_path.strip()
        if os.path.exists(path):
            return path
        raise FileNotFoundError(f"Explicit camera {camera_number} video path not found: {path}")

    video_path = payload.get("video_path", "")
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
    raise FileNotFoundError(f"No video found for camera {camera_number}.")


def load_camera_info(camera_number: int) -> Any:
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)
    if camera_info is None:
        raise RuntimeError(f"Camera {camera_number} not found in calibration file.")
    return camera_info


def load_homography_infos() -> List[Any]:
    for path in (PATH_HOMOGRAPHY_MATRIX, to_legacy_data_path(PATH_HOMOGRAPHY_MATRIX)):
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, list):
            return payload
    return []


def get_homography_matrix(homography_infos: Iterable[Any], camera_src: int, camera_dst: int = 0) -> Optional[np.ndarray]:
    for info in homography_infos:
        try:
            src = int(getattr(info, "camera_number_1", None))
            dst = int(getattr(info, "camera_number_2", None))
        except (TypeError, ValueError):
            continue
        if src != int(camera_src) or dst != int(camera_dst):
            continue
        homography = getattr(info, "homography", None)
        if homography is None:
            continue
        arr = np.asarray(homography, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            return arr
    return None


def find_court_reference_image(explicit_path: str = "") -> str:
    if explicit_path.strip():
        path = explicit_path.strip()
        if os.path.exists(path):
            return path
        raise FileNotFoundError(f"Explicit court image not found: {path}")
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
    raise FileNotFoundError("Cannot find court reference image.")


def triangulation_point_to_video_pixel(point_xy: Optional[Tuple[float, float]], camera_info: Any) -> Optional[Tuple[float, float]]:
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


def project_point_to_court_px(point_xy: Optional[Tuple[float, float]], homography: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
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


def court_px_to_field_m(
    court_px: Optional[Tuple[float, float]],
    court_shape: Tuple[int, int],
    court_width_m: float,
    court_height_m: float,
) -> Optional[Tuple[float, float]]:
    if court_px is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None
    x_m = float(court_px[0]) * float(court_width_m) / float(w - 1)
    y_m = float(court_px[1]) * float(court_height_m) / float(h - 1)
    if not math.isfinite(x_m) or not math.isfinite(y_m):
        return None
    return x_m, y_m


def field_x_to_court_px(x_m: float, court_shape: Tuple[int, int], court_width_m: float) -> int:
    _h, w = int(court_shape[0]), int(court_shape[1])
    x_norm = float(x_m) / max(1e-9, float(court_width_m))
    return int(round(float(np.clip(x_norm, 0.0, 1.0)) * float(w - 1)))


def classify_owner_zone(
    camera_number: int,
    field_m: Optional[Tuple[float, float]],
    args: argparse.Namespace,
) -> Tuple[bool, bool, bool]:
    if field_m is None:
        return False, False, False
    x = float(field_m[0])
    split = float(args.ownership_split_m)
    half_overlap = max(0.0, float(args.ownership_overlap_m)) * 0.5
    left_boundary = split - half_overlap
    right_boundary = split + half_overlap
    inside_overlap = left_boundary <= x <= right_boundary
    cam_side = str(args.cam1_side if int(camera_number) == 1 else args.cam2_side).lower()
    if cam_side == "right":
        inside_owner = x > right_boundary
    else:
        inside_owner = x < left_boundary
    outside_owner = not inside_owner and not inside_overlap
    return bool(inside_owner), bool(inside_overlap), bool(outside_owner)


def point_distance(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * float(q) / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    frac = pos - lo
    return float(clean[lo] * (1.0 - frac) + clean[hi] * frac)


def step_stats(points: Sequence[Optional[Tuple[float, float]]], mask: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    steps: List[float] = []
    for idx in range(1, len(points)):
        if mask is not None and (not mask[idx - 1] or not mask[idx]):
            continue
        step = point_distance(points[idx - 1], points[idx])
        if step is not None:
            steps.append(float(step))
    return {
        "median_px": percentile(steps, 50.0),
        "p90_px": percentile(steps, 90.0),
        "p95_px": percentile(steps, 95.0),
        "max_px": percentile(steps, 100.0),
        "gt_50": int(sum(1 for step in steps if step > 50.0)),
        "gt_80": int(sum(1 for step in steps if step > 80.0)),
        "gt_120": int(sum(1 for step in steps if step > 120.0)),
    }


def fit_size_preserve_aspect(src_w: int, src_h: int, max_w: int, max_h: int) -> Tuple[int, int]:
    scale = min(float(max_w) / max(1, float(src_w)), float(max_h) / max(1, float(src_h)))
    return max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))


def paste_centered(canvas: np.ndarray, image: np.ndarray) -> None:
    ch, cw = canvas.shape[:2]
    ih, iw = image.shape[:2]
    x0 = max(0, (cw - iw) // 2)
    y0 = max(0, (ch - ih) // 2)
    x1 = min(cw, x0 + iw)
    y1 = min(ch, y0 + ih)
    canvas[y0:y1, x0:x1] = image[: y1 - y0, : x1 - x0]


def make_panel(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = target_size
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    new_w, new_h = fit_size_preserve_aspect(image.shape[1], image.shape[0], target_w, target_h)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    paste_centered(canvas, resized)
    return canvas


def draw_text_lines(panel: np.ndarray, lines: Sequence[str], x: int, y: int, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    line_h = 22
    max_width = min(panel.shape[1] - x - 8, 620)
    cv2.rectangle(panel, (x - 6, y - 18), (x + max_width, y + line_h * len(lines) + 4), (0, 0, 0), -1)
    for idx, text in enumerate(lines):
        cv2.putText(panel, str(text), (x, y + idx * line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def draw_trail(image: np.ndarray, trail: Sequence[Tuple[float, float]], color: Tuple[int, int, int], radius: int = 5) -> None:
    if len(trail) >= 2:
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in trail], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
    if trail:
        x, y = trail[-1]
        cv2.circle(image, (int(round(x)), int(round(y))), radius, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(image, (int(round(x)), int(round(y))), radius + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)


def draw_owner_zone(court: np.ndarray, camera_number: int, args: argparse.Namespace, court_width_m: float) -> None:
    if not bool(int(args.draw_owner_zone)):
        return
    h, w = court.shape[:2]
    split = float(args.ownership_split_m)
    half_overlap = max(0.0, float(args.ownership_overlap_m)) * 0.5
    left_x = field_x_to_court_px(split - half_overlap, (h, w), court_width_m)
    right_x = field_x_to_court_px(split + half_overlap, (h, w), court_width_m)
    overlay = court.copy()
    cam_side = str(args.cam1_side if int(camera_number) == 1 else args.cam2_side).lower()
    if cam_side == "right":
        cv2.rectangle(overlay, (right_x, 0), (w - 1, h - 1), (50, 170, 60), -1)
        cv2.rectangle(overlay, (0, 0), (left_x, h - 1), (50, 50, 50), -1)
    else:
        cv2.rectangle(overlay, (0, 0), (left_x, h - 1), (50, 170, 60), -1)
        cv2.rectangle(overlay, (right_x, 0), (w - 1, h - 1), (50, 50, 50), -1)
    cv2.rectangle(overlay, (left_x, 0), (right_x, h - 1), (0, 170, 220), -1)
    cv2.addWeighted(overlay, 0.22, court, 0.78, 0.0, dst=court)
    cv2.line(court, (left_x, 0), (left_x, h - 1), (0, 220, 220), 2)
    cv2.line(court, (right_x, 0), (right_x, h - 1), (0, 220, 220), 2)


def point_inside_image(point: Optional[Tuple[float, float]], width: int, height: int) -> bool:
    if point is None:
        return False
    return 0 <= float(point[0]) < float(width) and 0 <= float(point[1]) < float(height)


def progress_frames(frame_range: range, camera_number: int, enabled: bool) -> Iterable[int]:
    if not enabled or tqdm is None:
        return frame_range
    return tqdm(
        frame_range,
        total=len(frame_range),
        desc=f"cam{camera_number} projection",
        unit="frame",
        dynamic_ncols=True,
    )


def render_camera_review(camera_number: int, args: argparse.Namespace, shared: Dict[str, Any]) -> Dict[str, Any]:
    explicit_det = args.cam1_detections if camera_number == 1 else args.cam2_detections
    explicit_video = args.cam1_video if camera_number == 1 else args.cam2_video
    payload, det_path = load_detection_payload(camera_number, explicit_det)
    detections, det_start, det_end = extract_detections(payload, camera_number)
    video_path = resolve_video_path(payload, camera_number, explicit_video)
    camera_info = load_camera_info(camera_number)
    homography = get_homography_matrix(shared["homography_infos"], camera_number, 0)
    if homography is None:
        raise RuntimeError(f"Missing camera {camera_number} -> court homography.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for camera {camera_number}: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, int(args.start_frame))
    if int(args.max_frames) > 0:
        end = min(total_frames - 1, start + int(args.max_frames) - 1)
    else:
        end = total_frames - 1 if total_frames > 0 else det_end
    if end < start:
        raise RuntimeError(f"Invalid frame range for camera {camera_number}: {start}->{end}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / f"cam{camera_number}_field_projection_review.mp4"
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        OUTPUT_SIZE,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {output_video}")

    court_base = shared["court_base"]
    court_shape = court_base.shape[:2]
    video_trail: List[Tuple[float, float]] = []
    court_trail: List[Tuple[float, float]] = []
    projected_points: List[Optional[Tuple[float, float]]] = []
    owner_mask: List[bool] = []
    non_owner_mask: List[bool] = []
    overlap_mask: List[bool] = []

    frames_processed = 0
    detections_count = 0
    projected_count = 0
    inside_owner_count = 0
    inside_overlap_count = 0
    outside_owner_count = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for frame_idx in progress_frames(range(start, end + 1), camera_number, bool(int(args.progress))):
        ret, frame = cap.read()
        if not ret:
            break
        frames_processed += 1

        detection = detections.get(frame_idx)
        video_point = triangulation_point_to_video_pixel(detection, camera_info)
        court_point = project_point_to_court_px(detection, homography)
        field_m = court_px_to_field_m(court_point, court_shape, args.court_width_m, args.court_height_m)
        inside_owner, inside_overlap, outside_owner = classify_owner_zone(camera_number, field_m, args)

        if detection is not None:
            detections_count += 1
        if court_point is not None:
            projected_count += 1
        if inside_owner:
            inside_owner_count += 1
        if inside_overlap:
            inside_overlap_count += 1
        if outside_owner:
            outside_owner_count += 1

        projected_points.append(court_point)
        owner_mask.append(inside_owner)
        non_owner_mask.append(outside_owner)
        overlap_mask.append(inside_overlap)

        if video_point is not None and point_inside_image(video_point, frame.shape[1], frame.shape[0]):
            video_trail.append(video_point)
            video_trail[:] = video_trail[-int(args.trail_len) :]
        if court_point is not None and point_inside_image(court_point, court_shape[1], court_shape[0]):
            court_trail.append(court_point)
            court_trail[:] = court_trail[-int(args.trail_len) :]

        frame_overlay = frame.copy()
        draw_trail(frame_overlay, video_trail, (0, 255, 255), radius=6)
        draw_text_lines(
            frame_overlay,
            [
                f"Camera {camera_number} video",
                f"frame_idx={frame_idx}",
                f"detection_exists={detection is not None}",
                f"stored_undist_newK={format_point(detection)}",
                f"video_draw_px={format_point(video_point)}",
            ],
            18,
            34,
        )

        court_panel = court_base.copy()
        draw_owner_zone(court_panel, camera_number, args, args.court_width_m)
        draw_trail(court_panel, court_trail, (0, 255, 255), radius=8)
        zone_text = "owner" if inside_owner else "overlap" if inside_overlap else "non-owner" if outside_owner else "no projection"
        draw_text_lines(
            court_panel,
            [
                f"Camera {camera_number} only court projection",
                f"frame_idx={frame_idx}",
                f"court_px={format_point(court_point)}",
                f"field_m={format_point(field_m)}",
                f"inside_owner_zone={inside_owner} overlap={inside_overlap}",
                f"zone={zone_text}",
                f"source=cam{camera_number}_only_projection",
            ],
            18,
            34,
        )

        left_panel = make_panel(frame_overlay, PANEL_SIZE)
        right_panel = make_panel(court_panel, PANEL_SIZE)
        combined = np.hstack([left_panel, right_panel])
        writer.write(combined)

    writer.release()
    cap.release()

    stats = {
        "frames_processed": int(frames_processed),
        "detections": int(detections_count),
        "projected_points": int(projected_count),
        "inside_owner_zone": int(inside_owner_count),
        "inside_overlap_zone": int(inside_overlap_count),
        "outside_owner_zone": int(outside_owner_count),
        "step_stats_px": step_stats(projected_points),
        "owner_zone_step_stats_px": step_stats(projected_points, owner_mask),
        "non_owner_zone_step_stats_px": step_stats(projected_points, non_owner_mask),
        "output_video": str(output_video),
        "detection_file": str(det_path),
        "video_path": str(video_path),
    }
    log(f"cam{camera_number}: wrote {output_video} frames={frames_processed} detections={detections_count}")
    return stats


def format_point(point: Optional[Tuple[float, float]]) -> str:
    if point is None:
        return "None"
    return f"({float(point[0]):.1f},{float(point[1]):.1f})"


def stable_zone(stats: Dict[str, Any]) -> Optional[bool]:
    zone = stats.get("owner_zone_step_stats_px", {})
    if int(stats.get("inside_owner_zone", 0)) < 3:
        return None
    p95 = zone.get("p95_px")
    gt80 = int(zone.get("gt_80", 0))
    if p95 is None:
        return None
    return bool(gt80 == 0 and float(p95) <= 50.0)


def build_interpretation(report: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    cam1_stable = stable_zone(report.get("cam1", {})) if "cam1" in report else None
    cam2_stable = stable_zone(report.get("cam2", {})) if "cam2" in report else None
    if cam1_stable is True:
        out.append("cam1 right-side projection is usable in its owner zone.")
    elif cam1_stable is False:
        out.append("cam1 is unstable inside its owner zone; cam1 homography/projection or coordinate path is suspect.")
    elif "cam1" in report:
        out.append("cam1 has insufficient owner-zone samples for a stability conclusion.")

    if cam2_stable is True:
        out.append("cam2 left-side projection is usable in its owner zone.")
    elif cam2_stable is False:
        out.append("cam2 is unstable inside its owner zone; cam2 homography/projection or coordinate path is suspect.")
    elif "cam2" in report:
        out.append("cam2 has insufficient owner-zone samples for a stability conclusion.")

    if cam1_stable is True and cam2_stable is True:
        out.append("Both cameras are stable in their owner zones; remaining fused-map issues are likely fusion/ownership/smoothing.")
    elif cam1_stable is False and cam2_stable is False:
        out.append("Both cameras are unstable in owner zones; calibration/homography/court reference is suspect.")

    for cam_key in ("cam1", "cam2"):
        if cam_key not in report:
            continue
        non_owner = report[cam_key].get("non_owner_zone_step_stats_px", {})
        if int(non_owner.get("gt_80", 0)) > 0:
            out.append(f"{cam_key} has large non-owner-zone steps; this supports rejecting non-owner projections.")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate per-camera direct court projections for diagnostics.")
    parser.add_argument("--cam", default="both", choices=["1", "2", "both"])
    parser.add_argument("--output-dir", default="data/videos/per_camera_field_projection")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--trail-len", type=int, default=120)
    parser.add_argument("--draw-owner-zone", type=int, default=1)
    parser.add_argument("--cam1-side", default="right", choices=["left", "right"])
    parser.add_argument("--cam2-side", default="left", choices=["left", "right"])
    parser.add_argument("--ownership-split-m", type=float, default=22.5)
    parser.add_argument("--ownership-overlap-m", type=float, default=3.0)
    parser.add_argument("--cam1-detections", default="")
    parser.add_argument("--cam2-detections", default="")
    parser.add_argument("--cam1-video", default="")
    parser.add_argument("--cam2-video", default="")
    parser.add_argument("--court-image", default="")
    parser.add_argument("--court-width-m", type=float, default=COURT_WIDTH_M)
    parser.add_argument("--court-height-m", type=float, default=COURT_HEIGHT_M)
    parser.add_argument("--progress", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    court_image_path = find_court_reference_image(args.court_image)
    court_base = cv2.imread(court_image_path)
    if court_base is None:
        raise FileNotFoundError(f"Cannot load court image: {court_image_path}")
    homography_infos = load_homography_infos()
    if not homography_infos:
        raise FileNotFoundError(f"No homography info found: {PATH_HOMOGRAPHY_MATRIX}")

    shared = {
        "court_base": court_base,
        "court_image_path": court_image_path,
        "homography_infos": homography_infos,
    }
    cameras = [1, 2] if args.cam == "both" else [int(args.cam)]
    report: Dict[str, Any] = {
        "diagnosis_only": True,
        "inputs": {
            "cam1_detections": "",
            "cam2_detections": "",
            "cam1_video": "",
            "cam2_video": "",
            "calibration": PATH_CALIBRATION_MATRIX,
            "homography": PATH_HOMOGRAPHY_MATRIX,
            "court_image": court_image_path,
        },
    }

    for camera_number in cameras:
        stats = render_camera_review(camera_number, args, shared)
        report[f"cam{camera_number}"] = {
            key: value
            for key, value in stats.items()
            if key not in {"detection_file", "video_path"}
        }
        report["inputs"][f"cam{camera_number}_detections"] = stats["detection_file"]
        report["inputs"][f"cam{camera_number}_video"] = stats["video_path"]

    for camera_number in (1, 2):
        report.setdefault(
            f"cam{camera_number}",
            {
                "frames_processed": 0,
                "detections": 0,
                "projected_points": 0,
                "inside_owner_zone": 0,
                "inside_overlap_zone": 0,
                "outside_owner_zone": 0,
                "step_stats_px": step_stats([]),
                "owner_zone_step_stats_px": step_stats([]),
                "non_owner_zone_step_stats_px": step_stats([]),
                "output_video": "",
            },
        )

    report["interpretation"] = build_interpretation(report)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "per_camera_field_projection_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote report {report_path}")
    for item in report["interpretation"]:
        log(f"interpretation: {item}")


if __name__ == "__main__":
    main()
