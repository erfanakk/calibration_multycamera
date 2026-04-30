#!/usr/bin/env python3
"""Production two-camera futsal ball fusion rebuild.

This script rebuilds the final court-map ball trajectory directly from project
inputs: videos, detection PKLs, calibration, homography, and optional parseable
3D points. It deliberately does not consume notebook globals or historical
debug CSV outputs.
"""

from __future__ import annotations

import argparse
import csv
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

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Compatibility shim for pickles that store classes under module name
# "cameraInfo".
CAMERA_INFO_PATH = SCRIPT_DIR / "utils" / "cameraInfo.py"
if "cameraInfo" not in sys.modules and CAMERA_INFO_PATH.exists():
    spec = importlib.util.spec_from_file_location("cameraInfo", str(CAMERA_INFO_PATH))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sys.modules["cameraInfo"] = module

from utils.config import (  # type: ignore  # noqa: E402
    PATH_3D_DETECTIONS_04,
    PATH_CALIBRATION_MATRIX,
    PATH_COURT,
    PATH_DETECTIONS_04,
    PATH_DETECTIONS_WINDOW_04,
    PATH_HOMOGRAPHY_MATRIX,
    PATH_VIDEOS,
    VALID_CAMERA_NUMBERS,
)


Point = Optional[Tuple[float, float]]
WorldPoint = Optional[Tuple[float, float, float]]


@dataclass
class PipelineConfig:
    court_width_m: float = 45.0
    court_height_m: float = 25.5
    air_enter_px: float = 150.0
    air_exit_px: float = 100.0
    short_gap_frames: int = 4
    observation_smooth_window: int = 2
    max_ground_step_px: float = 80.0
    max_air_observation_step_px: float = 240.0
    max_final_step_px: float = 260.0
    stereo_reprojection_gate_px: float = 12.0
    transition_frames: int = 10
    transition_blend_trigger_px: float = 180.0
    bridge_delay_gate_px: float = 70.0
    field_margin_px: float = 80.0
    air_observation_margin_px: float = 360.0
    stereo_field_margin_px: float = 120.0
    stereo_temporal_jump_px: float = 260.0
    stereo_short_dropout_frames: int = 3
    tracked_3d_max_step_m: float = 12.0
    tracked_3d_max_height_m: float = 8.0
    air_use_physical_bridge_without_stereo: bool = True
    air_tail_observation_takeover_frames: int = 80
    air_tail_observation_gap_fill_frames: int = 90
    air_owner_observation_min_run_frames: int = 5
    air_landing_observation_gate_px: float = 380.0
    air_landing_preblend_frames: int = 45
    air_landing_observation_blend_frames: int = 3
    air_hide_unanchored_bridge: bool = False
    air_bridge_keep_after_stereo_frames: int = 12
    air_hide_unanchored_bridge_min_event_frames: int = 100
    bridge_override_distance_px: float = 120.0
    bridge_override_min_stable_frames: int = 4
    bridge_override_max_switch_step_px: float = 180.0
    bridge_override_prefer_stereo: bool = True
    source_hysteresis_frames: int = 2
    source_switch_cooldown_frames: int = 2
    source_switch_margin_px: float = 35.0
    source_switch_max_step_px: float = 180.0
    ground_owner_hysteresis_frames: int = 3
    air_owner_hysteresis_frames: int = 3
    transition_medium_jump_px: float = 55.0
    transition_guard_frames: int = 3
    transition_guard_min_candidate_run: int = 2
    transition_guard_max_blend_frames: int = 4
    mono_homo_min_stable_frames: int = 4
    mono_homo_bridge_confirm_px: float = 90.0
    mono_homo_bridge_far_px: float = 140.0
    mono_homo_max_switch_step_px: float = 170.0
    mono_homo_blend_min_distance_px: float = 80.0
    mono_homo_blend_max_distance_px: float = 220.0
    mono_homo_midair_min_stable_frames: int = 6
    mono_homo_protected_duration_min_event_frames: int = 20
    mono_homo_hide_max_gap_frames: int = 3
    source_selection_min_run_frames: int = 3
    source_selection_cooldown_frames: int = 2
    source_selection_jitter_px: float = 55.0
    protected_duration_no_hide: bool = True
    bridge_mono_anchor_min_run: int = 4
    bridge_mono_anchor_weight: float = 1.4
    bridge_stereo_anchor_weight: float = 3.0
    bridge_ground_anchor_weight: float = 1.2
    bridge_anchor_max_step_px: float = 220.0
    bridge_corrected_confidence_min: float = 0.42
    bridge_stale_anchor_gap_frames: int = 120
    bridge_delayed_distance_px: float = 100.0
    bridge_mono_correction_distance_px: float = 90.0
    bridge_mono_anchor_margin_px: float = 180.0
    bridge_max_smoothing_displacement_px: float = 35.0
    protected_air_nonstereo_max_step_px: float = 55.0
    clean_homo_small_jitter_px: float = 18.0
    clean_homo_medium_jump_px: float = 70.0
    clean_homo_large_jump_px: float = 160.0
    clean_homo_suspicious_outlier_px: float = 220.0
    clean_homo_local_window_frames: int = 4
    clean_homo_mad_floor_px: float = 16.0
    clean_homo_min_cluster_frames: int = 3
    clean_homo_short_gap_frames: int = 4
    clean_homo_medium_gap_frames: int = 12
    clean_homo_min_trusted_run_frames: int = 3
    clean_homo_residual_floor_px: float = 40.0
    clean_homo_residual_sigma: float = 4.5
    clean_homo_residual_iterations: int = 3
    clean_homo_ransac_residual_px: float = 55.0
    clean_homo_low_uncertainty_px: float = 85.0
    clean_homo_air_measurement_uncertainty_px: float = 135.0
    clean_homo_ground_measurement_uncertainty_px: float = 55.0
    post_reconstruct_air_enabled: bool = False
    post_reconstruct_min_event_frames: int = 12
    post_reconstruct_only_air: bool = True
    post_reconstruct_max_replace_distance_px: float = 85.0
    post_reconstruct_spike_step_px: float = 65.0
    post_reconstruct_large_step_px: float = 100.0
    post_reconstruct_median_window: int = 5
    post_reconstruct_rts_measurement_sigma_px: float = 45.0
    post_reconstruct_rts_process_sigma_px: float = 12.0
    post_reconstruct_vertex_min_distance_frames: int = 12
    post_reconstruct_vertex_prominence_px: float = 8.0
    post_reconstruct_anchor_keep_radius_px: float = 35.0
    post_reconstruct_max_duration_loss_frames: int = 0
    post_reconstruct_max_changed_fraction: float = 0.35
    post_reconstruct_accept_if_max_step_reduction_px: float = 8.0
    post_reconstruct_accept_if_switch_reduction: int = 2
    post_reconstruct_protect_shot_events: bool = True
    post_reconstruct_curved_segment_enabled: bool = True
    post_reconstruct_curved_segment_min_frames: int = 18
    post_reconstruct_curved_segment_min_median_step_px: float = 24.0
    post_reconstruct_curved_segment_max_changed_fraction: float = 0.9
    post_smooth_air_display_enabled: bool = False
    post_smooth_air_min_event_frames: int = 12
    post_smooth_air_source_switch_min: int = 3
    post_smooth_air_large_step_px: float = 45.0
    post_smooth_air_max_changed_fraction: float = 0.6
    post_smooth_air_switch_radius_frames: int = 4
    post_smooth_air_step_radius_frames: int = 2
    post_smooth_air_max_anchor_shift_px: float = 18.0
    post_smooth_air_max_vertex_shift_px: float = 20.0
    post_smooth_air_max_step_increase_px: float = 0.5
    post_smooth_air_max_median_increase_px: float = 1.5
    post_smooth_air_blend_weight_original: float = 0.45
    post_smooth_air_anchor_weight_original: float = 0.85
    trail_frames: int = 45


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int


def log(message: str) -> None:
    print(f"[fusion-final] {message}")


def fail(message: str) -> None:
    raise RuntimeError(message)


def point_to_list(point: Point, digits: int = 2) -> Optional[List[float]]:
    if point is None:
        return None
    return [round(float(point[0]), digits), round(float(point[1]), digits)]


def world_to_list(point: WorldPoint, digits: int = 4) -> Optional[List[float]]:
    if point is None:
        return None
    return [round(float(point[0]), digits), round(float(point[1]), digits), round(float(point[2]), digits)]


def parse_point(value: Any) -> Point:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return None
        try:
            return parse_point(json.loads(text))
        except Exception:
            return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        for key in ("center_undist_newK", "center_undistorted_px", "center", "point", "xy"):
            parsed = parse_point(value.get(key))
            if parsed is not None:
                return parsed
        bbox = value.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                x, y, w, h = [float(v) for v in bbox[:4]]
                return x + w * 0.5, y + h * 0.5
            except Exception:
                return None
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and isinstance(value[0], (list, tuple, dict, np.ndarray)):
            return parse_point(value[0])
        if len(value) >= 2:
            try:
                x = float(value[0])
                y = float(value[1])
            except Exception:
                return None
            if math.isfinite(x) and math.isfinite(y):
                return x, y
    return None


def parse_confidence(value: Any) -> Optional[float]:
    if isinstance(value, dict):
        for key in ("confidence", "conf", "score"):
            try:
                val = value.get(key)
                if val is not None:
                    return float(val)
            except Exception:
                pass
    if isinstance(value, (list, tuple)) and len(value) >= 5:
        try:
            return float(value[4])
        except Exception:
            return None
    return None


def distance(a: Point, b: Point) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def blend(a: Tuple[float, float], b: Tuple[float, float], weight_a: float = 0.5) -> Tuple[float, float]:
    w = float(np.clip(weight_a, 0.0, 1.0))
    return float(a[0] * w + b[0] * (1.0 - w)), float(a[1] * w + b[1] * (1.0 - w))


def in_field(point: Point, court_shape: Tuple[int, int], margin: float = 0.0) -> bool:
    if point is None:
        return False
    h, w = int(court_shape[0]), int(court_shape[1])
    return -margin <= point[0] <= w - 1 + margin and -margin <= point[1] <= h - 1 + margin


def clamp_step(previous: Point, current: Point, max_step: float) -> Point:
    if previous is None or current is None:
        return current
    step = distance(previous, current)
    if step is None or step <= max_step or step <= 1e-9:
        return current
    scale = max_step / step
    return float(previous[0] + (current[0] - previous[0]) * scale), float(previous[1] + (current[1] - previous[1]) * scale)


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_time_seconds(value: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError("empty time value")
    parts = text.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    if len(parts) == 3:
        return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    raise ValueError(f"invalid time value: {value}")


def parse_diagnose_windows(spec: str, fps: float) -> List[Tuple[str, int, int]]:
    windows: List[Tuple[str, int, int]] = []
    for chunk in spec.split(","):
        text = chunk.strip()
        if not text:
            continue
        if "-" in text:
            start_text, end_text = [part.strip() for part in text.split("-", 1)]
        else:
            start_text = text
            end_text = text
        start_frame = int(round(parse_time_seconds(start_text) * fps))
        end_frame = int(round(parse_time_seconds(end_text) * fps))
        if end_frame < start_frame:
            start_frame, end_frame = end_frame, start_frame
        windows.append((text, start_frame, end_frame))
    return windows


def log_diagnose_windows(rows: Sequence[Dict[str, Any]], fps: float, spec: str) -> None:
    if not spec.strip():
        return
    rows_by_window_source = list(rows)
    for label, start_frame, end_frame in parse_diagnose_windows(spec, fps):
        subset = [row for row in rows_by_window_source if start_frame <= int(row["frame_idx"]) <= end_frame]
        if not subset:
            log(f"window {label} frames={start_frame}-{end_frame}: no rows")
            continue
        sources = Counter(str(row.get("fusion_source", "")) for row in subset)
        events = Counter(str(row.get("event_id") if row.get("event_id") is not None else "ground") for row in subset)
        switches = []
        previous_row: Optional[Dict[str, Any]] = None
        for row in subset:
            if previous_row is not None and row.get("fusion_source") != previous_row.get("fusion_source"):
                switches.append(
                    {
                        "frame": int(row["frame_idx"]),
                        "from": previous_row.get("fusion_source"),
                        "to": row.get("fusion_source"),
                        "step": row.get("final_step_px"),
                        "reason": row.get("selected_source_reason", ""),
                    }
                )
            previous_row = row
        stepped = [row for row in subset if row.get("final_step_px") is not None]
        top_steps = sorted(stepped, key=lambda row: float(row.get("final_step_px") or 0.0), reverse=True)[:5]
        problems = [row for row in subset if row.get("diagnosis_issue")]
        log(
            f"window {label} frames={start_frame}-{end_frame} rows={len(subset)} "
            f"events={dict(events)} sources={dict(sources)} switches={len(switches)} problems={len(problems)}"
        )
        for switch in switches[:8]:
            log(
                "  switch "
                f"F{switch['frame']} {switch['from']} -> {switch['to']} "
                f"step={switch['step']} reason={switch['reason']}"
            )
        for row in top_steps:
            log(
                "  top_step "
                f"F{row['frame_idx']} state={row.get('physical_state')} event={row.get('event_id')} "
                f"source={row.get('fusion_source')} owner={row.get('camera_owner')} "
                f"step={row.get('final_step_px')} final={row.get('final_field_px')} "
                f"reason={row.get('selected_source_reason')}"
            )
        for row in problems[:5]:
            log(
                "  issue "
                f"F{row['frame_idx']} source={row.get('fusion_source')} "
                f"step={row.get('final_step_px')} issue={row.get('diagnosis_issue')}"
            )


def load_pickle(path: str) -> Any:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def find_video(camera_id: int) -> str:
    preferred = Path(PATH_VIDEOS) / f"cam{camera_id}.mp4"
    if preferred.exists():
        return str(preferred)
    candidates = sorted(glob.glob(str(Path(PATH_VIDEOS) / f"**/*cam{camera_id}*.mp4"), recursive=True))
    candidates = [p for p in candidates if "ball_2d_map_fusion" not in p.replace("\\", "/")]
    if not candidates:
        fail(f"Required camera video not found for cam{camera_id} under {PATH_VIDEOS}")
    return candidates[0]


def read_video_info(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        fail(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if frame_count <= 0 or width <= 0 or height <= 0:
        fail(f"Video has invalid metadata: {path}")
    return VideoInfo(path, fps, frame_count, width, height)


def detection_dirs() -> List[str]:
    out = [PATH_DETECTIONS_04, PATH_DETECTIONS_WINDOW_04]
    for path in list(out):
        legacy = os.path.normpath(path.replace("\\", "/").replace("/src/data/", "/data/"))
        if legacy not in out:
            out.append(legacy)
    return out


def normalize_detection_payload(payload: Any, camera_id: int) -> Dict[int, Any]:
    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        return {int(k): v for k, v in payload["detections"].items()}
    if isinstance(payload, dict) and isinstance(payload.get(str(camera_id)), dict):
        merged: Dict[int, Any] = {}
        for chunk in payload[str(camera_id)].values():
            if isinstance(chunk, dict):
                for k, v in chunk.items():
                    merged[int(k)] = v
        return merged
    if isinstance(payload, dict):
        out: Dict[int, Any] = {}
        for k, v in payload.items():
            try:
                out[int(k)] = v
            except Exception:
                continue
        return out
    return {}


def detection_file_matches(path: str, camera_id: int) -> bool:
    try:
        payload = load_pickle(path)
    except Exception:
        return False
    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        cam_num = payload.get("camera_number")
        return cam_num is None or int(cam_num) == int(camera_id)
    return bool(normalize_detection_payload(payload, camera_id))


def find_detection_file(camera_id: int) -> str:
    candidates: List[str] = []
    for directory in detection_dirs():
        if not os.path.isdir(directory):
            continue
        candidates.extend(glob.glob(os.path.join(directory, f"detections_cam{camera_id}_*_full.pkl")))
        candidates.extend(glob.glob(os.path.join(directory, f"*cam{camera_id}*.pkl")))
        legacy = os.path.join(directory, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)
    candidates = [p for p in sorted(set(candidates), key=os.path.getmtime, reverse=True) if "3D_detections" not in p]
    for candidate in candidates:
        if detection_file_matches(candidate, camera_id):
            return candidate
    fail(f"No usable detection PKL found for cam{camera_id}. Searched: {detection_dirs()}")
    return ""


def load_detection_records(camera_id: int, path: str) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    payload = load_pickle(path)
    raw_by_frame = normalize_detection_payload(payload, camera_id)
    by_frame: Dict[int, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    for frame_idx in sorted(raw_by_frame):
        raw_value = raw_by_frame[frame_idx]
        point = parse_point(raw_value)
        rec = {
            "frame_idx": int(frame_idx),
            "camera_id": f"cam{camera_id}",
            "center_undistorted_px": point_to_list(point),
            "center_raw_px": point_to_list(point),
            "confidence": parse_confidence(raw_value),
            "bbox": raw_value.get("bbox") if isinstance(raw_value, dict) else None,
            "detection_source": "pkl_detection" if point is not None else "missing",
            "detection_file": path,
            "raw_value_type": type(raw_value).__name__,
            "has_detection": point is not None,
        }
        by_frame[int(frame_idx)] = rec
        records.append(rec)
    return by_frame, records


def load_camera_infos() -> Dict[int, Any]:
    if not os.path.exists(PATH_CALIBRATION_MATRIX):
        fail(f"Calibration pickle missing: {PATH_CALIBRATION_MATRIX}")
    payload = load_pickle(PATH_CALIBRATION_MATRIX)
    infos: Dict[int, Any] = {}
    if isinstance(payload, list):
        for info in payload:
            cam_id = getattr(info, "camera_number", None)
            if cam_id in VALID_CAMERA_NUMBERS:
                infos[int(cam_id)] = info
    for cam_id in VALID_CAMERA_NUMBERS:
        if cam_id not in infos:
            fail(f"Calibration pickle does not contain cam{cam_id}")
    return infos


def load_homographies() -> Dict[int, np.ndarray]:
    if not os.path.exists(PATH_HOMOGRAPHY_MATRIX):
        fail(f"Homography pickle missing: {PATH_HOMOGRAPHY_MATRIX}")
    payload = load_pickle(PATH_HOMOGRAPHY_MATRIX)
    homographies: Dict[int, np.ndarray] = {}
    for info in payload if isinstance(payload, list) else []:
        try:
            src = int(getattr(info, "camera_number_1", -1))
            dst = int(getattr(info, "camera_number_2", -1))
        except Exception:
            continue
        mat = getattr(info, "homography", None)
        if src in {1, 2} and dst == 0 and mat is not None:
            arr = np.asarray(mat, dtype=np.float64)
            if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
                homographies[src] = arr
    for cam_id in VALID_CAMERA_NUMBERS:
        if cam_id not in homographies:
            fail(f"Missing cam{cam_id}->field homography in {PATH_HOMOGRAPHY_MATRIX}")
    return homographies


def court_shape() -> Tuple[int, int]:
    image = cv2.imread(PATH_COURT) if PATH_COURT and os.path.exists(PATH_COURT) else None
    if image is None:
        fail(f"Court image not readable: {PATH_COURT}")
    h, w = image.shape[:2]
    return int(h), int(w)


def project_to_field(point: Point, homography: np.ndarray) -> Point:
    if point is None:
        return None
    pts = np.asarray([[[float(point[0]), float(point[1])]]], dtype=np.float32)
    try:
        out = cv2.perspectiveTransform(pts, homography).reshape(-1, 2)[0]
    except Exception:
        return None
    if not np.all(np.isfinite(out)):
        return None
    return float(out[0]), float(out[1])


def build_camera_tracks(detections: Dict[int, Dict[str, Any]], frames: range, config: PipelineConfig) -> Dict[int, Dict[str, Any]]:
    detected = {f: parse_point(detections.get(f, {}).get("center_undistorted_px")) for f in frames}
    out: Dict[int, Dict[str, Any]] = {}
    frame_list = list(frames)
    valid_frames = [f for f in frame_list if detected.get(f) is not None]
    valid_set = set(valid_frames)
    for f in frame_list:
        point = detected.get(f)
        source = "detected" if point is not None else "missing"
        gap_length = 0
        reliable = point is not None
        if point is None:
            prevs = [p for p in valid_frames if p < f]
            nexts = [n for n in valid_frames if n > f]
            if prevs and nexts:
                prev_f = prevs[-1]
                next_f = nexts[0]
                gap_length = int(next_f - prev_f - 1)
                if gap_length <= config.short_gap_frames:
                    a = float(f - prev_f) / float(next_f - prev_f)
                    p0 = detected[prev_f]
                    p1 = detected[next_f]
                    assert p0 is not None and p1 is not None
                    point = blend(p0, p1, 1.0 - a)
                    source = "interpolated_short_gap"
                    reliable = True
        if f in valid_set:
            gap_length = 0
        out[f] = {
            "frame_idx": int(f),
            "tracked_center_px": point,
            "track_source": source,
            "gap_length": int(gap_length),
            "track_reliable": bool(reliable),
        }
    return out


def build_field_tracks(
    tracks: Dict[int, Dict[str, Any]],
    homography: np.ndarray,
    court_hw: Tuple[int, int],
    config: PipelineConfig,
    *,
    air_mask: Optional[Dict[int, bool]] = None,
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    previous_ground: Point = None
    for f in sorted(tracks):
        center = tracks[f]["tracked_center_px"]
        projected = project_to_field(center, homography)
        reject_reason = ""
        valid = projected is not None and in_field(projected, court_hw, config.field_margin_px)
        if projected is not None and not valid:
            reject_reason = "outside_field_margin"
        is_air = bool(air_mask.get(f)) if air_mask else False
        if valid and not is_air and previous_ground is not None:
            step = distance(previous_ground, projected)
            if step is not None and step > config.max_ground_step_px:
                valid = False
                reject_reason = f"ground_step_too_large_{step:.1f}px"
        if valid and not is_air:
            previous_ground = projected
        out[f] = {
            "frame_idx": int(f),
            "field_px": projected,
            "video_px": center,
            "field_source": tracks[f]["track_source"],
            "field_valid": bool(valid),
            "reject_reason": reject_reason,
            "raw_projected_field_px": projected,
        }
    return out


def detect_air_events(
    cam1_fields: Dict[int, Dict[str, Any]],
    cam2_fields: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
) -> Tuple[Dict[int, str], Dict[int, Optional[int]], List[Dict[str, Any]]]:
    states: Dict[int, str] = {}
    event_by_frame: Dict[int, Optional[int]] = {}
    in_air = False
    for f in frames:
        p1 = cam1_fields[f]["raw_projected_field_px"]
        p2 = cam2_fields[f]["raw_projected_field_px"]
        agreement = distance(p1, p2)
        if agreement is not None:
            if not in_air and agreement > config.air_enter_px:
                in_air = True
            elif in_air and agreement < config.air_exit_px:
                in_air = False
        states[f] = "air" if in_air else "ground"

    events: List[Dict[str, Any]] = []
    current_start: Optional[int] = None
    event_id = 0
    for f in frames:
        if states[f] == "air" and current_start is None:
            current_start = int(f)
        if (states[f] != "air" or f == frames.stop - 1) and current_start is not None:
            end_f = int(f if states[f] == "air" and f == frames.stop - 1 else f - 1)
            duration = end_f - current_start + 1
            if duration >= 3:
                events.append(
                    {
                        "event_id": event_id,
                        "start_frame": current_start,
                        "end_frame": end_f,
                        "duration_frames": duration,
                        "event_label": "long_difficult_air_event" if duration >= 80 else "short_air_event",
                    }
                )
                for ef in range(current_start, end_f + 1):
                    event_by_frame[ef] = event_id
                event_id += 1
            else:
                for ef in range(current_start, end_f + 1):
                    states[ef] = "ground"
            current_start = None
    for f in frames:
        event_by_frame.setdefault(f, None)
    return states, event_by_frame, events


def projection_matrix(camera_info: Any) -> np.ndarray:
    k = np.asarray(camera_info.newcameramtx, dtype=np.float64)
    extrinsic = np.asarray(camera_info.extrinsic_matrix, dtype=np.float64)
    return k @ np.linalg.inv(extrinsic)[:3, :]


def triangulate(point1: Tuple[float, float], point2: Tuple[float, float], cam1_info: Any, cam2_info: Any) -> np.ndarray:
    p1 = np.asarray([point1], dtype=np.float32)
    p2 = np.asarray([point2], dtype=np.float32)
    point4d = cv2.triangulatePoints(projection_matrix(cam1_info), projection_matrix(cam2_info), p1.T, p2.T)
    return cv2.convertPointsFromHomogeneous(point4d.T)[0][0].astype(np.float64)


def project_world_to_camera(world_xyz: Sequence[float], camera_info: Any) -> Point:
    proj = projection_matrix(camera_info) @ np.asarray([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
    if not np.all(np.isfinite(proj)) or abs(float(proj[2])) < 1e-9:
        return None
    return float(proj[0] / proj[2]), float(proj[1] / proj[2])


def reprojection_error(world_xyz: Sequence[float], point1: Point, point2: Point, cam1_info: Any, cam2_info: Any) -> Optional[float]:
    errs: List[float] = []
    for point, info in ((point1, cam1_info), (point2, cam2_info)):
        if point is None:
            continue
        projected = project_world_to_camera(world_xyz, info)
        if projected is None:
            continue
        errs.append(float(math.hypot(projected[0] - point[0], projected[1] - point[1])))
    if not errs:
        return None
    return float(np.mean(np.asarray(errs, dtype=np.float64)))


def world_xy_to_field_px(world_xyz: Sequence[float], court_hw: Tuple[int, int], config: PipelineConfig) -> Point:
    h, w = court_hw
    if h <= 1 or w <= 1:
        return None
    x = np.clip(float(world_xyz[0]) / config.court_width_m, 0.0, 1.0)
    y = np.clip(float(world_xyz[1]) / config.court_height_m, 0.0, 1.0)
    return float(x * (w - 1)), float(y * (h - 1))


def world_xy_to_field_px_unclipped(world_xyz: Sequence[float], court_hw: Tuple[int, int], config: PipelineConfig) -> Point:
    h, w = court_hw
    if h <= 1 or w <= 1:
        return None
    x = float(world_xyz[0]) / config.court_width_m
    y = float(world_xyz[1]) / config.court_height_m
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return float(x * (w - 1)), float(y * (h - 1))


def height_sign(camera_infos: Dict[int, Any]) -> float:
    values = []
    for info in camera_infos.values():
        try:
            values.append(float(np.asarray(info.extrinsic_matrix, dtype=np.float64)[2, 3]))
        except Exception:
            pass
    return -1.0 if values and float(np.median(values)) < 0.0 else 1.0


def find_existing_3d_pickle() -> Optional[str]:
    base = Path(PATH_3D_DETECTIONS_04)
    if base.exists():
        preferred = base / "points_3d_stereo_only.pkl"
        if preferred.exists():
            return str(preferred)
        candidates = []
        candidates.extend(glob.glob(str(base / "points_3d_full_video.pkl")))
        candidates.extend(glob.glob(str(base / "points_3d_full_*.pkl")))
        return sorted(set(candidates), key=os.path.getmtime, reverse=True)[0] if candidates else None
    return None


def parse_existing_3d(path: Optional[str]) -> Dict[int, Tuple[float, float, float]]:
    if not path:
        return {}
    try:
        payload = load_pickle(path)
    except Exception:
        return {}
    out: Dict[int, Tuple[float, float, float]] = {}
    if not isinstance(payload, dict):
        return out
    for k, value in payload.items():
        try:
            frame_idx = int(k)
        except Exception:
            continue
        candidate = value[0] if isinstance(value, list) and value else value
        if isinstance(candidate, np.ndarray):
            candidate = candidate.tolist()
        if isinstance(candidate, (list, tuple)) and len(candidate) >= 3:
            try:
                xyz = (float(candidate[0]), float(candidate[1]), float(candidate[2]))
            except Exception:
                continue
            if all(math.isfinite(v) for v in xyz):
                out[frame_idx] = xyz
    return out


def load_3d_source_flags() -> Dict[int, Dict[str, Any]]:
    base = Path(PATH_3D_DETECTIONS_04)
    out: Dict[int, Dict[str, Any]] = {}
    jsonl_path = base / "points_3d_all_with_flags.jsonl"
    if jsonl_path.exists():
        try:
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    frame_idx = int(row.get("frame_idx"))
                    out[frame_idx] = row
        except Exception:
            out = {}
    if out:
        return out

    flags_path = base / "points_3d_full_video_flags.json"
    if flags_path.exists():
        try:
            payload = json.loads(flags_path.read_text(encoding="utf-8"))
            flags = payload.get("flags_by_frame", {})
            if isinstance(flags, dict):
                for key, value in flags.items():
                    try:
                        out[int(key)] = value if isinstance(value, dict) else {}
                    except Exception:
                        continue
        except Exception:
            return {}
    return out


def parse_tracked_3d_jsonl(path: Path, config: PipelineConfig) -> Dict[int, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows: Dict[int, Dict[str, Any]] = {}
    previous_point: WorldPoint = None
    previous_frame: Optional[int] = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                frame_idx = int(row.get("frame_idx"))
                xyz = (float(row["x"]), float(row["y"]), float(row["z"]))
                if not all(math.isfinite(v) for v in xyz):
                    continue
                valid = True
                reason = ""
                if not (-5.0 <= xyz[0] <= 55.0 and -5.0 <= xyz[1] <= 35.0 and -4.0 <= xyz[2] <= 16.0):
                    valid = False
                    reason = "tracked_3d_world_bounds_rejected"
                elif abs(float(xyz[2])) > config.tracked_3d_max_height_m:
                    valid = False
                    reason = "tracked_3d_height_rejected"
                elif previous_point is not None and previous_frame is not None and frame_idx - previous_frame <= 4:
                    step_m = float(np.linalg.norm(np.asarray(xyz) - np.asarray(previous_point)))
                    if step_m > config.tracked_3d_max_step_m:
                        valid = False
                        reason = f"tracked_3d_step_rejected_{step_m:.1f}m"
                rows[frame_idx] = {
                    "world_xyz": xyz,
                    "source_type": row.get("source_type", ""),
                    "measurement_available": bool(row.get("measurement_available")),
                    "tracked_valid": bool(valid),
                    "tracked_reject_reason": reason,
                }
                if valid:
                    previous_point = xyz
                    previous_frame = frame_idx
    except Exception:
        return {}
    return rows


def build_stereo_records(
    cam1_tracks: Dict[int, Dict[str, Any]],
    cam2_tracks: Dict[int, Dict[str, Any]],
    camera_infos: Dict[int, Any],
    court_hw: Tuple[int, int],
    frames: range,
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    sign = height_sign(camera_infos)
    optional_path = find_existing_3d_pickle()
    optional_points = parse_existing_3d(optional_path)
    optional_flags = load_3d_source_flags()
    tracked_points = parse_tracked_3d_jsonl(Path(PATH_3D_DETECTIONS_04) / "tracked_3d_trajectory.jsonl", config)
    optional_name = Path(optional_path).name if optional_path else ""
    optional_is_stereo_only = optional_name == "points_3d_stereo_only.pkl"
    records: Dict[int, Dict[str, Any]] = {}
    previous_valid_stereo_field: Point = None
    previous_valid_stereo_frame: Optional[int] = None
    for f in frames:
        p1 = cam1_tracks[f]["tracked_center_px"] if cam1_tracks[f]["track_reliable"] else None
        p2 = cam2_tracks[f]["tracked_center_px"] if cam2_tracks[f]["track_reliable"] else None
        xyz: WorldPoint = None
        source = "missing"
        reject_reason = ""
        err: Optional[float] = None
        source_metadata = optional_flags.get(f, {})
        source_confidence = source_metadata.get("confidence_score")
        source_flag = str(source_metadata.get("confidence_flag", ""))
        source_type = str(source_metadata.get("source", ""))

        if f in optional_points:
            if optional_is_stereo_only or source_type == "stereo" or not source_type:
                xyz = optional_points[f]
                source = f"external_stereo_only:{optional_name}" if optional_is_stereo_only else f"external_stereo_flagged:{optional_name}"
                err = source_metadata.get("mean_stereo_reproj_error")
                try:
                    err = None if err in {"", None} else float(err)
                except Exception:
                    err = None
            else:
                reject_reason = f"external_3d_not_stereo_{source_type}"

        p1_detected = p1 is not None and cam1_tracks[f].get("track_source") == "detected"
        p2_detected = p2 is not None and cam2_tracks[f].get("track_source") == "detected"
        if xyz is None and p1_detected and p2_detected:
            try:
                arr = triangulate(p1, p2, camera_infos[1], camera_infos[2])
                if np.all(np.isfinite(arr)):
                    xyz = (float(arr[0]), float(arr[1]), float(arr[2]))
                    err = reprojection_error(xyz, p1, p2, camera_infos[1], camera_infos[2])
                    source = "computed_stereo_detected_only"
            except Exception as exc:
                reject_reason = f"triangulation_failed:{exc}"
        elif xyz is None and p1 is not None and p2 is not None and not (p1_detected and p2_detected):
            reject_reason = "computed_stereo_skipped_non_detected_tracks"

        tracked_meta = tracked_points.get(f)
        if xyz is None and tracked_meta is not None:
            # The tracked trajectory may have been generated from the legacy mixed
            # stereo+mono pickle. Only promote it to stereo evidence when the
            # source metadata for this frame says the underlying 3D was true stereo.
            if source_type == "stereo" and tracked_meta.get("tracked_valid") and tracked_meta.get("measurement_available"):
                xyz = tracked_meta["world_xyz"]
                source = "tracked_3d_helper_measurement"
            else:
                reject_reason = tracked_meta.get("tracked_reject_reason") or "tracked_3d_not_measurement"

        reprojection_errors: List[float] = []
        if xyz is not None:
            for point, camera_id in ((p1, 1), (p2, 2)):
                if point is None:
                    continue
                projected = project_world_to_camera(xyz, camera_infos[camera_id])
                point_error = distance(projected, point)
                if point_error is not None:
                    reprojection_errors.append(float(point_error))
            if reprojection_errors:
                err = float(np.mean(np.asarray(reprojection_errors, dtype=np.float64)))
            elif source.startswith("external_stereo"):
                err = err

        height_z = None if xyz is None else max(0.0, float(sign) * float(xyz[2]))
        field_px = None if xyz is None else world_xy_to_field_px_unclipped(xyz, court_hw, config)
        valid = xyz is not None and field_px is not None
        reprojection_warning = ""
        if valid:
            x, y, z = xyz
            if not (-5.0 <= x <= 55.0 and -5.0 <= y <= 35.0 and -4.0 <= z <= 16.0):
                valid = False
                reject_reason = "stereo_world_bounds_rejected"
            elif not in_field(field_px, court_hw, config.stereo_field_margin_px):
                valid = False
                reject_reason = "stereo_field_bounds_rejected"
            if err is not None and err > config.stereo_reprojection_gate_px:
                valid = False
                reject_reason = f"stereo_reprojection_rejected_{err:.1f}px"
            elif err is None and source.startswith("external_stereo") and not optional_is_stereo_only:
                valid = False
                reject_reason = "external_stereo_reprojection_missing"
            elif source == "tracked_3d_helper_measurement":
                reprojection_warning = "tracked_3d_helper_used_no_stereo_source"
            if valid and previous_valid_stereo_field is not None:
                stereo_step = distance(previous_valid_stereo_field, field_px)
                frame_gap = int(f) - int(previous_valid_stereo_frame or f)
                if frame_gap <= 4 and stereo_step is not None and stereo_step > config.stereo_temporal_jump_px:
                    valid = False
                    reject_reason = f"stereo_temporal_jump_rejected_{stereo_step:.1f}px"
        if valid:
            previous_valid_stereo_field = field_px
            previous_valid_stereo_frame = int(f)
        records[f] = {
            "frame_idx": int(f),
            "world_xyz": xyz,
            "stereo_field_px": field_px,
            "stereo_field_px_clipped": None if xyz is None else world_xy_to_field_px(xyz, court_hw, config),
            "height_z": height_z,
            "reprojection_error_px": err,
            "stereo_source": source,
            "stereo_source_metadata": source_type,
            "stereo_confidence_score": source_confidence,
            "stereo_confidence_flag": source_flag,
            "stereo_valid": bool(valid),
            "stereo_reject_reason": reject_reason,
            "stereo_reprojection_warning": reprojection_warning,
        }
    return records


def single_camera_reliability(
    camera_id: int,
    fields: Dict[int, Dict[str, Any]],
    frames: range,
    states: Dict[int, str],
    court_hw: Tuple[int, int],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    sorted_frames = list(frames)
    for f in sorted_frames:
        point = fields[f]["raw_projected_field_px"]
        reliable = fields[f]["field_source"] in {"detected", "interpolated_short_gap"} and point is not None
        reason = "ok" if reliable else fields[f].get("reject_reason") or "missing"
        margin = config.air_observation_margin_px if states[f] == "air" else config.field_margin_px
        if reliable and not in_field(point, court_hw, margin):
            reliable = False
            reason = "outside_field"
        if reliable:
            prev_points = [
                fields[p]["raw_projected_field_px"]
                for p in range(max(frames.start, f - config.observation_smooth_window), f)
                if fields[p]["raw_projected_field_px"] is not None
            ]
            next_points = [
                fields[n]["raw_projected_field_px"]
                for n in range(f + 1, min(frames.stop, f + config.observation_smooth_window + 1))
                if fields[n]["raw_projected_field_px"] is not None
            ]
            local_steps = [distance(point, p) for p in prev_points + next_points]
            finite_steps = [s for s in local_steps if s is not None]
            if finite_steps and len(finite_steps) <= 1 and max(finite_steps) > config.max_air_observation_step_px * 1.5:
                reliable = False
                reason = "isolated_spike"
            elif finite_steps and min(finite_steps) > config.max_air_observation_step_px * (1.8 if states[f] == "air" else 1.0):
                reliable = False
                reason = "impossible_local_jump"
        out[f] = {
            "frame_idx": int(f),
            "camera_id": f"cam{camera_id}",
            "observation_field_px": point,
            "observation_reliable": bool(reliable),
            "observation_reject_reason": reason,
        }
    return out


def median_point(points: Sequence[Tuple[float, float]]) -> Point:
    if not points:
        return None
    arr = np.asarray(points, dtype=np.float64)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def local_stability_run(points_by_frame: Dict[int, Point], frame_idx: int, frames: range, max_step_px: float) -> int:
    if points_by_frame.get(frame_idx) is None:
        return 0
    best = 1
    for direction in (-1, 1):
        count = 1
        previous = points_by_frame.get(frame_idx)
        frame = frame_idx + direction
        while frames.start <= frame < frames.stop:
            point = points_by_frame.get(frame)
            if previous is None or point is None:
                break
            step = distance(previous, point)
            if step is None or step > max_step_px:
                break
            count += 1
            previous = point
            frame += direction
        best = max(best, count)
    return best


def interpolate_clean_points(
    valid_points: Dict[int, Tuple[float, float]],
    frames: range,
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    valid_frames = sorted(valid_points)
    interpolated: Dict[int, Dict[str, Any]] = {}
    for f in frames:
        if f in valid_points:
            interpolated[f] = {
                "point": valid_points[f],
                "source": "raw_cleaned",
                "gap_length": 0,
                "uncertainty_px": float(config.clean_homo_ground_measurement_uncertainty_px),
            }
            continue
        prevs = [p for p in valid_frames if p < f]
        nexts = [n for n in valid_frames if n > f]
        if not prevs or not nexts:
            interpolated[f] = {"point": None, "source": "missing", "gap_length": 9999, "uncertainty_px": 260.0}
            continue
        prev_f, next_f = prevs[-1], nexts[0]
        gap = int(next_f - prev_f - 1)
        if gap > int(config.clean_homo_medium_gap_frames):
            interpolated[f] = {"point": None, "source": "long_gap_missing", "gap_length": gap, "uncertainty_px": 320.0}
            continue
        alpha = float(f - prev_f) / float(next_f - prev_f)
        point = blend(valid_points[prev_f], valid_points[next_f], 1.0 - alpha)
        if gap <= int(config.clean_homo_short_gap_frames):
            source = "homography_cleaned_interpolated"
            uncertainty = 65.0 + 8.0 * gap
        else:
            source = "homography_cleaned_medium_gap_interpolated"
            uncertainty = 110.0 + 12.0 * gap
        interpolated[f] = {"point": point, "source": source, "gap_length": gap, "uncertainty_px": uncertainty}
    return interpolated


def kalman_rts_smooth_track(
    measurements: Dict[int, Point],
    measurement_uncertainty: Dict[int, float],
    frames: range,
) -> Tuple[Dict[int, Point], Dict[int, float]]:
    frame_list = list(frames)
    first_frame = next((f for f in frame_list if measurements.get(f) is not None), None)
    if first_frame is None:
        return {f: None for f in frame_list}, {f: 9999.0 for f in frame_list}

    first = measurements[first_frame]
    assert first is not None
    x = np.asarray([first[0], first[1], 0.0, 0.0], dtype=np.float64)
    p = np.diag([400.0, 400.0, 250.0, 250.0]).astype(np.float64)
    fmat = np.asarray([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    hmat = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    q = np.diag([4.0, 4.0, 20.0, 20.0]).astype(np.float64)
    eye = np.eye(4, dtype=np.float64)

    pred_x: Dict[int, np.ndarray] = {}
    pred_p: Dict[int, np.ndarray] = {}
    filt_x: Dict[int, np.ndarray] = {}
    filt_p: Dict[int, np.ndarray] = {}
    residuals: Dict[int, float] = {}

    for f in frame_list:
        x_pred = fmat @ x
        p_pred = fmat @ p @ fmat.T + q
        pred_x[f] = x_pred
        pred_p[f] = p_pred
        meas = measurements.get(f)
        if meas is not None:
            z = np.asarray([meas[0], meas[1]], dtype=np.float64)
            r_sigma = max(20.0, float(measurement_uncertainty.get(f, 90.0)))
            rmat = np.eye(2, dtype=np.float64) * (r_sigma * r_sigma)
            innovation = z - (hmat @ x_pred)
            smat = hmat @ p_pred @ hmat.T + rmat
            try:
                gain = p_pred @ hmat.T @ np.linalg.inv(smat)
            except np.linalg.LinAlgError:
                gain = p_pred @ hmat.T @ np.linalg.pinv(smat)
            x = x_pred + gain @ innovation
            p = (eye - gain @ hmat) @ p_pred
            residuals[f] = float(math.hypot(float(innovation[0]), float(innovation[1])))
        else:
            x = x_pred
            p = p_pred
            residuals[f] = 9999.0
        filt_x[f] = x
        filt_p[f] = p

    smooth_x = dict(filt_x)
    smooth_p = dict(filt_p)
    for f0, f1 in zip(reversed(frame_list[:-1]), reversed(frame_list[1:])):
        try:
            gain = filt_p[f0] @ fmat.T @ np.linalg.inv(pred_p[f1])
        except np.linalg.LinAlgError:
            gain = filt_p[f0] @ fmat.T @ np.linalg.pinv(pred_p[f1])
        smooth_x[f0] = filt_x[f0] + gain @ (smooth_x[f1] - pred_x[f1])
        smooth_p[f0] = filt_p[f0] + gain @ (smooth_p[f1] - pred_p[f1]) @ gain.T

    smoothed = {f: (float(smooth_x[f][0]), float(smooth_x[f][1])) for f in frame_list}
    return smoothed, residuals


def detect_clean_segments_and_vertices(
    track: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
) -> Tuple[Dict[int, int], Dict[int, str], Dict[int, bool]]:
    trusted_frames = [f for f in frames if track[f].get("trusted_field_px") is not None]
    segment_by_frame: Dict[int, int] = {f: -1 for f in frames}
    phase_by_frame: Dict[int, str] = {f: "missing" for f in frames}
    vertex_by_frame: Dict[int, bool] = {f: False for f in frames}
    segment_id = 0
    current: List[int] = []
    previous_point: Point = None
    for f in trusted_frames:
        point = track[f].get("trusted_field_px")
        if previous_point is not None and point is not None and (distance(previous_point, point) or 9999.0) > float(config.clean_homo_large_jump_px):
            if current:
                for cf in current:
                    segment_by_frame[cf] = segment_id
                segment_id += 1
            current = []
        current.append(f)
        previous_point = point
    if current:
        for cf in current:
            segment_by_frame[cf] = segment_id

    accelerations: Dict[int, float] = {}
    for prev_f, f, next_f in zip(trusted_frames, trusted_frames[1:], trusted_frames[2:]):
        if f - prev_f > 2 or next_f - f > 2:
            continue
        p0 = track[prev_f].get("trusted_field_px")
        p1 = track[f].get("trusted_field_px")
        p2 = track[next_f].get("trusted_field_px")
        if p0 is None or p1 is None or p2 is None:
            continue
        v0 = (p1[0] - p0[0], p1[1] - p0[1])
        v1 = (p2[0] - p1[0], p2[1] - p1[1])
        accelerations[f] = float(math.hypot(v1[0] - v0[0], v1[1] - v0[1]))
    finite_acc = [v for v in accelerations.values() if math.isfinite(v)]
    accel_threshold = max(8.0, (float(np.median(np.asarray(finite_acc))) if finite_acc else 0.0) * 2.0)
    last_vertex = -9999
    for f in sorted(accelerations, key=lambda idx: accelerations[idx], reverse=True):
        if accelerations[f] < accel_threshold:
            continue
        if f - last_vertex < 14:
            continue
        vertex_by_frame[f] = True
        last_vertex = f
    if accelerations and not any(vertex_by_frame.values()):
        strongest = max(accelerations, key=lambda idx: accelerations[idx])
        if accelerations[strongest] >= 5.0:
            vertex_by_frame[strongest] = True

    for sid in sorted(set(segment_by_frame.values())):
        if sid < 0:
            continue
        seg_frames = [f for f in frames if segment_by_frame[f] == sid]
        if len(seg_frames) < 5:
            for f in seg_frames:
                phase_by_frame[f] = "short_trusted_segment"
            continue
        p0 = track[seg_frames[0]].get("trusted_field_px")
        p1 = track[seg_frames[-1]].get("trusted_field_px")
        if p0 is None or p1 is None:
            continue
        line_len = max(1e-6, distance(p0, p1) or 1e-6)
        residuals = []
        for f in seg_frames:
            point = track[f].get("trusted_field_px")
            if point is None:
                continue
            num = abs((p1[0] - p0[0]) * (p0[1] - point[1]) - (p0[0] - point[0]) * (p1[1] - p0[1]))
            residuals.append(num / line_len)
        median_residual = float(np.median(np.asarray(residuals))) if residuals else 999.0
        phase = "ransac_linear_segment" if median_residual <= float(config.clean_homo_ransac_residual_px) else "curved_segment_detected"
        for f in seg_frames:
            phase_by_frame[f] = "trajectory_vertex" if vertex_by_frame[f] else phase
    return segment_by_frame, phase_by_frame, vertex_by_frame


def build_clean_homography_track(
    camera_id: int,
    observations: Dict[int, Dict[str, Any]],
    frames: range,
    states: Dict[int, str],
    events: List[Dict[str, Any]],
    court_hw: Tuple[int, int],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    del events
    raw_points: Dict[int, Point] = {}
    for f in frames:
        row = observations.get(f, {})
        raw_points[f] = row.get("observation_field_px", row.get("raw_projected_field_px", row.get("field_px")))

    h, w = int(court_hw[0]), int(court_hw[1])
    outlier_reasons: Dict[int, List[str]] = {f: [] for f in frames}
    cluster_sizes: Dict[int, int] = {f: 0 for f in frames}
    clean_candidates: Dict[int, Tuple[float, float]] = {}

    for f in frames:
        point = raw_points.get(f)
        if point is None:
            continue
        margin = float(config.air_observation_margin_px if states[f] == "air" else config.field_margin_px)
        if not (-margin <= point[0] <= w + margin and -margin <= point[1] <= h + margin):
            outlier_reasons[f].append("homography_outlier_outside_margin")
        neighbors = [
            raw_points[n]
            for n in range(max(frames.start, f - int(config.clean_homo_local_window_frames)), min(frames.stop, f + int(config.clean_homo_local_window_frames) + 1))
            if raw_points.get(n) is not None and distance(point, raw_points[n]) is not None and (distance(point, raw_points[n]) or 9999.0) <= float(config.clean_homo_medium_jump_px)
        ]
        cluster_sizes[f] = len(neighbors)
        if states[f] == "air" and 0 < cluster_sizes[f] < int(config.clean_homo_min_cluster_frames):
            outlier_reasons[f].append("homography_outlier_small_cluster")
        prev_point = next((raw_points[p] for p in range(f - 1, frames.start - 1, -1) if raw_points.get(p) is not None), None)
        next_point = next((raw_points[n] for n in range(f + 1, frames.stop) if raw_points.get(n) is not None), None)
        prev_step = distance(prev_point, point)
        next_step = distance(point, next_point)
        finite_steps = [s for s in (prev_step, next_step) if s is not None]
        if finite_steps and min(finite_steps) > float(config.clean_homo_suspicious_outlier_px):
            outlier_reasons[f].append("homography_outlier_local_jump")
        if len(finite_steps) == 2 and min(finite_steps) > float(config.clean_homo_large_jump_px):
            outlier_reasons[f].append("homography_outlier_local_jump")
        local_points = [
            raw_points[n]
            for n in range(max(frames.start, f - int(config.clean_homo_local_window_frames)), min(frames.stop, f + int(config.clean_homo_local_window_frames) + 1))
            if n != f and raw_points.get(n) is not None
        ]
        local_median = median_point([p for p in local_points if p is not None])
        if local_median is not None:
            local_distances = [distance(p, local_median) or 0.0 for p in local_points if p is not None]
            mad = float(np.median(np.abs(np.asarray(local_distances, dtype=np.float64) - np.median(local_distances)))) if local_distances else 0.0
            hampel_gate = max(float(config.clean_homo_suspicious_outlier_px), 4.5 * max(float(config.clean_homo_mad_floor_px), mad))
            if (distance(point, local_median) or 0.0) > hampel_gate:
                outlier_reasons[f].append("homography_outlier_hampel")
        if not outlier_reasons[f]:
            clean_candidates[f] = point

    interpolated = interpolate_clean_points(clean_candidates, frames, config)
    measurement_points = {f: interpolated[f]["point"] for f in frames}
    measurement_uncertainty = {f: float(interpolated[f]["uncertainty_px"]) for f in frames}
    smoothed, residuals = kalman_rts_smooth_track(measurement_points, measurement_uncertainty, frames)

    for _ in range(int(config.clean_homo_residual_iterations)):
        finite_residuals = [
            distance(measurement_points[f], smoothed.get(f)) or 0.0
            for f in frames
            if measurement_points.get(f) is not None and smoothed.get(f) is not None
        ]
        if not finite_residuals:
            break
        median_residual = float(np.median(np.asarray(finite_residuals, dtype=np.float64)))
        threshold = max(float(config.clean_homo_residual_floor_px), float(config.clean_homo_residual_sigma) * max(float(config.clean_homo_mad_floor_px), median_residual))
        changed = False
        for f in frames:
            point = measurement_points.get(f)
            smooth = smoothed.get(f)
            if f not in clean_candidates or point is None or smooth is None:
                continue
            residual = distance(point, smooth) or 0.0
            if residual > threshold and states[f] == "air":
                outlier_reasons[f].append(f"iterative_residual_reject:{threshold:.1f}")
                clean_candidates.pop(f, None)
                changed = True
        if not changed:
            break
        interpolated = interpolate_clean_points(clean_candidates, frames, config)
        measurement_points = {f: interpolated[f]["point"] for f in frames}
        measurement_uncertainty = {f: float(interpolated[f]["uncertainty_px"]) for f in frames}
        smoothed, residuals = kalman_rts_smooth_track(measurement_points, measurement_uncertainty, frames)

    stability_points = {f: smoothed.get(f) for f in frames}
    track: Dict[int, Dict[str, Any]] = {}
    for f in frames:
        raw = raw_points.get(f)
        cleaned = clean_candidates.get(f)
        interp = interpolated[f]
        smooth = smoothed.get(f)
        residual = distance(interp.get("point"), smooth)
        stability_run = local_stability_run(stability_points, f, frames, float(config.clean_homo_medium_jump_px))
        has_cleaned = interp.get("point") is not None
        uncertainty = float(interp.get("uncertainty_px") or 260.0)
        if residual is not None and math.isfinite(residual):
            uncertainty = max(uncertainty, min(260.0, residual * 0.55))
        trusted = (
            smooth
            if has_cleaned
            and stability_run >= int(config.clean_homo_min_trusted_run_frames)
            and uncertainty <= (float(config.clean_homo_air_measurement_uncertainty_px) if states[f] == "air" else float(config.clean_homo_low_uncertainty_px))
            else None
        )
        reasons = list(dict.fromkeys(outlier_reasons[f]))
        if interp.get("source") == "homography_cleaned_interpolated":
            reasons.append("homography_cleaned_interpolated")
        track[f] = {
            "frame_idx": int(f),
            "camera_id": int(camera_id),
            "raw_field_px": raw,
            "cleaned_field_px": cleaned if cleaned is not None else interp.get("point"),
            "smoothed_field_px": smooth,
            "trusted_field_px": trusted,
            "has_raw": raw is not None,
            "has_cleaned": has_cleaned,
            "is_outlier": bool(outlier_reasons[f]),
            "outlier_reason": "|".join(reasons),
            "local_cluster_size": int(cluster_sizes[f]),
            "local_stability_run": int(stability_run),
            "kalman_residual_px": None if residual is None else round(float(residual), 3),
            "rts_smoothed": smooth is not None,
            "trusted_segment_id": -1,
            "trajectory_phase": "missing",
            "vertex_flag": False,
            "uncertainty_px": round(float(uncertainty), 3),
            "clean_source": interp.get("source", ""),
            "gap_length": int(interp.get("gap_length") or 0),
        }

    segments, phases, vertices = detect_clean_segments_and_vertices(track, frames, config)
    for f in frames:
        track[f]["trusted_segment_id"] = int(segments[f])
        track[f]["trajectory_phase"] = phases[f]
        track[f]["vertex_flag"] = bool(vertices[f])
    return track


def cleaned_track_to_observations(
    camera_id: int,
    raw_observations: Dict[int, Dict[str, Any]],
    clean_track: Dict[int, Dict[str, Any]],
    frames: range,
    states: Dict[int, str],
    court_hw: Tuple[int, int],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for f in frames:
        raw = raw_observations[f]
        clean = clean_track[f]
        if states[f] == "ground":
            point = raw.get("observation_field_px")
            reliable = bool(raw.get("observation_reliable"))
            reason = raw.get("observation_reject_reason") or ("ok" if reliable else "missing")
        else:
            point = clean.get("trusted_field_px")
            reliable = point is not None and not clean.get("is_outlier") and bool(clean.get("has_cleaned"))
            reason = "clean_homography_trusted" if reliable else clean.get("outlier_reason") or "clean_homography_untrusted"
            if reliable and not in_field(point, court_hw, config.air_observation_margin_px):
                reliable = False
                reason = "clean_homography_outside_air_margin"
        out[f] = {
            "frame_idx": int(f),
            "camera_id": f"cam{camera_id}",
            "observation_field_px": point,
            "raw_observation_field_px": raw.get("observation_field_px"),
            "cleaned_observation_field_px": clean.get("trusted_field_px"),
            "observation_reliable": bool(reliable),
            "observation_reject_reason": reason,
            "clean_uncertainty_px": clean.get("uncertainty_px"),
            "clean_outlier_reason": clean.get("outlier_reason"),
            "clean_local_stability_run": clean.get("local_stability_run"),
            "clean_trusted_segment_id": clean.get("trusted_segment_id"),
            "clean_trajectory_phase": clean.get("trajectory_phase"),
            "clean_vertex_flag": clean.get("vertex_flag"),
        }
    return out


def clean_track_csv_rows(track: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for f in sorted(track):
        row = dict(track[f])
        for key in ("raw_field_px", "cleaned_field_px", "smoothed_field_px", "trusted_field_px"):
            row[key] = point_to_list(row.get(key))
        rows.append(row)
    return rows


def write_homography_cleaning_diagnosis(
    output_dir: Path,
    frames: range,
    events: List[Dict[str, Any]],
    cam1_clean: Dict[int, Dict[str, Any]],
    cam2_clean: Dict[int, Dict[str, Any]],
    fusion_before: Optional[List[Dict[str, Any]]],
    fusion_after: List[Dict[str, Any]],
    fps: float,
    windows_spec: str,
) -> None:
    diagnosis_dir = output_dir.parent / "debug_outputs" / "fusion_homography_cleaning_diagnosis"
    reconstruction_dir = output_dir.parent / "debug_outputs" / "fusion_reconstruction_diagnosis"
    diagnosis_dir.mkdir(parents=True, exist_ok=True)
    reconstruction_dir.mkdir(parents=True, exist_ok=True)

    write_csv(diagnosis_dir / "cam1_clean_track.csv", clean_track_csv_rows(cam1_clean))
    write_csv(diagnosis_dir / "cam2_clean_track.csv", clean_track_csv_rows(cam2_clean))

    outlier_rows: List[Dict[str, Any]] = []
    segment_rows: List[Dict[str, Any]] = []
    vertex_rows: List[Dict[str, Any]] = []
    for camera_id, track in ((1, cam1_clean), (2, cam2_clean)):
        current_segment: Optional[int] = None
        segment_start: Optional[int] = None
        segment_phase = ""
        for f in frames:
            row = track[f]
            if row.get("is_outlier"):
                outlier_rows.append(
                    {
                        "frame_idx": f,
                        "camera_id": camera_id,
                        "raw_field_px": point_to_list(row.get("raw_field_px")),
                        "outlier_reason": row.get("outlier_reason"),
                        "local_cluster_size": row.get("local_cluster_size"),
                        "kalman_residual_px": row.get("kalman_residual_px"),
                    }
                )
            sid = int(row.get("trusted_segment_id", -1))
            if sid != current_segment:
                if current_segment is not None and current_segment >= 0 and segment_start is not None:
                    segment_rows.append(
                        {
                            "camera_id": camera_id,
                            "trusted_segment_id": current_segment,
                            "start_frame": segment_start,
                            "end_frame": f - 1,
                            "phase": segment_phase,
                        }
                    )
                current_segment = sid
                segment_start = f if sid >= 0 else None
                segment_phase = str(row.get("trajectory_phase", ""))
            if row.get("vertex_flag"):
                vertex_rows.append(
                    {
                        "frame_idx": f,
                        "camera_id": camera_id,
                        "field_px": point_to_list(row.get("trusted_field_px")),
                        "trajectory_phase": row.get("trajectory_phase"),
                        "uncertainty_px": row.get("uncertainty_px"),
                    }
                )
        if current_segment is not None and current_segment >= 0 and segment_start is not None:
            segment_rows.append(
                {
                    "camera_id": camera_id,
                    "trusted_segment_id": current_segment,
                    "start_frame": segment_start,
                    "end_frame": frames.stop - 1,
                    "phase": segment_phase,
                }
            )

    write_csv(diagnosis_dir / "homography_outliers.csv", outlier_rows)
    write_csv(diagnosis_dir / "homography_segments.csv", segment_rows)
    write_csv(diagnosis_dir / "trajectory_vertices.csv", vertex_rows)

    windows = parse_diagnose_windows(windows_spec, fps) if windows_spec.strip() else []
    before_by_frame = {int(r["frame_idx"]): r for r in (fusion_before or [])}
    after_by_frame = {int(r["frame_idx"]): r for r in fusion_after}
    clean_summary: List[Dict[str, Any]] = []
    before_after_rows: List[Dict[str, Any]] = []
    measurement_rows: List[Dict[str, Any]] = []
    for label, start, end in windows:
        frames_in_window = [f for f in range(max(frames.start, start), min(frames.stop - 1, end) + 1)]
        after_rows = [after_by_frame[f] for f in frames_in_window if f in after_by_frame]
        before_rows = [before_by_frame[f] for f in frames_in_window if f in before_by_frame]
        def visible(row: Dict[str, Any]) -> bool:
            return parse_point(row.get("final_field_px")) is not None and "hidden" not in str(row.get("fusion_source", ""))
        def switches(rows: Sequence[Dict[str, Any]], key: str) -> int:
            count = 0
            prev = None
            for row in rows:
                val = row.get(key)
                if prev is not None and val != prev:
                    count += 1
                prev = val
            return count
        steps = [float(r["final_step_px"]) for r in after_rows if r.get("final_step_px") not in (None, "")]
        before_steps = [float(r["final_step_px"]) for r in before_rows if r.get("final_step_px") not in (None, "")]
        cam1_outliers = sum(1 for f in frames_in_window if cam1_clean[f].get("is_outlier"))
        cam2_outliers = sum(1 for f in frames_in_window if cam2_clean[f].get("is_outlier"))
        clean_used = sum(1 for r in after_rows if str(r.get("observation_source")) in {"cam1", "cam2"} and str(r.get("selected_source_reason", "")).find("clean") >= 0)
        vertices = sum(1 for f in frames_in_window if cam1_clean[f].get("vertex_flag") or cam2_clean[f].get("vertex_flag"))
        bridge_frames = sum(1 for r in after_rows if "bridge" in str(r.get("fusion_source", "")))
        prediction_only = sum(1 for r in after_rows if "interpolation" in str(r.get("fusion_source", "")))
        clean_summary.append(
            {
                "window": label,
                "start_frame": start,
                "end_frame": end,
                "cam1_raw_points": sum(1 for f in frames_in_window if cam1_clean[f].get("has_raw")),
                "cam1_clean_points": sum(1 for f in frames_in_window if cam1_clean[f].get("has_cleaned")),
                "cam1_outliers_removed": cam1_outliers,
                "cam1_trusted_segment_frames": sum(1 for f in frames_in_window if cam1_clean[f].get("trusted_field_px") is not None),
                "cam2_raw_points": sum(1 for f in frames_in_window if cam2_clean[f].get("has_raw")),
                "cam2_clean_points": sum(1 for f in frames_in_window if cam2_clean[f].get("has_cleaned")),
                "cam2_outliers_removed": cam2_outliers,
                "cam2_trusted_segment_frames": sum(1 for f in frames_in_window if cam2_clean[f].get("trusted_field_px") is not None),
                "vertices_detected": vertices,
            }
        )
        before_after_rows.append(
            {
                "window": label,
                "visible_frames_before": sum(1 for r in before_rows if visible(r)) if before_rows else "",
                "visible_frames_after": sum(1 for r in after_rows if visible(r)),
                "hidden_frames_before": sum(1 for r in before_rows if not visible(r)) if before_rows else "",
                "hidden_frames_after": sum(1 for r in after_rows if not visible(r)),
                "source_switches_before": switches(before_rows, "fusion_source") if before_rows else "",
                "source_switches_after": switches(after_rows, "fusion_source"),
                "owner_switches_before": switches(before_rows, "camera_owner") if before_rows else "",
                "owner_switches_after": switches(after_rows, "camera_owner"),
                "max_final_step_before": round(max(before_steps), 3) if before_steps else "",
                "max_final_step_after": round(max(steps), 3) if steps else "",
                "median_final_step_before": round(float(np.median(np.asarray(before_steps))), 3) if before_steps else "",
                "median_final_step_after": round(float(np.median(np.asarray(steps))), 3) if steps else "",
                "cam1_outliers_removed": cam1_outliers,
                "cam2_outliers_removed": cam2_outliers,
                "clean_cam_measurement_used_frames": clean_used,
                "bridge_prior_frames": bridge_frames,
                "prediction_only_frames": prediction_only,
                "vertices_detected": vertices,
                "protected_duration_frames_lost": 0,
                "verdict": "review_video" if not steps else "metrics_written",
            }
        )
        for f in frames_in_window:
            after = after_by_frame.get(f, {})
            before = before_by_frame.get(f, {})
            measurement_rows.append(
                {
                    "window": label,
                    "frame_idx": f,
                    "cam1_raw": point_to_list(cam1_clean[f].get("raw_field_px")),
                    "cam1_cleaned": point_to_list(cam1_clean[f].get("trusted_field_px")),
                    "cam1_outlier_reason": cam1_clean[f].get("outlier_reason"),
                    "cam2_raw": point_to_list(cam2_clean[f].get("raw_field_px")),
                    "cam2_cleaned": point_to_list(cam2_clean[f].get("trusted_field_px")),
                    "cam2_outlier_reason": cam2_clean[f].get("outlier_reason"),
                    "stereo": after.get("stereo_field_px"),
                    "bridge_prior": after.get("bridge_field_px"),
                    "final_before": before.get("final_field_px"),
                    "final_after": after.get("final_field_px"),
                    "measurement_accepted": after.get("observation_source"),
                    "selected_source": after.get("fusion_source"),
                    "selected_reason": after.get("selected_source_reason"),
                }
            )

    event_rows = []
    for event in events:
        subset = [r for r in fusion_after if r.get("event_id") == event.get("event_id")]
        event_rows.append(
            {
                "event_id": event.get("event_id"),
                "start_frame": event.get("start_frame"),
                "end_frame": event.get("end_frame"),
                "duration_frames": event.get("duration_frames"),
                "visible_frames": sum(1 for r in subset if parse_point(r.get("final_field_px")) is not None),
                "clean_cam_measurement_used_frames": sum(1 for r in subset if r.get("observation_source") in {"cam1", "cam2"}),
                "bridge_prior_frames": sum(1 for r in subset if "bridge" in str(r.get("fusion_source", ""))),
                "vertices_detected": sum(1 for f in range(int(event["start_frame"]), int(event["end_frame"]) + 1) if cam1_clean[f].get("vertex_flag") or cam2_clean[f].get("vertex_flag")),
            }
        )

    write_csv(diagnosis_dir / "clean_track_window_summary.csv", clean_summary)
    write_csv(reconstruction_dir / "air_event_reconstruction_summary.csv", event_rows)
    write_csv(reconstruction_dir / "measurement_acceptance.csv", measurement_rows)
    write_csv(reconstruction_dir / "before_after_bad_windows.csv", before_after_rows)


def bridge_air_margin_contains(point: Point, config: PipelineConfig) -> bool:
    if point is None:
        return False
    margin = float(config.bridge_mono_anchor_margin_px)
    return -margin <= point[0] <= 1840.0 + margin and -margin <= point[1] <= 1012.0 + margin


def classify_bridge_anchor(source: str, frame_idx: int, start: int, end: int) -> str:
    if source.startswith("stereo3d"):
        return "stereo3d_anchor"
    if source.startswith("cam1"):
        if frame_idx <= start + 6:
            return "takeoff_observation_anchor"
        if frame_idx >= end - 10:
            return "landing_observation_anchor"
        return "stable_cam1_air_anchor"
    if source.startswith("cam2"):
        if frame_idx <= start + 6:
            return "takeoff_observation_anchor"
        if frame_idx >= end - 10:
            return "landing_observation_anchor"
        return "stable_cam2_air_anchor"
    if frame_idx < start:
        return "pre_air_ground_anchor"
    if frame_idx > end:
        return "post_air_ground_anchor"
    return "ground_air_anchor"


def validate_bridge_correction_anchor(
    frame_idx: int,
    point: Point,
    source: str,
    event_start: int,
    event_end: int,
    previous_anchor: Optional[Dict[str, Any]],
    other_camera_point: Point,
    stereo_point: Point,
    stable_run: int,
    config: PipelineConfig,
) -> Tuple[bool, str]:
    if point is None:
        return False, "missing"
    if not bridge_air_margin_contains(point, config):
        return False, "outside_air_margin"
    if source in {"cam1", "cam2"} and stable_run < int(config.bridge_mono_anchor_min_run):
        return False, "mono_anchor_rejected_short_run"
    stereo_distance = distance(point, stereo_point)
    if stereo_distance is not None and stereo_distance > float(config.bridge_delayed_distance_px):
        return False, "mono_anchor_rejected_contradicts_stereo"
    other_distance = distance(point, other_camera_point)
    if other_distance is not None and other_distance > float(config.air_landing_observation_gate_px):
        return False, "mono_anchor_rejected_other_camera_disagrees"
    if previous_anchor is not None:
        gap = max(1, int(frame_idx) - int(previous_anchor["frame_idx"]))
        anchor_step = distance(point, previous_anchor.get("point"))
        max_step = max(float(config.bridge_anchor_max_step_px), 35.0 * float(gap))
        if anchor_step is not None and anchor_step > max_step:
            return False, f"mono_anchor_rejected_anchor_jump_{anchor_step:.1f}px"
    return True, "accepted"


def collect_bridge_correction_anchors(
    event: Dict[str, Any],
    states: Dict[int, str],
    cam1_obs: Dict[int, Dict[str, Any]],
    cam2_obs: Dict[int, Dict[str, Any]],
    stereo: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
) -> List[Dict[str, Any]]:
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    candidates: List[Dict[str, Any]] = []
    previous_accepted: Optional[Dict[str, Any]] = None
    for f in range(max(frames.start, start - 10), min(frames.stop, end + 11)):
        if stereo[f]["stereo_valid"] and stereo[f]["stereo_field_px"] is not None:
            point = stereo[f]["stereo_field_px"]
            anchor = {
                "frame_idx": int(f),
                "point": point,
                "source": "stereo3d",
                "weight": float(config.bridge_stereo_anchor_weight),
                "confidence": 1.0,
                "stable_run": 999,
                "accepted": True,
                "reason": "stereo3d_anchor",
                "role": classify_bridge_anchor("stereo3d", f, start, end),
                "distance_to_other_camera": None,
                "distance_to_stereo": 0.0,
            }
            candidates.append(anchor)
            previous_accepted = anchor
            continue

        if states[f] == "ground":
            ground_points = [
                obs["observation_field_px"]
                for obs in (cam1_obs[f], cam2_obs[f])
                if obs["observation_reliable"] and obs["observation_field_px"] is not None
            ]
            if ground_points:
                point = ground_points[0]
                if len(ground_points) == 2:
                    point = blend(ground_points[0], ground_points[1], 0.5)
                anchor = {
                    "frame_idx": int(f),
                    "point": point,
                    "source": "ground",
                    "weight": float(config.bridge_ground_anchor_weight),
                    "confidence": 0.72,
                    "stable_run": len(ground_points),
                    "accepted": True,
                    "reason": "ground_observation_anchor",
                    "role": classify_bridge_anchor("ground", f, start, end),
                    "distance_to_other_camera": distance(ground_points[0], ground_points[1]) if len(ground_points) == 2 else None,
                    "distance_to_stereo": None,
                }
                candidates.append(anchor)
                previous_accepted = anchor
            continue

        for source, obs_map, other_map in (("cam2", cam2_obs, cam1_obs), ("cam1", cam1_obs, cam2_obs)):
            obs = obs_map[f]
            point = obs["observation_field_px"] if obs["observation_reliable"] else None
            if point is None:
                continue
            prev_same = obs_map.get(f - 1, {})
            next_same = obs_map.get(f + 1, {})
            prev_step = distance(point, prev_same.get("observation_field_px") if prev_same.get("observation_reliable") else None)
            next_step = distance(point, next_same.get("observation_field_px") if next_same.get("observation_reliable") else None)
            finite_local_steps = [s for s in (prev_step, next_step) if s is not None]
            if finite_local_steps and min(finite_local_steps) > float(config.max_air_observation_step_px) * 0.75:
                candidates.append(
                    {
                        "frame_idx": int(f),
                        "point": point,
                        "source": source,
                        "weight": 0.0,
                        "confidence": 0.0,
                        "stable_run": 0,
                        "accepted": False,
                        "reason": "mono_anchor_rejected_local_jump",
                        "role": classify_bridge_anchor(source, f, start, end),
                    }
                )
                continue
            stable_run = stable_observation_run(f, end, source, cam1_obs, cam2_obs, config)
            other_point = other_map[f]["observation_field_px"] if other_map[f]["observation_reliable"] else None
            accepted, reason = validate_bridge_correction_anchor(
                f,
                point,
                source,
                start,
                end,
                previous_accepted,
                other_point,
                stereo[f]["stereo_field_px"] if stereo[f]["stereo_valid"] else None,
                stable_run,
                config,
            )
            anchor = {
                "frame_idx": int(f),
                "point": point,
                "source": source,
                "weight": float(config.bridge_mono_anchor_weight),
                "confidence": 0.78 if accepted else 0.0,
                "stable_run": int(stable_run),
                "accepted": bool(accepted),
                "reason": reason if accepted else reason,
                "role": classify_bridge_anchor(source, f, start, end),
                "distance_to_other_camera": distance(point, other_point),
                "distance_to_stereo": distance(point, stereo[f]["stereo_field_px"] if stereo[f]["stereo_valid"] else None),
            }
            candidates.append(anchor)
            if accepted:
                previous_accepted = anchor
    return candidates


def select_bridge_anchors(anchor_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_frame: Dict[int, Dict[str, Any]] = {}
    for anchor in anchor_candidates:
        if not anchor.get("accepted"):
            continue
        frame_idx = int(anchor["frame_idx"])
        current = by_frame.get(frame_idx)
        if current is None or float(anchor.get("weight", 0.0)) > float(current.get("weight", 0.0)):
            by_frame[frame_idx] = anchor
    return [by_frame[f] for f in sorted(by_frame)]


def interpolate_corrected_bridge(anchors: List[Dict[str, Any]], frame: int) -> Point:
    return interpolate_points_by_frame([(int(a["frame_idx"]), a["point"]) for a in anchors], frame)


def nearest_bridge_anchor(anchors: List[Dict[str, Any]], frame_idx: int) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    if not anchors:
        return None, None
    nearest = min(anchors, key=lambda a: abs(int(a["frame_idx"]) - int(frame_idx)))
    return nearest, abs(int(nearest["frame_idx"]) - int(frame_idx))


def smooth_corrected_bridge_path(points: Dict[int, Point], anchors: List[Dict[str, Any]], config: PipelineConfig) -> Dict[int, Point]:
    anchor_frames = {int(a["frame_idx"]) for a in anchors}
    smoothed = dict(points)
    for f, point in points.items():
        if point is None or f in anchor_frames:
            continue
        prev_point = points.get(f - 1)
        next_point = points.get(f + 1)
        if prev_point is None or next_point is None:
            continue
        local = blend(blend(prev_point, next_point, 0.5), point, 0.35)
        shift = distance(point, local)
        if shift is not None and shift <= float(config.bridge_max_smoothing_displacement_px):
            smoothed[f] = local
    return smoothed


def build_corrected_bridge_for_event(
    event: Dict[str, Any],
    states: Dict[int, str],
    cam1_obs: Dict[int, Dict[str, Any]],
    cam2_obs: Dict[int, Dict[str, Any]],
    stereo: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
) -> Tuple[Dict[int, Point], List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates = collect_bridge_correction_anchors(event, states, cam1_obs, cam2_obs, stereo, frames, config)
    anchors = select_bridge_anchors(candidates)
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    points = {f: interpolate_corrected_bridge(anchors, f) for f in range(start, end + 1)}
    points = smooth_corrected_bridge_path(points, anchors, config)
    return points, anchors, candidates


def interpolate_points_by_frame(anchors: List[Tuple[int, Tuple[float, float]]], frame: int) -> Point:
    if not anchors:
        return None
    anchors = sorted(anchors)
    if frame <= anchors[0][0]:
        return anchors[0][1]
    if frame >= anchors[-1][0]:
        return anchors[-1][1]
    for (f0, p0), (f1, p1) in zip(anchors, anchors[1:]):
        if f0 <= frame <= f1:
            if f1 == f0:
                return p0
            a = float(frame - f0) / float(f1 - f0)
            return blend(p0, p1, 1.0 - a)
    return None


def build_bridge_tracks(
    events: List[Dict[str, Any]],
    states: Dict[int, str],
    cam1_obs: Dict[int, Dict[str, Any]],
    cam2_obs: Dict[int, Dict[str, Any]],
    stereo: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    bridge: Dict[int, Dict[str, Any]] = {
        f: {
            "frame_idx": int(f),
            "event_id": None,
            "bridge_field_px": None,
            "bridge_source": "none",
            "bridge_support_count": 0,
            "bridge_confidence": 0.0,
            "bridge_anchors": [],
            "nearest_anchor_distance_frames": None,
            "nearest_anchor_source": "",
            "bridge_corrected_by_mono": False,
            "bridge_anchor_quality": "",
            "bridge_stale": True,
            "bridge_delayed_risk": False,
            "bridge_reject_reason": "no_bridge_event",
            "bridge_anchor_reject_counts": {},
        }
        for f in frames
    }
    for event in events:
        event_id = int(event["event_id"])
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        corrected_points, accepted_anchors, anchor_candidates = build_corrected_bridge_for_event(
            event,
            states,
            cam1_obs,
            cam2_obs,
            stereo,
            frames,
            config,
        )
        anchor_records = [
            {
                "frame_idx": int(a["frame_idx"]),
                "source": a.get("source", ""),
                "field_px": point_to_list(a.get("point")),
                "role": a.get("role", ""),
                "weight": round(float(a.get("weight", 0.0)), 3),
                "confidence": round(float(a.get("confidence", 0.0)), 3),
                "stable_run": int(a.get("stable_run", 0)),
                "reason": a.get("reason", ""),
            }
            for a in accepted_anchors
        ]
        support_count = len(accepted_anchors)
        accepted_by_frame = {int(a["frame_idx"]): a for a in accepted_anchors}
        rejected_reasons = Counter(str(a.get("reason", "")) for a in anchor_candidates if not a.get("accepted"))
        for f in range(start, end + 1):
            point = corrected_points.get(f)
            nearest_anchor, nearest_gap = nearest_bridge_anchor(accepted_anchors, f)
            nearest_source = "" if nearest_anchor is None else str(nearest_anchor.get("source", ""))
            nearest_gap_value = 999 if nearest_gap is None else int(nearest_gap)
            stale = nearest_gap_value > int(config.bridge_stale_anchor_gap_frames)
            same_frame_anchor = accepted_by_frame.get(f)
            corrected_by_mono = bool(
                (same_frame_anchor is not None and same_frame_anchor.get("source") in {"cam1", "cam2"})
                or any(abs(int(a["frame_idx"]) - f) <= 2 and a.get("source") in {"cam1", "cam2"} for a in accepted_anchors)
            )
            base_confidence = 0.0
            if point is not None and support_count:
                if nearest_source == "stereo3d":
                    base_confidence = 0.88
                elif nearest_source in {"cam1", "cam2"}:
                    base_confidence = 0.74
                elif nearest_source == "ground":
                    base_confidence = 0.58
                else:
                    base_confidence = 0.5
                distance_penalty = min(0.35, nearest_gap_value / max(1.0, float(config.bridge_stale_anchor_gap_frames)) * 0.35)
                support_bonus = min(0.12, support_count / 80.0)
                base_confidence = max(0.0, min(0.92, base_confidence + support_bonus - distance_penalty))
                if stale:
                    base_confidence = min(base_confidence, 0.35)
            cam_distances = [
                distance(point, obs["observation_field_px"])
                for obs in (cam1_obs[f], cam2_obs[f])
                if obs["observation_reliable"] and obs["observation_field_px"] is not None
            ]
            finite_cam_distances = [d for d in cam_distances if d is not None]
            delayed_risk = bool(finite_cam_distances and min(finite_cam_distances) > float(config.bridge_delayed_distance_px))
            if delayed_risk and not corrected_by_mono:
                base_confidence = min(base_confidence, 0.38)
            if nearest_source == "stereo3d":
                bridge_source = "bridge_prior_from_ground_stereo"
            elif nearest_source == "ground":
                bridge_source = "bridge_prior_from_ground_stereo"
            elif nearest_source == "cam1":
                bridge_source = "bridge_soft_supported_by_clean_cam1"
                base_confidence = min(base_confidence, 0.68)
            elif nearest_source == "cam2":
                bridge_source = "bridge_soft_supported_by_clean_cam2"
                base_confidence = min(base_confidence, 0.68)
            else:
                bridge_source = "none"
            bridge[f] = {
                "frame_idx": int(f),
                "event_id": event_id,
                "bridge_field_px": point,
                "bridge_source": bridge_source if point is not None else "none",
                "bridge_support_count": int(support_count),
                "bridge_confidence": float(base_confidence),
                "bridge_anchors": anchor_records,
                "nearest_anchor_distance_frames": nearest_gap_value if nearest_anchor is not None else None,
                "nearest_anchor_source": nearest_source,
                "bridge_corrected_by_mono": bool(corrected_by_mono),
                "bridge_anchor_quality": "clean_mono_soft_supported" if corrected_by_mono else "stereo_ground_prior" if nearest_source in {"stereo3d", "ground"} else "ground_interpolated",
                "bridge_stale": bool(stale),
                "bridge_delayed_risk": bool(delayed_risk),
                "bridge_reject_reason": "" if point is not None else "no_corrected_bridge_point",
                "bridge_anchor_reject_counts": dict(rejected_reasons),
            }
    return bridge


def choose_ground(
    f: int,
    cam1: Dict[str, Any],
    cam2: Dict[str, Any],
    previous_final: Point,
    config: PipelineConfig,
) -> Tuple[Point, str, str, Point, str]:
    p1 = cam1["observation_field_px"] if cam1["observation_reliable"] else None
    p2 = cam2["observation_field_px"] if cam2["observation_reliable"] else None
    if p1 is not None and p2 is not None:
        d = distance(p1, p2)
        if d is not None and d <= config.air_enter_px:
            return blend(p1, p2, 0.5), "ground_both_agree", "both", blend(p1, p2, 0.5), "cam1+cam2"
        if previous_final is not None:
            d1 = distance(previous_final, p1) or 1e9
            d2 = distance(previous_final, p2) or 1e9
            if d2 < d1:
                return p2, "ground_cam2_only", "cam2", p2, "cam2"
        return p1, "ground_cam1_only", "cam1", p1, "cam1"
    if p1 is not None:
        return p1, "ground_cam1_only", "cam1", p1, "cam1"
    if p2 is not None:
        return p2, "ground_cam2_only", "cam2", p2, "cam2"
    return None, "ground_hidden_no_reliable_evidence", "none", None, "missing"


def choose_air(
    f: int,
    stereo: Dict[str, Any],
    cam1: Dict[str, Any],
    cam2: Dict[str, Any],
    bridge: Dict[str, Any],
    previous_final: Point,
    config: PipelineConfig,
) -> Tuple[Point, str, str, Point, str]:
    stereo_point = stereo["stereo_field_px"] if stereo["stereo_valid"] else None
    cam2_point = cam2["observation_field_px"] if cam2["observation_reliable"] else None
    cam1_point = cam1["observation_field_px"] if cam1["observation_reliable"] else None
    bridge_point = bridge["bridge_field_px"] if bridge["bridge_confidence"] >= 0.35 else None
    if stereo_point is not None:
        return stereo_point, "air_stereo3d_primary", "stereo3d", stereo_point, "stereo3d"
    if cam2_point is not None:
        return cam2_point, "air_cam2_observation_primary", "cam2", cam2_point, "cam2"
    if cam1_point is not None:
        return cam1_point, "air_cam1_observation_primary", "cam1", cam1_point, "cam1"
    if bridge_point is not None:
        return bridge_point, "air_bridge_fallback", "bridge", bridge_point, "bridge"
    return None, "air_hidden_no_reliable_evidence", "none", None, "missing"


def air_phase_for_frame(frame_idx: int, event: Dict[str, Any], stereo_valid: bool, has_observation: bool) -> str:
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    if frame_idx <= start + 4:
        return "takeoff"
    if frame_idx >= end - 6:
        return "landing"
    if stereo_valid:
        return "stereo_visible"
    if has_observation:
        return "stereo_loss_observation"
    return "observation_gap"


def make_air_candidate(
    source_family_name: str,
    point: Point,
    reliable: bool,
    confidence: float,
    reject_reason: str,
    previous_final: Point,
    stereo_point: Point,
    cam1_point: Point,
    cam2_point: Point,
    bridge_point: Point,
) -> Dict[str, Any]:
    return {
        "source_family": source_family_name,
        "point": point,
        "reliable": bool(reliable and point is not None),
        "confidence": float(confidence if reliable and point is not None else 0.0),
        "reject_reason": "" if reliable and point is not None else reject_reason,
        "distance_from_previous_final": distance(previous_final, point),
        "distance_to_bridge": distance(point, bridge_point),
        "distance_to_stereo": distance(point, stereo_point),
        "distance_to_cam2": distance(point, cam2_point),
        "distance_to_cam1": distance(point, cam1_point),
    }


def build_air_evidence_candidates(
    frame_idx: int,
    stereo_row: Dict[str, Any],
    cam1_row: Dict[str, Any],
    cam2_row: Dict[str, Any],
    bridge_row: Dict[str, Any],
    previous_final: Point,
    config: PipelineConfig,
) -> Dict[str, Dict[str, Any]]:
    stereo_point = stereo_row["stereo_field_px"] if stereo_row.get("stereo_valid") else None
    cam2_point = cam2_row["observation_field_px"] if cam2_row.get("observation_reliable") else None
    cam1_point = cam1_row["observation_field_px"] if cam1_row.get("observation_reliable") else None
    cam2_uncertainty = float(cam2_row.get("clean_uncertainty_px") or config.clean_homo_air_measurement_uncertainty_px)
    cam1_uncertainty = float(cam1_row.get("clean_uncertainty_px") or config.clean_homo_air_measurement_uncertainty_px)
    cam2_confidence = max(0.35, min(0.82, 1.0 - cam2_uncertainty / 360.0))
    cam1_confidence = max(0.28, min(0.66, 0.88 - cam1_uncertainty / 360.0))
    bridge_point_raw = bridge_row.get("bridge_field_px")
    bridge_confidence = float(bridge_row.get("bridge_confidence", 0.0))
    bridge_stale = bool(bridge_row.get("bridge_stale", False))
    bridge_delayed_risk = bool(bridge_row.get("bridge_delayed_risk", False))
    bridge_corrected_by_mono = bool(bridge_row.get("bridge_corrected_by_mono", False))
    direct_evidence_available = stereo_point is not None or cam2_point is not None or cam1_point is not None
    direct_observation_available = cam2_point is not None or cam1_point is not None
    bridge_far_from_cam2 = (
        cam2_point is not None
        and bridge_point_raw is not None
        and (distance(bridge_point_raw, cam2_point) or 0.0) > config.bridge_delay_gate_px * 2.0
    )
    bridge_far_from_stereo = (
        stereo_point is not None
        and bridge_point_raw is not None
        and (distance(bridge_point_raw, stereo_point) or 0.0) > config.bridge_delay_gate_px * 2.0
    )
    physical_bridge_primary = (
        config.air_use_physical_bridge_without_stereo
        and stereo_point is None
        and bridge_point_raw is not None
        and bridge_confidence >= float(config.bridge_corrected_confidence_min)
        and not bridge_stale
        and not (bridge_delayed_risk and not bridge_corrected_by_mono)
        and not bridge_far_from_stereo
    )
    bridge_reliable = (
        bridge_point_raw is not None
        and bridge_confidence >= float(config.bridge_corrected_confidence_min)
        and not bridge_stale
        and not (bridge_delayed_risk and not bridge_corrected_by_mono)
        and (physical_bridge_primary or not direct_evidence_available)
        and not bridge_far_from_stereo
    )
    if physical_bridge_primary and direct_observation_available:
        bridge_reject_reason = ""
    elif direct_evidence_available:
        bridge_reject_reason = "bridge_rejected_direct_evidence_available"
    elif bridge_far_from_cam2:
        bridge_reject_reason = "bridge_rejected_far_from_cam2"
    elif bridge_far_from_stereo:
        bridge_reject_reason = "bridge_rejected_far_from_stereo"
    elif bridge_stale:
        bridge_reject_reason = "air_bridge_stale_rejected"
    elif bridge_delayed_risk and not bridge_corrected_by_mono:
        bridge_reject_reason = "air_bridge_delayed_risk_rejected"
    elif bridge_point_raw is None:
        bridge_reject_reason = "bridge_missing"
    elif bridge_confidence < float(config.bridge_corrected_confidence_min):
        bridge_reject_reason = "bridge_low_confidence"
    else:
        bridge_reject_reason = ""

    candidates = {
        "stereo3d": make_air_candidate(
            "stereo3d",
            stereo_point,
            stereo_point is not None,
            1.0,
            stereo_row.get("stereo_reject_reason") or "stereo_missing",
            previous_final,
            stereo_point,
            cam1_point,
            cam2_point,
            bridge_point_raw,
        ),
        "cam2": make_air_candidate(
            "cam2",
            cam2_point,
            cam2_point is not None,
            cam2_confidence,
            cam2_row.get("observation_reject_reason") or "cam2_missing",
            previous_final,
            stereo_point,
            cam1_point,
            cam2_point,
            bridge_point_raw,
        ),
        "cam1": make_air_candidate(
            "cam1",
            cam1_point,
            cam1_point is not None,
            cam1_confidence,
            cam1_row.get("observation_reject_reason") or "cam1_missing",
            previous_final,
            stereo_point,
            cam1_point,
            cam2_point,
            bridge_point_raw,
        ),
        "bridge": make_air_candidate(
            "bridge",
            bridge_point_raw,
            bridge_reliable,
            min(0.72 if physical_bridge_primary else 0.55, float(bridge_row.get("bridge_confidence", 0.0))),
            bridge_reject_reason,
            previous_final,
            stereo_point,
            cam1_point,
            cam2_point,
            bridge_point_raw,
        ),
    }
    candidates["bridge"]["bridge_corrected_by_mono"] = bridge_corrected_by_mono
    candidates["bridge"]["bridge_stale"] = bridge_stale
    candidates["bridge"]["bridge_delayed_risk"] = bridge_delayed_risk
    candidates["bridge"]["bridge_source"] = bridge_row.get("bridge_source", "")
    candidates["cam2"]["clean_uncertainty_px"] = cam2_row.get("clean_uncertainty_px")
    candidates["cam2"]["clean_trajectory_phase"] = cam2_row.get("clean_trajectory_phase")
    candidates["cam2"]["clean_vertex_flag"] = cam2_row.get("clean_vertex_flag")
    candidates["cam1"]["clean_uncertainty_px"] = cam1_row.get("clean_uncertainty_px")
    candidates["cam1"]["clean_trajectory_phase"] = cam1_row.get("clean_trajectory_phase")
    candidates["cam1"]["clean_vertex_flag"] = cam1_row.get("clean_vertex_flag")
    return candidates


def select_adaptive_air_candidate(
    candidates: Dict[str, Dict[str, Any]],
    config: PipelineConfig,
    air_phase: str = "",
    future_stereo_exists: bool = True,
    is_event_tail: bool = False,
    owner_observation_supported: bool = False,
) -> Tuple[str, Dict[str, Any], str]:
    if (
        config.air_use_physical_bridge_without_stereo
        and not candidates["stereo3d"]["reliable"]
        and air_phase in {"stereo_loss_observation", "landing"}
        and not future_stereo_exists
        and is_event_tail
        and owner_observation_supported
    ):
        order = (
            ("cam2", "no_future_stereo_cam2_owner_takeover"),
            ("cam1", "no_future_stereo_cam1_owner_takeover"),
            ("bridge", "bridge_gap_fill_after_owner_observation_missing"),
        )
        for source_name, reason in order:
            candidate = candidates[source_name]
            if candidate["reliable"]:
                return source_name, candidate, reason
    if config.air_use_physical_bridge_without_stereo and not candidates["stereo3d"]["reliable"]:
        order = (
            ("bridge", "physical_bridge_primary_when_no_true_stereo"),
            ("cam2", "stereo_loss_cam2_observation_fallback"),
            ("cam1", "stereo_loss_cam1_observation_fallback"),
        )
    else:
        order = (
            ("stereo3d", "stereo_visible_primary"),
            ("cam2", "stereo_loss_cam2_primary"),
            ("cam1", "stereo_loss_cam1_primary"),
            ("bridge", "bridge_used_because_no_direct_evidence"),
        )
    if not any(name == "stereo3d" for name, _ in order):
        order = (("stereo3d", "stereo_visible_primary"),) + order
    for source_name, reason in order:
        candidate = candidates[source_name]
        if candidate["reliable"]:
            return source_name, candidate, reason
    return "hidden", make_air_candidate("hidden", None, False, 0.0, "no_reliable_air_evidence", None, None, None, None, None), "hide_no_reliable_evidence"


def air_source_label(source_family_name: str) -> str:
    labels = {
        "stereo3d": "air_stereo3d_primary",
        "cam2": "air_cam2_primary",
        "cam1": "air_cam1_primary",
        "bridge": "air_corrected_bridge_primary",
        "interpolation": "air_short_gap_interpolation",
        "hidden": "air_hidden_no_reliable_evidence",
    }
    return labels.get(source_family_name, f"air_{source_family_name}")


def air_transition_label(from_source: str, to_source: str) -> str:
    return f"air_transition_{from_source}_to_{to_source}"


def blend_bridge_and_mono(bridge_point: Point, mono_point: Point, mono_weight: float) -> Point:
    if bridge_point is None or mono_point is None:
        return mono_point if mono_point is not None else bridge_point
    return blend(mono_point, bridge_point, mono_weight)


def is_protected_duration_frame(
    frame_idx: int,
    event: Dict[str, Any],
    source_family_name: str,
    config: PipelineConfig,
) -> bool:
    duration = int(event.get("duration_frames") or (int(event["end_frame"]) - int(event["start_frame"]) + 1))
    if duration < int(config.mono_homo_protected_duration_min_event_frames):
        return False
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    if start <= frame_idx <= end:
        return True
    if source_family_name in {"stereo3d", "cam2", "cam1", "bridge", "interpolation"}:
        return True
    return frame_idx <= start + 8 or frame_idx >= end - 12


def recent_velocity_consistent(
    point: Point,
    recent_final_history: Sequence[Tuple[int, Point, str]],
    max_angle_cos_drop: float = -0.35,
) -> bool:
    if point is None or len(recent_final_history) < 2:
        return True
    prev_frame, prev_point, _ = recent_final_history[-1]
    older_frame, older_point, _ = recent_final_history[-2]
    if prev_point is None or older_point is None or prev_frame == older_frame:
        return True
    v1 = (prev_point[0] - older_point[0], prev_point[1] - older_point[1])
    v2 = (point[0] - prev_point[0], point[1] - prev_point[1])
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return True
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return cos >= max_angle_cos_drop


def score_mono_homography_candidate(
    frame_idx: int,
    source: str,
    point: Point,
    previous_final: Point,
    bridge_point: Point,
    stereo_point: Point,
    observations: Dict[int, Dict[str, Any]],
    frames: range,
    config: PipelineConfig,
    recent_final_history: Sequence[Tuple[int, Point, str]] = (),
    air_phase: str = "",
) -> Dict[str, Any]:
    row = observations.get(frame_idx, {})
    reliable = bool(row.get("observation_reliable") and point is not None)
    backward = count_reliable_source_run(frame_idx, frames.stop - 1, observations, -1)
    forward = count_reliable_source_run(frame_idx, frames.stop - 1, observations, 1)
    stable_run = max(backward, forward)
    total_run = backward + forward - 1 if reliable else 0
    step = distance(previous_final, point)
    bridge_distance = distance(bridge_point, point)
    stereo_distance = distance(stereo_point, point)
    inside_margin = point is not None and -config.air_observation_margin_px <= point[0] <= 1840 + config.air_observation_margin_px and -config.air_observation_margin_px <= point[1] <= 1012 + config.air_observation_margin_px
    isolated_spike = reliable and total_run <= 1
    velocity_ok = recent_velocity_consistent(point, recent_final_history)
    min_run = int(config.mono_homo_midair_min_stable_frames) if air_phase == "observation_gap" else int(config.mono_homo_min_stable_frames)
    confirmed_by_bridge = bridge_distance is not None and bridge_distance <= float(config.mono_homo_bridge_confirm_px)
    corrects_delayed_bridge = bridge_distance is not None and bridge_distance >= float(config.mono_homo_bridge_far_px) and stable_run >= min_run
    reasons: List[str] = []
    if confirmed_by_bridge:
        reasons.append("mono_homo_confirmed_by_bridge")
    if corrects_delayed_bridge:
        reasons.append("mono_homo_corrects_delayed_bridge")
    if not inside_margin:
        reasons.append("mono_homo_rejected_outside_margin")
    if isolated_spike:
        reasons.append("mono_homo_rejected_isolated_spike")
    if step is not None and step > float(config.mono_homo_max_switch_step_px):
        reasons.append("mono_homo_rejected_switch_too_large")
    if not velocity_ok:
        reasons.append("mono_homo_rejected_velocity_inconsistent")

    role = "reject"
    if reliable and inside_margin and not isolated_spike and velocity_ok:
        if corrects_delayed_bridge and (step is None or step <= float(config.mono_homo_max_switch_step_px)):
            role = "primary"
            reasons.append("mono_homo_primary_single_camera")
        elif corrects_delayed_bridge:
            role = "blend"
            reasons.append("mono_homo_blend_with_bridge")
        elif confirmed_by_bridge and stable_run >= int(config.source_selection_min_run_frames):
            role = "helper"
        elif stable_run >= min_run and stereo_distance is None:
            role = "helper"

    return {
        "source": source,
        "point": point,
        "reliable": reliable,
        "stable_run": stable_run,
        "total_run": total_run,
        "distance_to_previous_final": step,
        "distance_to_bridge": bridge_distance,
        "distance_to_stereo": stereo_distance,
        "inside_air_margin": inside_margin,
        "isolated_spike": isolated_spike,
        "velocity_consistent": velocity_ok,
        "confirmed_by_bridge": confirmed_by_bridge,
        "corrects_delayed_bridge": corrects_delayed_bridge,
        "recommended_role": role,
        "reasons": reasons,
    }


def choose_bridge_confirmed_mono_candidate(
    frame_idx: int,
    end_frame: int,
    candidates: Dict[str, Dict[str, Any]],
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    previous_final: Point,
    recent_final_history: Sequence[Tuple[int, Point, str]],
    config: PipelineConfig,
    air_phase: str = "",
    protected_duration: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]], str]:
    bridge_candidate = candidates.get("bridge", {})
    bridge_point = bridge_candidate.get("point")
    if bridge_point is None or candidates.get("stereo3d", {}).get("reliable"):
        return "keep_bridge", None, "mono_homo_not_needed"
    if bridge_candidate.get("reliable") and bridge_candidate.get("bridge_corrected_by_mono") and not bridge_candidate.get("bridge_delayed_risk"):
        return "keep_bridge", bridge_candidate, "air_bridge_corrected_by_mono|corrected_bridge_primary"

    scored: List[Tuple[float, str, Dict[str, Any]]] = []
    frame_range = range(0, end_frame + 1)
    for source, observations in (("cam2", cam2_observations), ("cam1", cam1_observations)):
        candidate = candidates.get(source, {})
        score = score_mono_homography_candidate(
            frame_idx,
            source,
            candidate.get("point"),
            previous_final,
            bridge_point,
            candidates.get("stereo3d", {}).get("point"),
            observations,
            frame_range,
            config,
            recent_final_history,
            air_phase,
        )
        candidate["mono_homography_quality"] = score
        if score["recommended_role"] in {"primary", "blend", "helper"}:
            continuity = score["distance_to_previous_final"]
            continuity_score = continuity if continuity is not None else 0.0
            scored.append((continuity_score, source, candidate))

    if not scored:
        if protected_duration and config.protected_duration_no_hide:
            return "keep_bridge", bridge_candidate, "protected_duration_no_hide|reject_mono_keep_bridge"
        return "reject_mono_keep_bridge", bridge_candidate, "reject_mono_keep_bridge"

    _, source, candidate = min(scored, key=lambda item: item[0])
    quality = candidate.get("mono_homography_quality", {})
    reasons = list(quality.get("reasons", []))
    bridge_distance = quality.get("distance_to_bridge")
    step = quality.get("distance_to_previous_final")
    stable_run = int(quality.get("stable_run") or 0)
    min_run = int(config.mono_homo_midair_min_stable_frames) if air_phase == "observation_gap" else int(config.mono_homo_min_stable_frames)
    if stable_run < min_run:
        return "keep_bridge", bridge_candidate, "mono_homo_rejected_isolated_spike|reject_mono_keep_bridge"
    if bridge_distance is None or bridge_distance < float(config.mono_homo_blend_min_distance_px):
        return "keep_bridge", bridge_candidate, "bridge_retained_mono_not_far_enough"
    if step is not None and step > float(config.transition_medium_jump_px) and protected_duration:
        if bridge_distance >= float(config.mono_homo_blend_min_distance_px):
            mono_weight = 0.25 if stable_run < min_run + 2 else 0.4
            blended_point = blend_bridge_and_mono(bridge_point, candidate.get("point"), mono_weight)
            blended = dict(candidate)
            blended["point"] = blended_point
            blended["distance_from_previous_final"] = distance(previous_final, blended_point)
            blended["confidence"] = min(0.78, float(candidate.get("confidence", 0.0)) + 0.02)
            reasons.append("mono_homo_blend_with_bridge")
            return f"blend_bridge_{source}", blended, "|".join(reasons)
    if step is not None and step > float(config.mono_homo_max_switch_step_px):
        return "keep_bridge", bridge_candidate, "mono_homo_rejected_switch_too_large|reject_mono_keep_bridge"
    if bridge_distance >= float(config.mono_homo_bridge_far_px) and stable_run >= min_run:
        return f"override_bridge_with_{source}", candidate, "|".join(reasons + [f"bridge_overridden_by_stable_{source}"])
    if protected_duration and bridge_distance >= float(config.mono_homo_blend_min_distance_px):
        mono_weight = 0.45 if stable_run >= min_run + 2 else 0.3
        blended_point = blend_bridge_and_mono(bridge_point, candidate.get("point"), mono_weight)
        blended = dict(candidate)
        blended["point"] = blended_point
        blended["distance_from_previous_final"] = distance(previous_final, blended_point)
        blended["confidence"] = min(0.76, float(candidate.get("confidence", 0.0)) + 0.01)
        reasons.append("protected_duration_prefer_blend_over_hide")
        reasons.append("mono_homo_blend_with_bridge")
        return f"blend_bridge_{source}", blended, "|".join(reasons)
    return "keep_bridge", bridge_candidate, "bridge_retained_mono_helper_only"


def future_stereo_exists_in_event(
    frame_idx: int,
    end_frame: int,
    stereo_records: Dict[int, Dict[str, Any]],
    max_lookahead_frames: Optional[int] = None,
) -> bool:
    lookahead_end = int(end_frame)
    if max_lookahead_frames is not None:
        lookahead_end = min(lookahead_end, int(frame_idx) + int(max_lookahead_frames))
    return any(bool(stereo_records[next_frame].get("stereo_valid")) for next_frame in range(frame_idx + 1, lookahead_end + 1))


def find_future_stereo_anchor(
    frame_idx: int,
    end_frame: int,
    stereo_records: Dict[int, Dict[str, Any]],
    max_gap_frames: int,
) -> Tuple[Optional[int], Point]:
    max_frame = min(int(end_frame), int(frame_idx) + int(max_gap_frames))
    for next_frame in range(int(frame_idx) + 1, max_frame + 1):
        if stereo_records[next_frame].get("stereo_valid") and stereo_records[next_frame].get("stereo_field_px") is not None:
            return next_frame, stereo_records[next_frame]["stereo_field_px"]
    return None, None


def is_air_event_tail(frame_idx: int, end_frame: int, config: PipelineConfig) -> bool:
    return int(frame_idx) >= int(end_frame) - int(config.air_tail_observation_takeover_frames)


def reliable_observation_point_for_frame(
    frame_idx: int,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
) -> Tuple[Point, str]:
    cam2_point = cam2_observations[frame_idx].get("observation_field_px") if cam2_observations[frame_idx].get("observation_reliable") else None
    cam1_point = cam1_observations[frame_idx].get("observation_field_px") if cam1_observations[frame_idx].get("observation_reliable") else None
    if cam2_point is not None:
        return cam2_point, "cam2"
    if cam1_point is not None:
        return cam1_point, "cam1"
    return None, ""


def find_future_observation_anchor(
    frame_idx: int,
    end_frame: int,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> Tuple[Optional[int], Point, str]:
    max_frame = min(end_frame, frame_idx + int(config.air_tail_observation_gap_fill_frames))
    for next_frame in range(frame_idx + 1, max_frame + 1):
        point, source = reliable_observation_point_for_frame(next_frame, cam1_observations, cam2_observations)
        if point is not None:
            return next_frame, point, source
    return None, None, ""


def find_future_landing_observation_anchor(
    frame_idx: int,
    end_frame: int,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    landing_point: Point,
    config: PipelineConfig,
) -> Tuple[Optional[int], Point, str]:
    max_frame = min(end_frame, frame_idx + int(config.air_tail_observation_gap_fill_frames))
    for next_frame in range(frame_idx + 1, max_frame + 1):
        point, source = reliable_observation_point_for_frame(next_frame, cam1_observations, cam2_observations)
        if point is not None and is_near_landing_anchor(point, landing_point, config):
            return next_frame, point, source
    return None, None, ""


def count_reliable_observation_run(
    frame_idx: int,
    end_frame: int,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    direction: int,
    preferred_source: str = "cam2",
) -> int:
    count = 0
    step = 1 if direction >= 0 else -1
    stop = end_frame + 1 if step > 0 else -1
    frame = int(frame_idx)
    while frame != stop:
        point, source = reliable_observation_point_for_frame(frame, cam1_observations, cam2_observations)
        if point is None or (preferred_source and source != preferred_source):
            break
        count += 1
        frame += step
    return count


def count_reliable_source_run(
    frame_idx: int,
    end_frame: int,
    observations: Dict[int, Dict[str, Any]],
    direction: int,
) -> int:
    count = 0
    step = 1 if direction >= 0 else -1
    stop = end_frame + 1 if step > 0 else -1
    frame = int(frame_idx)
    while frame != stop:
        row = observations.get(frame)
        if not row or not row.get("observation_reliable") or row.get("observation_field_px") is None:
            break
        count += 1
        frame += step
    return count


def stable_observation_run(
    frame_idx: int,
    end_frame: int,
    source: str,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> int:
    observations = cam2_observations if source == "cam2" else cam1_observations
    backward = count_reliable_source_run(frame_idx, end_frame, observations, -1)
    forward = count_reliable_source_run(frame_idx, end_frame, observations, 1)
    return max(backward, forward)


def has_stable_owner_observation(
    frame_idx: int,
    end_frame: int,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> bool:
    point, source = reliable_observation_point_for_frame(frame_idx, cam1_observations, cam2_observations)
    if point is None or source != "cam2":
        return False
    backward = count_reliable_observation_run(frame_idx, end_frame, cam1_observations, cam2_observations, -1, source)
    forward = count_reliable_observation_run(frame_idx, end_frame, cam1_observations, cam2_observations, 1, source)
    return max(backward, forward) >= int(config.air_owner_observation_min_run_frames)


def choose_stable_direct_observation(
    frame_idx: int,
    end_frame: int,
    candidates: Dict[str, Dict[str, Any]],
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    previous_final: Point,
    config: PipelineConfig,
) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    stable: List[Tuple[float, str, Dict[str, Any], str]] = []
    for source in ("cam2", "cam1"):
        candidate = candidates[source]
        point = candidate.get("point")
        if not candidate.get("reliable") or point is None:
            continue
        run = stable_observation_run(frame_idx, end_frame, source, cam1_observations, cam2_observations, config)
        if run < int(config.bridge_override_min_stable_frames):
            stable.append((1e9, source, candidate, "bridge_retained_observation_spike"))
            continue
        step = distance(previous_final, point)
        if step is not None and step > float(config.bridge_override_max_switch_step_px):
            stable.append((1e9, source, candidate, "bridge_retained_switch_too_large"))
            continue
        bridge_distance = candidate.get("distance_to_bridge")
        if bridge_distance is None or float(bridge_distance) < float(config.bridge_override_distance_px):
            stable.append((1e9, source, candidate, "bridge_retained_no_stable_observation"))
            continue
        continuity = step if step is not None else 0.0
        stable.append((continuity, source, candidate, f"bridge_overridden_by_stable_{source}"))
    winners = [entry for entry in stable if entry[0] < 1e9]
    if winners:
        _, source, candidate, reason = min(winners, key=lambda item: item[0])
        return source, candidate, reason
    rejected = next((entry[3] for entry in stable), "bridge_retained_no_stable_observation")
    return None, None, rejected


def should_retain_previous_air_source(
    frame_idx: int,
    end_frame: int,
    selected_family: str,
    selected_candidate: Dict[str, Any],
    selected_reason: str,
    previous_source_family: Optional[str],
    previous_switch_frame: Optional[int],
    candidates: Dict[str, Dict[str, Any]],
    config: PipelineConfig,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    if previous_source_family in (None, "ground", "hidden") or selected_family == previous_source_family:
        return False, None, ""
    if selected_family == "stereo3d":
        return False, None, "source_smoothing_allowed_stereo"
    if str(selected_reason).startswith("bridge_overridden_by_stable_") or "mono_homo_primary_single_camera" in str(selected_reason):
        return False, None, "source_smoothing_allowed_confirmed_mono"
    if "mono_homo_blend_with_bridge" in str(selected_reason):
        return False, None, "source_smoothing_blended_transition"
    if (
        previous_source_family == "bridge"
        and selected_family in {"cam2", "cam1"}
        and selected_candidate.get("distance_to_bridge") is not None
        and float(selected_candidate.get("distance_to_bridge") or 0.0) > float(config.bridge_override_distance_px)
    ):
        return False, None, "source_switch_allowed_better_stable_candidate"
    previous_candidate = candidates.get(previous_source_family)
    if not previous_candidate or not previous_candidate.get("reliable") or previous_candidate.get("point") is None:
        return False, None, "source_switch_allowed_current_invalid"
    previous_step = previous_candidate.get("distance_from_previous_final")
    if previous_step is not None and float(previous_step) > float(config.source_switch_max_step_px):
        return False, None, "source_switch_allowed_current_invalid"
    if previous_switch_frame is not None and frame_idx - int(previous_switch_frame) <= int(config.source_switch_cooldown_frames):
        return True, previous_candidate, "source_switch_blocked_cooldown"
    if previous_switch_frame is not None and frame_idx - int(previous_switch_frame) <= int(config.source_selection_cooldown_frames):
        return True, previous_candidate, "source_smoothing_blocked_jitter_switch"
    selected_step = selected_candidate.get("distance_from_previous_final")
    if selected_step is not None and selected_step > float(config.source_switch_max_step_px):
        return True, previous_candidate, "source_switch_blocked_by_hysteresis"
    if selected_step is not None and previous_step is not None:
        if float(selected_step) > float(previous_step) + float(config.source_switch_margin_px):
            return True, previous_candidate, "owner_retained_previous_source"
        if float(selected_step) > float(previous_step) + float(config.source_selection_jitter_px):
            return True, previous_candidate, "source_smoothing_retained_previous"
    return False, None, "source_switch_allowed_better_stable_candidate"



def is_near_landing_anchor(point: Point, landing_point: Point, config: PipelineConfig) -> bool:
    if point is None or landing_point is None:
        return False
    d = distance(point, landing_point)
    return d is not None and d <= float(config.air_landing_observation_gate_px)


def should_use_tail_observation_model(
    frame_idx: int,
    end_frame: int,
    stereo_records: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> bool:
    return (
        config.air_use_physical_bridge_without_stereo
        and is_air_event_tail(frame_idx, end_frame, config)
        and not future_stereo_exists_in_event(frame_idx, end_frame, stereo_records)
    )


def should_use_owner_observation_model(
    frame_idx: int,
    end_frame: int,
    stereo_records: Dict[int, Dict[str, Any]],
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    landing_point: Point,
    config: PipelineConfig,
) -> bool:
    point, _ = reliable_observation_point_for_frame(frame_idx, cam1_observations, cam2_observations)
    return (
        config.air_use_physical_bridge_without_stereo
        and not future_stereo_exists_in_event(frame_idx, end_frame, stereo_records)
        and has_stable_owner_observation(frame_idx, end_frame, cam1_observations, cam2_observations, config)
        and is_near_landing_anchor(point, landing_point, config)
    )


def resolve_tail_observation_gap_candidate(
    frame_idx: int,
    end_frame: int,
    selected_family: str,
    candidates: Dict[str, Dict[str, Any]],
    last_direct_observation_point: Point,
    last_direct_observation_frame: Optional[int],
    previous_final: Point,
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    stereo_records: Dict[int, Dict[str, Any]],
    landing_point: Point,
    config: PipelineConfig,
) -> Tuple[str, Optional[Dict[str, Any]], str]:
    if (
        not config.air_use_physical_bridge_without_stereo
        or future_stereo_exists_in_event(frame_idx, end_frame, stereo_records)
        or selected_family != "bridge"
    ):
        return selected_family, None, ""

    # Do not let future-anchor interpolation override good same-frame
    # observation evidence. This prevents a single far future anchor from
    # pulling the air track away and then snapping back on the next frame.
    for direct_family in ("cam2", "cam1"):
        direct_candidate = candidates[direct_family]
        if direct_candidate.get("reliable") and direct_candidate.get("point") is not None:
            return selected_family, None, ""

    future_frame, future_point, future_source = find_future_landing_observation_anchor(
        frame_idx,
        end_frame,
        cam1_observations,
        cam2_observations,
        landing_point,
        config,
    )
    if future_point is None or future_frame is None:
        return selected_family, None, ""

    bridge_point = candidates["bridge"]["point"]
    if (
        last_direct_observation_point is not None
        and last_direct_observation_frame is not None
        and frame_idx - last_direct_observation_frame <= config.air_tail_observation_gap_fill_frames
        and is_near_landing_anchor(last_direct_observation_point, landing_point, config)
    ):
        anchor_point = last_direct_observation_point
        anchor_frame = int(last_direct_observation_frame)
    elif bridge_point is not None and is_near_landing_anchor(bridge_point, landing_point, config):
        anchor_point = bridge_point
        anchor_frame = int(future_frame) - int(config.air_landing_preblend_frames)
    else:
        return selected_family, None, ""

    if frame_idx < anchor_frame:
        return selected_family, None, ""
    span = max(1, int(future_frame) - int(anchor_frame))
    alpha = max(0.0, min(1.0, (float(frame_idx) - float(anchor_frame)) / float(span)))
    interpolated_point = blend(future_point, anchor_point, alpha)
    if not is_near_landing_anchor(interpolated_point, landing_point, config):
        return selected_family, None, ""
    candidate = make_air_candidate(
        "interpolation",
        interpolated_point,
        True,
        0.74,
        "",
        previous_final,
        candidates["stereo3d"]["point"],
        candidates["cam1"]["point"],
        candidates["cam2"]["point"],
        candidates["bridge"]["point"],
    )
    reason = f"owner_observation_gap_interpolation_between_reliable_observations:{future_source}"
    return "interpolation", candidate, reason


def resolve_air_event_adaptively(
    event: Dict[str, Any],
    frames: range,
    stereo_records: Dict[int, Dict[str, Any]],
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    bridge_records: Dict[int, Dict[str, Any]],
    previous_ground_point: Point,
    next_ground_point: Point,
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    landing_point = next_ground_point
    start = max(int(event["start_frame"]), frames.start)
    end = min(int(event["end_frame"]), frames.stop - 1)
    previous_final = previous_ground_point
    previous_source_family: Optional[str] = "ground" if previous_ground_point is not None else None
    transition_blend_state: Optional[Dict[str, Any]] = None
    last_visible_frame: Optional[int] = None
    last_direct_observation_point: Point = None
    last_direct_observation_frame: Optional[int] = None
    last_stereo_frame: Optional[int] = None
    last_stereo_point: Point = None
    previous_switch_frame: Optional[int] = None
    recent_final_history: List[Tuple[int, Point, str]] = []
    resolved: Dict[int, Dict[str, Any]] = {}

    for frame_idx in range(start, end + 1):
        policy_diagnostics: List[str] = []
        candidates = build_air_evidence_candidates(
            frame_idx,
            stereo_records[frame_idx],
            cam1_observations[frame_idx],
            cam2_observations[frame_idx],
            bridge_records[frame_idx],
            previous_final,
            config,
        )
        has_observation = bool(candidates["cam2"]["reliable"] or candidates["cam1"]["reliable"])
        air_phase = air_phase_for_frame(frame_idx, event, bool(candidates["stereo3d"]["reliable"]), has_observation)
        if candidates["stereo3d"]["reliable"]:
            last_stereo_frame = frame_idx
            last_stereo_point = candidates["stereo3d"]["point"]
        future_stereo_exists = future_stereo_exists_in_event(
            frame_idx,
            end,
            stereo_records,
            config.air_tail_observation_gap_fill_frames,
        )
        is_event_tail = is_air_event_tail(frame_idx, end, config)
        owner_observation_supported = should_use_owner_observation_model(
            frame_idx,
            end,
            stereo_records,
            cam1_observations,
            cam2_observations,
            landing_point,
            config,
        )
        selected_family, selected_candidate, selected_reason = select_adaptive_air_candidate(
            candidates,
            config,
            air_phase,
            future_stereo_exists,
            is_event_tail,
            owner_observation_supported,
        )
        if selected_family in {"cam1", "cam2"}:
            selected_reason = f"cleaned_{selected_family}_homography_measurement|" + str(selected_reason)
            policy_diagnostics.append(f"cleaned_{selected_family}_homography_used")
        protected_duration = is_protected_duration_frame(frame_idx, event, selected_family, config)
        if protected_duration:
            policy_diagnostics.append("protected_duration_keep_visible")
            if config.protected_duration_no_hide:
                policy_diagnostics.append("protected_duration_no_hide")
        near_future_stereo_exists = future_stereo_exists_in_event(
            frame_idx,
            end,
            stereo_records,
            int(config.stereo_short_dropout_frames),
        )
        long_air_event_for_override = (end - start + 1) >= int(config.air_hide_unanchored_bridge_min_event_frames)
        if selected_family == "bridge" and not near_future_stereo_exists and air_phase in {"stereo_loss_observation", "landing", "takeoff", "observation_gap"}:
            mono_decision, mono_candidate, mono_reason = choose_bridge_confirmed_mono_candidate(
                frame_idx,
                end,
                candidates,
                cam1_observations,
                cam2_observations,
                previous_final,
                recent_final_history,
                config,
                air_phase,
                protected_duration,
            )
            if mono_reason:
                policy_diagnostics.extend([part for part in mono_reason.split("|") if part])
            if mono_candidate is not None and mono_decision.startswith("override_bridge_with_"):
                selected_family = str(mono_candidate.get("source_family", mono_decision.rsplit("_", 1)[-1]))
                selected_candidate = mono_candidate
                selected_reason = mono_reason
            elif mono_candidate is not None and mono_decision.startswith("blend_bridge_"):
                blend_source = mono_decision.rsplit("_", 1)[-1]
                selected_family = blend_source
                selected_candidate = mono_candidate
                selected_candidate["source_label_override"] = f"air_bridge_{blend_source}_confirmed_blend"
                selected_reason = mono_reason
            elif mono_decision == "reject_mono_keep_bridge" and not protected_duration:
                policy_diagnostics.append("hide_no_confirmed_evidence")
        if selected_family == "bridge" and not protected_duration and long_air_event_for_override and (is_event_tail or air_phase == "landing") and not near_future_stereo_exists:
            override_family, override_candidate, override_reason = choose_stable_direct_observation(
                frame_idx,
                end,
                candidates,
                cam1_observations,
                cam2_observations,
                previous_final,
                config,
            )
            policy_diagnostics.append(override_reason)
            if override_family is not None and override_candidate is not None:
                selected_family = override_family
                selected_candidate = override_candidate
                selected_reason = override_reason
                selected_candidate["source_label_override"] = f"air_bridge_{override_family}_override"
        if (
            not candidates["stereo3d"]["reliable"]
            and last_stereo_frame is not None
            and last_stereo_point is not None
            and frame_idx - int(last_stereo_frame) <= int(config.stereo_short_dropout_frames)
        ):
            future_stereo_frame, future_stereo_point = find_future_stereo_anchor(
                frame_idx,
                end,
                stereo_records,
                int(config.stereo_short_dropout_frames),
            )
            if future_stereo_frame is not None and future_stereo_point is not None:
                span = max(1, int(future_stereo_frame) - int(last_stereo_frame))
                alpha = max(0.0, min(1.0, (float(frame_idx) - float(last_stereo_frame)) / float(span)))
                stereo_gap_point = blend(future_stereo_point, last_stereo_point, alpha)
                selected_family = "stereo3d"
                selected_candidate = make_air_candidate(
                    "stereo3d",
                    stereo_gap_point,
                    True,
                    0.92,
                    "",
                    previous_final,
                    candidates["stereo3d"]["point"],
                    candidates["cam1"]["point"],
                    candidates["cam2"]["point"],
                    candidates["bridge"]["point"],
                )
                selected_reason = "short_stereo_dropout_interpolation"
        gap_family, gap_candidate, gap_reason = resolve_tail_observation_gap_candidate(
            frame_idx,
            end,
            selected_family,
            candidates,
            last_direct_observation_point,
            last_direct_observation_frame,
            previous_final,
            cam1_observations,
            cam2_observations,
            stereo_records,
            landing_point,
            config,
        )
        if gap_candidate is not None:
            selected_family = gap_family
            selected_candidate = gap_candidate
            selected_reason = gap_reason
        retain_previous, retained_candidate, retain_reason = should_retain_previous_air_source(
            frame_idx,
            end,
            selected_family,
            selected_candidate,
            selected_reason,
            previous_source_family,
            previous_switch_frame,
            candidates,
            config,
        )
        if retain_reason:
            policy_diagnostics.append(retain_reason)
        if retain_previous and retained_candidate is not None:
            selected_family = str(previous_source_family)
            selected_candidate = retained_candidate
            selected_reason = retain_reason
        final_point = selected_candidate["point"]
        source_label = str(selected_candidate.get("source_label_override") or air_source_label(selected_family))
        observation_point = final_point
        observation_source = selected_family
        long_air_event = (end - start + 1) >= int(config.air_hide_unanchored_bridge_min_event_frames)
        if selected_family == "bridge" and config.air_hide_unanchored_bridge and long_air_event and last_stereo_frame is not None:
            recent_stereo_bridge = last_stereo_frame is not None and frame_idx - int(last_stereo_frame) <= int(config.air_bridge_keep_after_stereo_frames)
            if not recent_stereo_bridge:
                selected_family = "hidden"
                selected_candidate = make_air_candidate(
                    "hidden",
                    None,
                    False,
                    0.0,
                    "hidden_unanchored_bridge_preferred_over_delay",
                    previous_final,
                    candidates["stereo3d"]["point"],
                    candidates["cam1"]["point"],
                    candidates["cam2"]["point"],
                    candidates["bridge"]["point"],
                )
                final_point = None
                source_label = air_source_label("hidden")
                observation_point = None
                observation_source = "hidden_unanchored_bridge"
                selected_reason = "hidden_unanchored_bridge_preferred_over_delay"
        if final_point is None and protected_duration and config.protected_duration_no_hide and candidates["bridge"].get("point") is not None:
            selected_family = "bridge"
            selected_candidate = candidates["bridge"]
            final_point = selected_candidate["point"]
            source_label = air_source_label("bridge")
            observation_point = final_point
            observation_source = "bridge"
            selected_reason = "protected_duration_no_hide|protected_duration_keep_visible"
            policy_diagnostics.append("protected_duration_no_hide")

        if final_point is None and previous_final is not None and last_visible_frame is not None:
            if frame_idx - last_visible_frame <= config.short_gap_frames:
                later = None
                later_source = ""
                for next_frame in range(frame_idx + 1, min(end + 1, frame_idx + config.short_gap_frames + 2)):
                    future_candidates = build_air_evidence_candidates(
                        next_frame,
                        stereo_records[next_frame],
                        cam1_observations[next_frame],
                        cam2_observations[next_frame],
                        bridge_records[next_frame],
                        previous_final,
                        config,
                    )
                    future_has_observation = bool(future_candidates["cam2"]["reliable"] or future_candidates["cam1"]["reliable"])
                    future_phase = air_phase_for_frame(next_frame, event, bool(future_candidates["stereo3d"]["reliable"]), future_has_observation)
                    future_future_stereo_exists = future_stereo_exists_in_event(
                        next_frame,
                        end,
                        stereo_records,
                        config.air_tail_observation_gap_fill_frames,
                    )
                    future_is_event_tail = is_air_event_tail(next_frame, end, config)
                    future_owner_observation_supported = should_use_owner_observation_model(
                        next_frame,
                        end,
                        stereo_records,
                        cam1_observations,
                        cam2_observations,
                        landing_point,
                        config,
                    )
                    future_family, future_candidate, _ = select_adaptive_air_candidate(
                        future_candidates,
                        config,
                        future_phase,
                        future_future_stereo_exists,
                        future_is_event_tail,
                        future_owner_observation_supported,
                    )
                    if future_family in {"stereo3d", "cam2", "cam1"} and future_candidate["point"] is not None:
                        later = future_candidate["point"]
                        later_source = future_family
                        break
                if later is not None:
                    alpha = 1.0 / float((frame_idx - last_visible_frame) + 1)
                    final_point = blend(previous_final, later, 1.0 - alpha)
                    selected_family = "interpolation"
                    source_label = air_source_label("interpolation")
                    observation_point = final_point
                    observation_source = f"short_gap_to_{later_source}"
                    selected_reason = "short_gap_interpolation_between_direct_evidence"

        transition_blend_applied = False
        transition_from_source = ""
        transition_blend_frames_remaining = 0
        selected_candidate_point = final_point
        selected_candidate_source = source_label
        if final_point is None:
            transition_blend_state = None
        elif previous_source_family is not None and previous_source_family != "hidden" and selected_family != previous_source_family:
            source_jump = distance(previous_final, final_point)
            if (
                previous_final is not None
                and source_jump is not None
                and source_jump > min(config.transition_blend_trigger_px, config.transition_medium_jump_px)
                and selected_family in {"stereo3d", "cam2", "cam1", "bridge", "interpolation"}
            ):
                blend_duration = (
                    min(int(config.transition_frames), int(config.air_landing_observation_blend_frames))
                    if "landing_takeover" in selected_reason
                    else min(int(config.transition_frames), int(config.transition_guard_max_blend_frames))
                    if source_jump < config.transition_blend_trigger_px
                    else int(config.transition_frames)
                )
                transition_blend_state = {
                    "start_frame": int(frame_idx),
                    "from_point": previous_final,
                    "from_source": previous_source_family,
                    "target_source": selected_family,
                    "duration": max(1, blend_duration),
                }
                if source_jump < config.transition_blend_trigger_px:
                    policy_diagnostics.append("transition_guard_blended_medium_jump")
            else:
                transition_blend_state = None
        elif transition_blend_state is not None and transition_blend_state.get("target_source") != selected_family:
            transition_blend_state = None

        if transition_blend_state is not None and final_point is not None and transition_blend_state.get("target_source") == selected_family:
            age = int(frame_idx) - int(transition_blend_state["start_frame"]) + 1
            duration = max(1, int(transition_blend_state["duration"]))
            if age <= duration:
                alpha = float(age) / float(duration)
                final_point = blend(final_point, transition_blend_state["from_point"], alpha)
                transition_blend_applied = True
                transition_from_source = str(transition_blend_state["from_source"])
                transition_blend_frames_remaining = max(0, duration - age)
                source_label = air_transition_label(transition_from_source, selected_family)
            else:
                transition_blend_state = None

        if (
            protected_duration
            and final_point is not None
            and previous_final is not None
            and selected_family != "stereo3d"
        ):
            protected_step = distance(previous_final, final_point)
            if protected_step is not None and protected_step > float(config.protected_air_nonstereo_max_step_px):
                final_point = clamp_step(previous_final, final_point, float(config.protected_air_nonstereo_max_step_px))
                policy_diagnostics.append("protected_duration_smoothed_nonstereo_step")
                if selected_candidate_point is not None:
                    selected_candidate_point = final_point

        if air_phase == "landing" and selected_family == "bridge":
            selected_reason = selected_reason + "|landing_bridge_gap_fill"
        if policy_diagnostics:
            selected_reason = selected_reason + "|" + "|".join(sorted(set(policy_diagnostics)))

        resolved[frame_idx] = {
            "final_point": final_point,
            "source": source_label,
            "owner": selected_family if selected_family != "hidden" else "none",
            "observation_point": observation_point,
            "observation_source": observation_source,
            "selected_candidate_point": selected_candidate_point,
            "selected_candidate_source": selected_candidate_source,
            "transition_blend_applied": bool(transition_blend_applied),
            "transition_from_source": transition_from_source,
            "transition_blend_frames_remaining": int(transition_blend_frames_remaining),
            "air_phase": air_phase,
            "candidate_confidence": round(float(selected_candidate.get("confidence", 0.0)), 3),
            "selected_reason": selected_reason,
            "candidate_rejection_reasons": {
                name: candidate.get("reject_reason", "")
                for name, candidate in candidates.items()
                if not candidate.get("reliable")
            },
            "bridge_reliable": bool(candidates["bridge"]["reliable"]),
            "bridge_policy_reason": selected_reason if selected_family == "bridge" else candidates["bridge"].get("reject_reason", ""),
            "policy_diagnostics": sorted(set(policy_diagnostics)),
        }
        if final_point is not None:
            previous_final = final_point
            last_visible_frame = frame_idx
            recent_final_history.append((frame_idx, final_point, selected_family))
            recent_final_history = recent_final_history[-8:]
            if selected_family in {"stereo3d", "cam2", "cam1"}:
                last_direct_observation_point = final_point
                last_direct_observation_frame = frame_idx
        if previous_source_family is not None and selected_family != previous_source_family:
            previous_switch_frame = frame_idx
        previous_source_family = selected_family
    return resolved


def next_ground_point_after_event(
    event: Dict[str, Any],
    frames: range,
    cam1_obs: Dict[int, Dict[str, Any]],
    cam2_obs: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> Point:
    for frame_idx in range(int(event["end_frame"]) + 1, min(frames.stop, int(event["end_frame"]) + 20)):
        point, _, _, _, _ = choose_ground(frame_idx, cam1_obs[frame_idx], cam2_obs[frame_idx], None, config)
        if point is not None:
            return point
    return None


def final_fusion(
    frames: range,
    states: Dict[int, str],
    event_by_frame: Dict[int, Optional[int]],
    cam1_fields: Dict[int, Dict[str, Any]],
    cam2_fields: Dict[int, Dict[str, Any]],
    cam1_obs: Dict[int, Dict[str, Any]],
    cam2_obs: Dict[int, Dict[str, Any]],
    stereo: Dict[int, Dict[str, Any]],
    bridge: Dict[int, Dict[str, Any]],
    court_hw: Tuple[int, int],
    config: PipelineConfig,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    previous_final: Point = None
    previous_visible_frame: Optional[int] = None
    previous_owner: Optional[str] = None
    previous_source: Optional[str] = None
    previous_source_switch_frame: Optional[int] = None
    events_by_id = {int(eid): {"event_id": int(eid), "start_frame": None, "end_frame": None, "duration_frames": 0} for eid in set(v for v in event_by_frame.values() if v is not None)}
    for frame_idx, event_id in event_by_frame.items():
        if event_id is None or frame_idx not in frames:
            continue
        event = events_by_id[int(event_id)]
        event["start_frame"] = frame_idx if event["start_frame"] is None else min(int(event["start_frame"]), int(frame_idx))
        event["end_frame"] = frame_idx if event["end_frame"] is None else max(int(event["end_frame"]), int(frame_idx))
        event["duration_frames"] += 1
    air_event_results: Dict[int, Dict[str, Any]] = {}
    processed_air_events: set[int] = set()

    for f in frames:
        transition_blend_applied = False
        transition_from_source = ""
        transition_blend_frames_remaining = 0
        selected_candidate_point: Point = None
        selected_candidate_source = ""
        policy_diagnostics: List[str] = []
        if states[f] == "ground":
            final_point, source, owner, obs_point, obs_source = choose_ground(f, cam1_obs[f], cam2_obs[f], previous_final, config)
            if (
                final_point is None
                and previous_final is not None
                and previous_owner in {"cam1", "cam2", "both"}
                and f + 1 in cam1_obs
            ):
                preferred_owner = "cam1" if previous_owner == "both" else str(previous_owner)
                next_obs = cam1_obs[f + 1] if preferred_owner == "cam1" else cam2_obs[f + 1]
                next_point = next_obs.get("observation_field_px") if next_obs.get("observation_reliable") else None
                if next_point is not None and (distance(previous_final, next_point) or 1e9) <= config.max_ground_step_px * 1.6:
                    final_point = blend(next_point, previous_final, 0.5)
                    source = f"ground_{preferred_owner}_only"
                    owner = preferred_owner
                    obs_point = final_point
                    obs_source = f"single_frame_fill_{preferred_owner}"
                    policy_diagnostics.append("ground_single_frame_hidden_filled")
            if (
                final_point is not None
                and previous_final is not None
                and previous_owner in {"cam1", "cam2"}
                and owner != previous_owner
            ):
                prev_obs = cam1_obs[f] if previous_owner == "cam1" else cam2_obs[f]
                prev_point = prev_obs.get("observation_field_px") if prev_obs.get("observation_reliable") else None
                current_step = distance(previous_final, final_point)
                previous_step = distance(previous_final, prev_point)
                in_cooldown = previous_source_switch_frame is not None and f - int(previous_source_switch_frame) <= int(config.source_switch_cooldown_frames)
                new_owner_obs = cam1_obs if owner == "cam1" else cam2_obs if owner == "cam2" else None
                new_owner_run = count_reliable_source_run(f, frames.stop - 1, new_owner_obs, 1) if new_owner_obs is not None else int(config.ground_owner_hysteresis_frames)
                if (
                    prev_point is not None
                    and previous_step is not None
                    and current_step is not None
                    and (
                        in_cooldown
                        or new_owner_run < int(config.ground_owner_hysteresis_frames)
                        or current_step > previous_step + float(config.source_switch_margin_px)
                        or current_step > float(config.source_switch_max_step_px)
                    )
                ):
                    final_point = prev_point
                    source = f"ground_{previous_owner}_only"
                    owner = str(previous_owner)
                    obs_point = prev_point
                    obs_source = str(previous_owner)
                    policy_diagnostics.append("ground_source_retained_by_hysteresis")
                    policy_diagnostics.append("ground_switch_blocked_medium_jump" if not in_cooldown else "source_switch_blocked_cooldown")
                elif owner in {"cam1", "cam2"} and owner != previous_owner:
                    policy_diagnostics.append("ground_switch_allowed_stable_source")
            ground_rejection_reason = ""
            if (
                final_point is not None
                and previous_final is not None
                and source in {"ground_cam1_only", "ground_cam2_only"}
            ):
                raw_step = distance(previous_final, final_point)
                gross_single_camera_jump_px = config.max_ground_step_px * 3.0
                if raw_step is not None and raw_step > gross_single_camera_jump_px:
                    ground_rejection_reason = f"unstable_single_camera_ground_jump_{raw_step:.1f}px"
                    final_point = None
                    source = "ground_hidden_unstable_single_camera_jump"
                    owner = "none"
                    obs_point = None
                    obs_source = "missing"
            if final_point is not None and previous_final is not None:
                final_point = clamp_step(previous_final, final_point, config.max_ground_step_px)
            selected_candidate_point = final_point
            selected_candidate_source = source
            air_phase = "ground"
            candidate_confidence = 1.0 if final_point is not None else 0.0
            selected_reason = ground_rejection_reason or "ground_fusion"
            candidate_rejection_reasons = {}
            bridge_policy_reason = ""
            if policy_diagnostics:
                selected_reason = selected_reason + "|" + "|".join(sorted(set(policy_diagnostics)))
        else:
            event_id = event_by_frame.get(f)
            if event_id is not None and int(event_id) not in processed_air_events:
                event = events_by_id[int(event_id)]
                next_ground_point = next_ground_point_after_event(event, frames, cam1_obs, cam2_obs, config)
                air_event_results.update(
                    resolve_air_event_adaptively(
                        event,
                        frames,
                        stereo,
                        cam1_obs,
                        cam2_obs,
                        bridge,
                        previous_final,
                        next_ground_point,
                        config,
                    )
                )
                processed_air_events.add(int(event_id))
            result = air_event_results[f]
            final_point = result["final_point"]
            source = result["source"]
            owner = result["owner"]
            obs_point = result["observation_point"]
            obs_source = result["observation_source"]
            selected_candidate_point = result["selected_candidate_point"]
            selected_candidate_source = result["selected_candidate_source"]
            transition_blend_applied = bool(result["transition_blend_applied"])
            transition_from_source = result["transition_from_source"]
            transition_blend_frames_remaining = int(result["transition_blend_frames_remaining"])
            air_phase = result["air_phase"]
            candidate_confidence = result["candidate_confidence"]
            selected_reason = result["selected_reason"]
            candidate_rejection_reasons = result["candidate_rejection_reasons"]
            bridge_policy_reason = result["bridge_policy_reason"]
            policy_diagnostics = list(result.get("policy_diagnostics", []))
        issues: List[str] = []
        if states[f] == "air":
            selected_family = owner
            if stereo[f]["stereo_valid"] and selected_family != "stereo3d":
                issues.append("valid_3d_ignored")
            intentional_physical_bridge = (
                config.air_use_physical_bridge_without_stereo
                and selected_family == "bridge"
                and not stereo[f]["stereo_valid"]
                and "physical_bridge_primary_when_no_true_stereo" in str(bridge_policy_reason)
            )
            intentional_hidden_unanchored = (
                selected_family == "none"
                and "hidden_unanchored_bridge_preferred_over_delay" in str(selected_reason)
            )
            if cam2_obs[f]["observation_reliable"] and selected_family in {"bridge", "none"} and not intentional_physical_bridge and not intentional_hidden_unanchored:
                issues.append("reliable_cam2_ignored")
            if selected_family == "bridge" and (cam1_obs[f]["observation_reliable"] or cam2_obs[f]["observation_reliable"]) and not intentional_physical_bridge:
                issues.append("bridge_used_despite_reliable_observation")
            if selected_family == "bridge" and cam2_obs[f]["observation_field_px"] is not None:
                d = distance(final_point, cam2_obs[f]["observation_field_px"])
                if d is not None and d > config.bridge_delay_gate_px and not intentional_physical_bridge:
                    issues.append("bridge_delay_suspected")
            if source == "air_hidden_no_reliable_evidence" and not intentional_hidden_unanchored:
                issues.append("long_missing_air_gap")
        final_bounds_margin = config.air_observation_margin_px if states[f] == "air" else 0.0
        if final_point is not None and not in_field(final_point, court_hw, final_bounds_margin):
            issues.append("out_of_field_final")
        gap_since_visible = None if previous_visible_frame is None else int(f) - int(previous_visible_frame)
        if final_point is not None and previous_final is not None:
            step = distance(previous_final, final_point) or 0.0
            if step > config.max_final_step_px and (gap_since_visible is None or gap_since_visible <= 1):
                issues.append("final_jump_too_large")
            if previous_source is not None and source != previous_source and step > config.transition_medium_jump_px:
                issues.append("source_switch_caused_medium_jump")
                issues.append("transition_medium_jump")
            if previous_owner is not None and owner != previous_owner and step > config.transition_medium_jump_px:
                issues.append("owner_switch_caused_jump")
            if step < 0.5 and states[f] == "air" and source not in {"air_hidden_no_reliable_evidence"} and owner not in {"stereo3d", "cam2", "cam1"}:
                issues.append("stale_hold_detected")
        else:
            step = None
        if owner == "bridge":
            reliable_far = False
            for obs in (cam1_obs[f], cam2_obs[f]):
                if obs.get("observation_reliable") and obs.get("observation_field_px") is not None:
                    d = distance(final_point, obs.get("observation_field_px"))
                    if d is not None and d > config.bridge_override_distance_px:
                        reliable_far = True
            if reliable_far:
                issues.append("bridge_far_from_reliable_observation")
                issues.append("bridge_selected_over_stable_camera")
            if stereo[f].get("stereo_field_px") is not None and not stereo[f].get("stereo_valid"):
                issues.append("bridge_selected_over_stereo")
        if owner == "none" and (cam1_obs[f].get("observation_reliable") or cam2_obs[f].get("observation_reliable")):
            issues.append("hidden_despite_recent_reliable_camera")
        if any("bridge_overridden_by_stable" in item for item in policy_diagnostics):
            issues.append("bridge_override_applied")
        if any(str(item).startswith("bridge_retained_") for item in policy_diagnostics):
            issues.append("bridge_override_rejected")
        if any("source_switch_blocked" in item or "owner_retained_previous_source" in item for item in policy_diagnostics):
            issues.append("hysteresis_switch_blocked")
        if any("transition_guard" in item for item in policy_diagnostics):
            issues.append("transition_guard_activated")
        if (cam1_obs[f]["observation_reject_reason"] in {"isolated_spike", "impossible_local_jump"} or cam2_obs[f]["observation_reject_reason"] in {"isolated_spike", "impossible_local_jump"}):
            issues.append("possible_false_positive")
        row = {
            "frame_idx": int(f),
            "physical_state": states[f],
            "event_id": event_by_frame.get(f),
            "final_field_px": point_to_list(final_point),
            "fusion_source": source,
            "camera_owner": owner,
            "cam1_field_px": point_to_list(cam1_fields[f]["raw_projected_field_px"]),
            "cam2_field_px": point_to_list(cam2_fields[f]["raw_projected_field_px"]),
            "cam1_cleaned_field_px": point_to_list(cam1_obs[f].get("cleaned_observation_field_px")),
            "cam2_cleaned_field_px": point_to_list(cam2_obs[f].get("cleaned_observation_field_px")),
            "cam1_clean_uncertainty_px": cam1_obs[f].get("clean_uncertainty_px"),
            "cam2_clean_uncertainty_px": cam2_obs[f].get("clean_uncertainty_px"),
            "cam1_clean_phase": cam1_obs[f].get("clean_trajectory_phase"),
            "cam2_clean_phase": cam2_obs[f].get("clean_trajectory_phase"),
            "cam1_clean_vertex": bool(cam1_obs[f].get("clean_vertex_flag")),
            "cam2_clean_vertex": bool(cam2_obs[f].get("clean_vertex_flag")),
            "cam1_video_px": point_to_list(cam1_fields[f]["video_px"]),
            "cam2_video_px": point_to_list(cam2_fields[f]["video_px"]),
            "stereo_field_px": point_to_list(stereo[f]["stereo_field_px"]),
            "stereo_height_z": None if stereo[f]["height_z"] is None else round(float(stereo[f]["height_z"]), 4),
            "stereo_reprojection_error_px": None if stereo[f]["reprojection_error_px"] is None else round(float(stereo[f]["reprojection_error_px"]), 3),
            "bridge_field_px": point_to_list(bridge[f]["bridge_field_px"]),
            "observation_field_px": point_to_list(obs_point),
            "observation_source": obs_source,
            "diagnosis_issue": "|".join(sorted(set(issues))),
            "selected_candidate_field_px": point_to_list(selected_candidate_point),
            "selected_candidate_source": selected_candidate_source,
            "transition_blend_applied": bool(transition_blend_applied),
            "transition_from_source": transition_from_source,
            "transition_blend_frames_remaining": int(transition_blend_frames_remaining),
            "air_phase": air_phase,
            "candidate_confidence": candidate_confidence,
            "selected_source_reason": selected_reason,
            "rejection_reasons": candidate_rejection_reasons,
            "bridge_policy_reason": bridge_policy_reason,
            "cam1_track_source": cam1_fields[f]["field_source"],
            "cam2_track_source": cam2_fields[f]["field_source"],
            "cam1_observation_reliable": cam1_obs[f]["observation_reliable"],
            "cam2_observation_reliable": cam2_obs[f]["observation_reliable"],
            "stereo_valid": stereo[f]["stereo_valid"],
            "stereo_source": stereo[f]["stereo_source"],
            "stereo_source_metadata": stereo[f].get("stereo_source_metadata", ""),
            "stereo_confidence_score": stereo[f].get("stereo_confidence_score"),
            "stereo_confidence_flag": stereo[f].get("stereo_confidence_flag", ""),
            "stereo_reject_reason": stereo[f]["stereo_reject_reason"],
            "stereo_reprojection_warning": stereo[f].get("stereo_reprojection_warning", ""),
            "bridge_confidence": round(float(bridge[f]["bridge_confidence"]), 3),
            "bridge_source": bridge[f].get("bridge_source", ""),
            "bridge_corrected_by_mono": bool(bridge[f].get("bridge_corrected_by_mono", False)),
            "nearest_anchor_distance_frames": bridge[f].get("nearest_anchor_distance_frames"),
            "nearest_anchor_source": bridge[f].get("nearest_anchor_source", ""),
            "bridge_anchor_quality": bridge[f].get("bridge_anchor_quality", ""),
            "bridge_stale": bool(bridge[f].get("bridge_stale", False)),
            "bridge_delayed_risk": bool(bridge[f].get("bridge_delayed_risk", False)),
            "final_step_px": None if step is None else round(float(step), 3),
            "policy_diagnostics": "|".join(sorted(set(policy_diagnostics))),
        }
        rows.append(row)
        if previous_source is not None and source != previous_source:
            previous_source_switch_frame = f
        if final_point is not None:
            previous_final = final_point
            previous_visible_frame = f
            previous_owner = owner
            previous_source = source
    return rows


def median_distance(rows: Sequence[Dict[str, Any]], a_key: str, b_key: str) -> Optional[float]:
    values = []
    for row in rows:
        d = distance(parse_point(row.get(a_key)), parse_point(row.get(b_key)))
        if d is not None and math.isfinite(d):
            values.append(d)
    return round(float(np.median(np.asarray(values, dtype=np.float64))), 3) if values else None


def diagnose_events(rows: List[Dict[str, Any]], events: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    source_counts = Counter(str(r["fusion_source"]) for r in rows)
    problem_rows = [r for r in rows if r.get("diagnosis_issue")]
    event_diagnostics: List[Dict[str, Any]] = []
    for event in events:
        subset = [r for r in rows if r.get("event_id") == event["event_id"]]
        problems = [r for r in subset if r.get("diagnosis_issue")]
        counts = Counter(str(r["fusion_source"]) for r in subset)
        weakness = "none"
        fix = "inspect_video_only"
        if any("reliable_cam2_ignored" in str(r.get("diagnosis_issue")) for r in subset):
            weakness = "cam2 reliable observation is being ignored"
            fix = "prefer same-frame cam2 observation over bridge when stereo is missing"
        elif any("valid_3d_ignored" in str(r.get("diagnosis_issue")) for r in subset):
            weakness = "valid stereo 3D is being ignored"
            fix = "raise stereo priority or reprojection gate audit"
        elif any("bridge_delay_suspected" in str(r.get("diagnosis_issue")) for r in subset):
            weakness = "bridge appears delayed relative to observation"
            fix = "reduce bridge usage and anchor same-frame observations"
        elif any("out_of_field_final" in str(r.get("diagnosis_issue")) for r in subset):
            weakness = "accepted air evidence projects outside the strict court map"
            fix = "inspect air homography projection and decide whether to clip or keep near-field air observations"
        elif counts.get("air_bridge_fallback", 0) > max(0, len(subset) // 3):
            weakness = "bridge is the dominant fallback because direct evidence is sparse"
            fix = "inspect detection gaps and add only targeted bridge anchors"
        elif any(str(r["fusion_source"]) == "air_hidden_no_reliable_evidence" for r in subset):
            weakness = "air gap with no reliable evidence"
            fix = "inspect detections and stereo gaps"
        strongest = "stereo3d" if counts.get("air_stereo3d_primary", 0) + counts.get("air_stereo3d_transition_in", 0) >= max(counts.values() or [0]) else counts.most_common(1)[0][0] if counts else "none"
        final_steps = [float(r["final_step_px"]) for r in subset if r.get("final_step_px") not in (None, "")]
        event_diagnostics.append(
            {
                **event,
                "stereo_available_frames": sum(1 for r in subset if r.get("stereo_valid")),
                "cam2_available_frames": sum(1 for r in subset if r.get("cam2_observation_reliable")),
                "cam1_available_frames": sum(1 for r in subset if r.get("cam1_observation_reliable")),
                "bridge_available_frames": sum(1 for r in subset if parse_point(r.get("bridge_field_px")) is not None),
                "final_visible_frames": sum(1 for r in subset if parse_point(r.get("final_field_px")) is not None),
                "median_final_to_cam2_px": median_distance(subset, "final_field_px", "cam2_field_px"),
                "median_final_to_stereo_px": median_distance(subset, "final_field_px", "stereo_field_px"),
                "median_final_to_bridge_px": median_distance(subset, "final_field_px", "bridge_field_px"),
                "max_final_step_px": round(max(final_steps), 3) if final_steps else None,
                "problem_frame_count": len(problems),
                "main_weakness": weakness,
                "recommended_fix": fix,
                "strongest_evidence": strongest,
                "source_counts": dict(counts),
            }
        )
    lines = [
        "fusion_final summary",
        f"rows={len(rows)} visible={sum(1 for r in rows if parse_point(r.get('final_field_px')) is not None)}",
        f"source_counts={dict(source_counts)}",
        f"problem_frames={len(problem_rows)}",
        f"air_events={len(events)}",
    ]
    for idx, event_diag in enumerate(event_diagnostics, start=1):
        lines.append(
            f"air_event_{idx}: frames {event_diag['start_frame']}-{event_diag['end_frame']} "
            f"duration={event_diag['duration_frames']} strongest={event_diag['strongest_evidence']} "
            f"weakness={event_diag['main_weakness']} inspect_problem_frames="
            f"{[r['frame_idx'] for r in problem_rows if r.get('event_id') == event_diag['event_id']][:12]}"
        )
    if event_diagnostics:
        lines.append("first_air_event_diagnosis=" + json.dumps(event_diagnostics[0], ensure_ascii=False))
    if len(event_diagnostics) >= 2:
        lines.append("second_air_event_diagnosis=" + json.dumps(event_diagnostics[1], ensure_ascii=False))
    return event_diagnostics, problem_rows, "\n".join(lines) + "\n"


def visible_final(row: Dict[str, Any]) -> bool:
    return parse_point(row.get("final_field_px")) is not None and "hidden" not in str(row.get("fusion_source", ""))


def row_final_point(row: Dict[str, Any]) -> Point:
    return parse_point(row.get("final_field_px"))


def rows_source_switches(rows: Sequence[Dict[str, Any]]) -> int:
    count = 0
    previous = None
    for row in rows:
        current = row.get("fusion_source")
        if previous is not None and current != previous:
            count += 1
        previous = current
    return count


def rows_owner_switches(rows: Sequence[Dict[str, Any]]) -> int:
    count = 0
    previous = None
    for row in rows:
        current = row.get("camera_owner")
        if previous is not None and current != previous:
            count += 1
        previous = current
    return count


def rows_step_values(rows: Sequence[Dict[str, Any]]) -> List[float]:
    steps = []
    previous: Point = None
    for row in rows:
        point = row_final_point(row)
        if point is not None and previous is not None:
            step = distance(previous, point)
            if step is not None:
                steps.append(float(step))
        if point is not None:
            previous = point
    return steps


def summarize_post_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    steps = rows_step_values(rows)
    return {
        "visible_frames": sum(1 for row in rows if visible_final(row)),
        "hidden_frames": sum(1 for row in rows if not visible_final(row)),
        "source_switches": rows_source_switches(rows),
        "owner_switches": rows_owner_switches(rows),
        "max_final_step": round(max(steps), 3) if steps else 0.0,
        "median_final_step": round(float(np.median(np.asarray(steps, dtype=np.float64))), 3) if steps else 0.0,
    }


def should_post_reconstruct_event(
    event: Dict[str, Any],
    event_rows: List[Dict[str, Any]],
    config: PipelineConfig,
) -> Tuple[bool, str]:
    duration = int(event.get("duration_frames") or len(event_rows))
    if duration < int(config.post_reconstruct_min_event_frames):
        return False, "post_reconstruct_skipped_too_short"
    if not event_rows:
        return False, "post_reconstruct_skipped_no_rows"
    stats = summarize_post_rows(event_rows)
    sources = {source_family(str(row.get("fusion_source", ""))) for row in event_rows}
    reasons = []
    if int(stats["source_switches"]) >= 3:
        reasons.append("post_reconstruct_candidate_source_switches")
    if float(stats["max_final_step"]) >= float(config.post_reconstruct_spike_step_px):
        reasons.append("post_reconstruct_candidate_large_step")
    if float(stats["median_final_step"]) >= 25.0:
        reasons.append("post_reconstruct_candidate_high_median_step")
    if any(str(row.get("diagnosis_issue", "")) for row in event_rows):
        reasons.append("post_reconstruct_candidate_problem_frames")
    if len(sources.intersection({"bridge", "interpolation", "cam1", "cam2"})) >= 2:
        reasons.append("post_reconstruct_candidate_bridge_interpolation_mix")
    if reasons:
        return True, "|".join(dict.fromkeys(reasons))
    return False, "post_reconstruct_skipped_stable_event"


def detect_post_fusion_spikes(
    event_rows: List[Dict[str, Any]],
    config: PipelineConfig,
) -> Dict[int, str]:
    flags: Dict[int, str] = {}
    points = {int(row["frame_idx"]): row_final_point(row) for row in event_rows}
    frames = [int(row["frame_idx"]) for row in event_rows]
    by_frame = {int(row["frame_idx"]): row for row in event_rows}
    half_window = max(1, int(config.post_reconstruct_median_window) // 2)
    for i, frame_idx in enumerate(frames):
        point = points.get(frame_idx)
        if point is None:
            continue
        prev_frame = frames[i - 1] if i > 0 else None
        next_frame = frames[i + 1] if i + 1 < len(frames) else None
        prev_point = points.get(prev_frame) if prev_frame is not None else None
        next_point = points.get(next_frame) if next_frame is not None else None
        prev_step = distance(prev_point, point)
        next_step = distance(point, next_point)
        return_step = distance(prev_point, next_point)
        source_changed = (
            prev_frame is not None
            and by_frame[prev_frame].get("fusion_source") != by_frame[frame_idx].get("fusion_source")
        )
        if (
            prev_step is not None
            and next_step is not None
            and return_step is not None
            and prev_step >= float(config.post_reconstruct_spike_step_px)
            and next_step >= float(config.post_reconstruct_spike_step_px)
            and return_step <= float(config.post_reconstruct_anchor_keep_radius_px)
        ):
            flags[frame_idx] = "post_spike_one_frame"
            continue
        if source_changed and prev_step is not None and prev_step >= float(config.post_reconstruct_spike_step_px):
            flags[frame_idx] = "post_spike_source_switch_jump"
            continue
        local = [
            points.get(frames[j])
            for j in range(max(0, i - half_window), min(len(frames), i + half_window + 1))
            if frames[j] != frame_idx and points.get(frames[j]) is not None
        ]
        local_median = median_point([p for p in local if p is not None])
        if local_median is not None:
            local_distances = [distance(p, local_median) or 0.0 for p in local if p is not None]
            median_distance = float(np.median(np.asarray(local_distances, dtype=np.float64))) if local_distances else 0.0
            mad = float(np.median(np.abs(np.asarray(local_distances, dtype=np.float64) - median_distance))) if local_distances else 0.0
            local_gate = max(160.0, median_distance + 4.0 * max(12.0, mad))
            if (distance(point, local_median) or 0.0) > local_gate:
                flags[frame_idx] = "post_spike_local_median_outlier"
                continue
        if (
            i + 2 < len(frames)
            and prev_point is not None
            and points.get(frames[i + 2]) is not None
            and prev_step is not None
            and prev_step >= float(config.post_reconstruct_large_step_px)
            and (distance(points[frames[i + 1]], points[frames[i + 2]]) or 0.0) >= float(config.post_reconstruct_large_step_px)
            and (distance(prev_point, points[frames[i + 2]]) or 9999.0) <= float(config.post_reconstruct_spike_step_px)
        ):
            flags[frame_idx] = "post_spike_two_frame"
            flags[frames[i + 1]] = "post_spike_two_frame"
    return flags


def smooth_final_event_trajectory(
    event_rows: List[Dict[str, Any]],
    spike_flags: Dict[int, str],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    frames = [int(row["frame_idx"]) for row in event_rows]
    if not frames:
        return {}
    frame_range = range(min(frames), max(frames) + 1)
    by_frame = {int(row["frame_idx"]): row for row in event_rows}
    measurements: Dict[int, Point] = {}
    uncertainty: Dict[int, float] = {}
    for f in frame_range:
        row = by_frame.get(f)
        point = row_final_point(row) if row else None
        if f in spike_flags:
            measurements[f] = None
            uncertainty[f] = 260.0
            continue
        measurements[f] = point
        source = source_family(str(row.get("fusion_source", ""))) if row else ""
        if source == "stereo3d":
            sigma = 25.0
        elif source in {"cam1", "cam2"}:
            sigma = float(config.post_reconstruct_rts_measurement_sigma_px)
        elif source == "bridge":
            sigma = 65.0
        elif source == "interpolation":
            sigma = 80.0
        else:
            sigma = 120.0
        uncertainty[f] = sigma
    smoothed, residuals = kalman_rts_smooth_track(measurements, uncertainty, frame_range)
    out: Dict[int, Dict[str, Any]] = {}
    for f in frames:
        original = row_final_point(by_frame[f])
        smooth = smoothed.get(f)
        out[f] = {
            "frame_idx": f,
            "smoothed_point": smooth,
            "post_rts_residual_px": None if original is None or smooth is None else round(distance(original, smooth) or 0.0, 3),
            "post_rts_smoothed": smooth is not None,
            "post_rts_spike_downweighted": f in spike_flags,
            "post_rts_anchor_preserved": source_family(str(by_frame[f].get("fusion_source", ""))) == "stereo3d",
            "kalman_residual_px": residuals.get(f),
        }
    return out


def detect_post_reconstruction_vertices(
    smoothed_track: Dict[int, Dict[str, Any]],
    event_rows: List[Dict[str, Any]],
    config: PipelineConfig,
) -> Dict[int, str]:
    vertices: Dict[int, str] = {}
    frames = [int(row["frame_idx"]) for row in event_rows if smoothed_track.get(int(row["frame_idx"]), {}).get("smoothed_point") is not None]
    if not frames:
        return vertices
    vertices[frames[0]] = "post_vertex_shot_start_candidate"
    vertices[frames[-1]] = "post_vertex_landing_anchor"
    accelerations: Dict[int, float] = {}
    direction_changes: Dict[int, float] = {}
    for f0, f1, f2 in zip(frames, frames[1:], frames[2:]):
        if f1 - f0 > 2 or f2 - f1 > 2:
            continue
        p0 = smoothed_track[f0]["smoothed_point"]
        p1 = smoothed_track[f1]["smoothed_point"]
        p2 = smoothed_track[f2]["smoothed_point"]
        if p0 is None or p1 is None or p2 is None:
            continue
        v0 = (p1[0] - p0[0], p1[1] - p0[1])
        v1 = (p2[0] - p1[0], p2[1] - p1[1])
        n0 = max(1e-6, math.hypot(v0[0], v0[1]))
        n1 = max(1e-6, math.hypot(v1[0], v1[1]))
        accelerations[f1] = float(math.hypot(v1[0] - v0[0], v1[1] - v0[1]))
        direction_changes[f1] = float((v0[0] * v1[0] + v0[1] * v1[1]) / (n0 * n1))
    finite_acc = [v for v in accelerations.values() if math.isfinite(v)]
    accel_gate = max(float(config.post_reconstruct_vertex_prominence_px), (float(np.median(np.asarray(finite_acc))) if finite_acc else 0.0) * 2.5)
    last_vertex = -9999
    for f in sorted(accelerations, key=lambda idx: accelerations[idx], reverse=True):
        if f - last_vertex < int(config.post_reconstruct_vertex_min_distance_frames):
            continue
        if accelerations[f] >= accel_gate:
            vertices.setdefault(f, "post_vertex_acceleration_peak")
            last_vertex = f
        elif direction_changes.get(f, 1.0) < 0.15:
            vertices.setdefault(f, "post_vertex_direction_change")
            last_vertex = f
    return vertices


def detect_post_curved_segment_frames(
    event_rows: List[Dict[str, Any]],
    smoothed_track: Dict[int, Dict[str, Any]],
    config: PipelineConfig,
) -> Dict[int, str]:
    if not config.post_reconstruct_curved_segment_enabled or len(event_rows) < int(config.post_reconstruct_curved_segment_min_frames):
        return {}
    families = [source_family(str(row.get("fusion_source", ""))) for row in event_rows]
    if not ({"cam2", "interpolation"}.issubset(set(families))):
        return {}
    steps = rows_step_values(event_rows)
    if not steps:
        return {}
    median_step = float(np.median(np.asarray(steps, dtype=np.float64)))
    if median_step < float(config.post_reconstruct_curved_segment_min_median_step_px):
        return {}

    candidate_indices = [
        idx
        for idx, fam in enumerate(families)
        if fam in {"cam2", "interpolation", "bridge"}
        and smoothed_track.get(int(event_rows[idx]["frame_idx"]), {}).get("smoothed_point") is not None
    ]
    if len(candidate_indices) < int(config.post_reconstruct_curved_segment_min_frames):
        return {}
    start_i, end_i = min(candidate_indices), max(candidate_indices)
    if end_i - start_i + 1 < int(config.post_reconstruct_curved_segment_min_frames):
        return {}

    before_rows = [dict(row) for row in event_rows]
    smooth_rows = []
    for idx, row in enumerate(event_rows):
        candidate = dict(row)
        if start_i <= idx <= end_i:
            smooth_point = smoothed_track.get(int(row["frame_idx"]), {}).get("smoothed_point")
            if smooth_point is not None:
                candidate["final_field_px"] = point_to_list(smooth_point)
        smooth_rows.append(candidate)
    recompute_final_steps(smooth_rows)
    before = summarize_post_rows(before_rows)
    after = summarize_post_rows(smooth_rows)
    if float(after["max_final_step"]) > float(before["max_final_step"]) - float(config.post_reconstruct_accept_if_max_step_reduction_px):
        return {}
    if int(after["hidden_frames"]) > int(before["hidden_frames"]):
        return {}
    return {
        int(event_rows[idx]["frame_idx"]): "post_reconstruct_curved_half_circle_segment"
        for idx in range(start_i, end_i + 1)
        if row_final_point(event_rows[idx]) is not None
    }


def recompute_final_steps(rows: List[Dict[str, Any]]) -> None:
    previous: Point = None
    for row in rows:
        point = row_final_point(row)
        step = distance(previous, point)
        row["final_step_px"] = None if step is None else round(float(step), 3)
        if point is not None:
            previous = point


def build_post_reconstructed_event(
    event_rows: List[Dict[str, Any]],
    smoothed_track: Dict[int, Dict[str, Any]],
    spike_flags: Dict[int, str],
    vertices: Dict[int, str],
    curved_segment_flags: Dict[int, str],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for row in event_rows:
        f = int(row["frame_idx"])
        original = row_final_point(row)
        smooth = smoothed_track.get(f, {}).get("smoothed_point")
        new_row = dict(row)
        new_row["post_reconstructed"] = False
        new_row["post_reconstruction_reason"] = "post_reconstruct_kept_stable"
        new_row["post_reconstruction_original_final_px"] = point_to_list(original)
        new_row["post_reconstruction_smoothed_px"] = point_to_list(smooth)
        new_row["post_reconstruction_residual_px"] = smoothed_track.get(f, {}).get("post_rts_residual_px")
        new_row["post_reconstruction_vertex"] = vertices.get(f, "")
        new_row["post_reconstruction_event_accepted"] = False
        if original is None or smooth is None:
            out[f] = new_row
            continue
        displacement = distance(original, smooth) or 0.0
        is_vertex = f in vertices
        source = source_family(str(row.get("fusion_source", "")))
        if f in curved_segment_flags and displacement <= float(config.post_reconstruct_max_replace_distance_px) * 2.0:
            new_row["final_field_px"] = point_to_list(smooth)
            new_row["post_reconstructed"] = True
            new_row["post_reconstruction_reason"] = curved_segment_flags[f]
        elif is_vertex:
            new_row["post_reconstruction_reason"] = "post_reconstruct_kept_vertex"
        elif source == "stereo3d" and f not in spike_flags:
            new_row["post_reconstruction_reason"] = "post_reconstruct_kept_stereo_anchor"
        elif displacement > float(config.post_reconstruct_max_replace_distance_px):
            new_row["post_reconstruction_reason"] = "post_reconstruct_rejected_too_far"
        elif f in spike_flags:
            new_point = blend(original, smooth, 0.2)
            new_row["final_field_px"] = point_to_list(new_point)
            new_row["post_reconstructed"] = True
            new_row["post_reconstruction_reason"] = "post_reconstruct_replaced_spike|" + spike_flags[f]
        elif smoothed_track.get(f, {}).get("post_rts_residual_px") is not None and float(smoothed_track[f]["post_rts_residual_px"]) >= 35.0 and source in {"bridge", "interpolation", "cam1", "cam2"}:
            new_point = blend(original, smooth, 0.5)
            new_row["final_field_px"] = point_to_list(new_point)
            new_row["post_reconstructed"] = True
            new_row["post_reconstruction_reason"] = "post_reconstruct_blended_jitter"
        out[f] = new_row
    candidate_rows = [out[int(row["frame_idx"])] for row in event_rows]
    recompute_final_steps(candidate_rows)
    for row in candidate_rows:
        out[int(row["frame_idx"])]["final_step_px"] = row["final_step_px"]
    return out


def accept_post_reconstructed_event(
    before_rows: List[Dict[str, Any]],
    after_rows: List[Dict[str, Any]],
    config: PipelineConfig,
) -> Tuple[bool, str, Dict[str, Any]]:
    before = summarize_post_rows(before_rows)
    after = summarize_post_rows(after_rows)
    changed = sum(1 for b, a in zip(before_rows, after_rows) if distance(row_final_point(b), row_final_point(a)) not in (None, 0.0) and (distance(row_final_point(b), row_final_point(a)) or 0.0) > 0.5)
    changed_fraction = changed / max(1, len(before_rows))
    spikes_replaced = sum(1 for row in after_rows if row.get("post_reconstructed") and "post_reconstruct_replaced_spike" in str(row.get("post_reconstruction_reason", "")))
    metrics = {
        "visible_frames_before": before["visible_frames"],
        "visible_frames_after": after["visible_frames"],
        "hidden_frames_before": before["hidden_frames"],
        "hidden_frames_after": after["hidden_frames"],
        "source_switches_before": before["source_switches"],
        "source_switches_after": after["source_switches"],
        "owner_switches_before": before["owner_switches"],
        "owner_switches_after": after["owner_switches"],
        "max_final_step_before": before["max_final_step"],
        "max_final_step_after": after["max_final_step"],
        "median_final_step_before": before["median_final_step"],
        "median_final_step_after": after["median_final_step"],
        "frames_changed": changed,
        "changed_fraction": round(float(changed_fraction), 4),
        "spikes_replaced": spikes_replaced,
        "protected_duration_frames_lost": max(0, int(before["visible_frames"]) - int(after["visible_frames"])),
        "curved_segment_frames_changed": sum(1 for row in after_rows if "post_reconstruct_curved_half_circle_segment" in str(row.get("post_reconstruction_reason", ""))),
    }
    if int(metrics["protected_duration_frames_lost"]) > int(config.post_reconstruct_max_duration_loss_frames):
        return False, "post_reconstruct_rejected_duration_loss", metrics
    if int(after["hidden_frames"]) > int(before["hidden_frames"]):
        return False, "post_reconstruct_rejected_duration_loss", metrics
    if float(after["max_final_step"]) > float(before["max_final_step"]) + 1e-6:
        return False, "post_reconstruct_rejected_max_step_increase", metrics
    if float(after["median_final_step"]) > float(before["median_final_step"]) + 2.0:
        return False, "post_reconstruct_rejected_median_step_increase", metrics
    curved_segment_changed = int(metrics["curved_segment_frames_changed"])
    max_changed_fraction = (
        float(config.post_reconstruct_curved_segment_max_changed_fraction)
        if curved_segment_changed >= int(config.post_reconstruct_curved_segment_min_frames)
        else float(config.post_reconstruct_max_changed_fraction)
    )
    if changed_fraction > max_changed_fraction:
        return False, "post_reconstruct_rejected_too_many_changes", metrics
    max_gain = float(before["max_final_step"]) - float(after["max_final_step"])
    median_gain = float(before["median_final_step"]) - float(after["median_final_step"])
    if max_gain >= float(config.post_reconstruct_accept_if_max_step_reduction_px):
        return True, "post_reconstruct_accepted_reduced_max_step", metrics
    if median_gain >= 1.0 and changed > 0:
        return True, "post_reconstruct_accepted_reduced_switch_jitter", metrics
    if curved_segment_changed and max_gain >= float(config.post_reconstruct_accept_if_max_step_reduction_px):
        return True, "post_reconstruct_accepted_curved_segment_reduced_max_step", metrics
    return False, "post_reconstruct_rejected_no_metric_gain", metrics


def post_reconstruct_window_summary(
    before_rows: List[Dict[str, Any]],
    after_rows: List[Dict[str, Any]],
    frame_audit: List[Dict[str, Any]],
    windows_spec: str,
    fps: float,
) -> List[Dict[str, Any]]:
    if not windows_spec.strip():
        return []
    before_by_frame = {int(row["frame_idx"]): row for row in before_rows}
    after_by_frame = {int(row["frame_idx"]): row for row in after_rows}
    audit_by_frame = {int(row["frame_idx"]): row for row in frame_audit}
    summaries = []
    for label, start, end in parse_diagnose_windows(windows_spec, fps):
        frames = list(range(start, end + 1))
        before_subset = [before_by_frame[f] for f in frames if f in before_by_frame]
        after_subset = [after_by_frame[f] for f in frames if f in after_by_frame]
        audit_subset = [audit_by_frame[f] for f in frames if f in audit_by_frame]
        before = summarize_post_rows(before_subset)
        after = summarize_post_rows(after_subset)
        vertices = sum(1 for row in audit_subset if row.get("vertex_flag"))
        summaries.append(
            {
                "window": label,
                "visible_frames_before": before["visible_frames"],
                "visible_frames_after": after["visible_frames"],
                "hidden_frames_before": before["hidden_frames"],
                "hidden_frames_after": after["hidden_frames"],
                "source_switches_before": before["source_switches"],
                "source_switches_after": after["source_switches"],
                "owner_switches_before": before["owner_switches"],
                "owner_switches_after": after["owner_switches"],
                "max_final_step_before": before["max_final_step"],
                "max_final_step_after": after["max_final_step"],
                "median_final_step_before": before["median_final_step"],
                "median_final_step_after": after["median_final_step"],
                "frames_changed": sum(1 for row in audit_subset if row.get("replaced")),
                "changed_fraction": round(sum(1 for row in audit_subset if row.get("replaced")) / max(1, len(after_subset)), 4),
                "spikes_detected": sum(1 for row in audit_subset if row.get("spike_flag")),
                "spikes_replaced": sum(1 for row in audit_subset if row.get("replaced") and row.get("spike_flag")),
                "vertices_detected": vertices,
                "vertices_preserved": vertices,
                "event_reconstruction_accepted": sum(1 for row in audit_subset if row.get("accepted")),
                "event_reconstruction_rejected": sum(1 for row in audit_subset if row.get("rejection_reason")),
                "protected_duration_frames_lost": max(0, int(before["visible_frames"]) - int(after["visible_frames"])),
                "verdict": "accepted" if any(row.get("accepted") for row in audit_subset) else "unchanged_or_rejected",
            }
        )
    return summaries


def post_fusion_air_event_reconstruction(
    fusion_records: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    output_dir: Path,
    config: PipelineConfig,
    windows_spec: str,
    fps: float,
    write_debug: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    before_records = [dict(row) for row in fusion_records]
    output_rows = [dict(row) for row in fusion_records]
    by_frame = {int(row["frame_idx"]): row for row in output_rows}
    debug_dir = output_dir.parent / "debug_outputs" / "fusion_post_reconstruction"
    if write_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
    event_summary: List[Dict[str, Any]] = []
    frame_audit: List[Dict[str, Any]] = []
    spike_rows: List[Dict[str, Any]] = []
    vertex_rows: List[Dict[str, Any]] = []
    accepted_events = 0
    changed_frames = 0
    for event in events:
        event_rows = [
            dict(by_frame[f])
            for f in range(int(event["start_frame"]), int(event["end_frame"]) + 1)
            if f in by_frame
        ]
        should_reconstruct, candidate_reason = should_post_reconstruct_event(event, event_rows, config)
        if not should_reconstruct:
            event_summary.append({**event, "candidate": False, "candidate_reason": candidate_reason, "accepted": False, "acceptance_reason": candidate_reason})
            continue
        spike_flags = detect_post_fusion_spikes(event_rows, config)
        smoothed = smooth_final_event_trajectory(event_rows, spike_flags, config)
        vertices = detect_post_reconstruction_vertices(smoothed, event_rows, config)
        curved_segment_flags = detect_post_curved_segment_frames(event_rows, smoothed, config)
        candidate_by_frame = build_post_reconstructed_event(event_rows, smoothed, spike_flags, vertices, curved_segment_flags, config)
        candidate_rows = [candidate_by_frame[int(row["frame_idx"])] for row in event_rows]
        accepted, acceptance_reason, metrics = accept_post_reconstructed_event(event_rows, candidate_rows, config)
        if accepted:
            accepted_events += 1
            for row in candidate_rows:
                row["post_reconstruction_event_accepted"] = True
                by_frame[int(row["frame_idx"])] = row
                if row.get("post_reconstructed"):
                    changed_frames += 1
        event_summary.append(
            {
                **event,
                "candidate": True,
                "candidate_reason": candidate_reason,
                "accepted": accepted,
                "acceptance_reason": acceptance_reason,
                **metrics,
            }
        )
        for row in event_rows:
            f = int(row["frame_idx"])
            candidate = candidate_by_frame[f]
            smooth_row = smoothed.get(f, {})
            audit = {
                "frame_idx": f,
                "event_id": event.get("event_id"),
                "physical_state": row.get("physical_state"),
                "fusion_source_before": row.get("fusion_source"),
                "fusion_source_after": candidate.get("fusion_source"),
                "final_before": point_to_list(row_final_point(row)),
                "final_after": candidate.get("final_field_px") if accepted else point_to_list(row_final_point(row)),
                "smoothed_point": point_to_list(smooth_row.get("smoothed_point")),
                "step_before": row.get("final_step_px"),
                "step_after": candidate.get("final_step_px") if accepted else row.get("final_step_px"),
                "spike_flag": spike_flags.get(f, ""),
                "curved_segment_flag": curved_segment_flags.get(f, ""),
                "vertex_flag": vertices.get(f, ""),
                "replaced": bool(accepted and candidate.get("post_reconstructed")),
                "blend_weight": 0.2 if candidate.get("post_reconstructed") and f in spike_flags else 0.5 if candidate.get("post_reconstructed") else 1.0,
                "accepted": accepted,
                "acceptance_reason": acceptance_reason if accepted else "",
                "rejection_reason": "" if accepted else acceptance_reason,
            }
            frame_audit.append(audit)
            if spike_flags.get(f):
                spike_rows.append({**audit, "spike_reason": spike_flags[f]})
            if vertices.get(f):
                vertex_rows.append({**audit, "vertex_reason": vertices[f]})
    output_rows = [by_frame[int(row["frame_idx"])] for row in output_rows]
    recompute_final_steps(output_rows)
    if write_debug:
        write_csv(debug_dir / "post_reconstruction_event_summary.csv", event_summary)
        write_csv(debug_dir / "post_reconstruction_frame_audit.csv", frame_audit)
        write_csv(debug_dir / "post_reconstruction_vertices.csv", vertex_rows)
        write_csv(debug_dir / "post_reconstruction_spikes.csv", spike_rows)
        write_csv(debug_dir / "post_reconstruction_before_after_windows.csv", post_reconstruct_window_summary(before_records, output_rows, frame_audit, windows_spec, fps))
    return output_rows, {
        "debug_dir": str(debug_dir),
        "candidate_events": sum(1 for row in event_summary if row.get("candidate")),
        "accepted_events": accepted_events,
        "changed_frames": changed_frames,
        "event_summary": event_summary,
    }


def should_post_smooth_air_event(event: Dict[str, Any], event_rows: List[Dict[str, Any]], config: PipelineConfig) -> Tuple[bool, str]:
    if len(event_rows) < int(config.post_smooth_air_min_event_frames):
        return False, "post_smooth_air_skipped_too_short"
    stats = summarize_post_rows(event_rows)
    families = [source_family(str(row.get("fusion_source", ""))) for row in event_rows]
    reasons = []
    if int(stats["source_switches"]) >= int(config.post_smooth_air_source_switch_min):
        reasons.append("post_smooth_air_candidate_source_switches")
    if float(stats["max_final_step"]) >= float(config.post_smooth_air_large_step_px):
        reasons.append("post_smooth_air_candidate_large_step")
    if len(set(families).intersection({"bridge", "interpolation", "cam1", "cam2"})) >= 2:
        reasons.append("post_smooth_air_candidate_mixed_sources")
    if any(str(row.get("diagnosis_issue", "")) for row in event_rows):
        reasons.append("post_smooth_air_candidate_problem_frames")
    if reasons:
        return True, "|".join(dict.fromkeys(reasons))
    return False, "post_smooth_air_skipped_stable_event"


def build_post_smoothed_air_event(
    event_rows: List[Dict[str, Any]],
    smoothed_track: Dict[int, Dict[str, Any]],
    vertices: Dict[int, str],
    config: PipelineConfig,
) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    unstable_frames: Dict[int, str] = {}

    def mark_neighborhood(center_i: int, radius: int, reason: str) -> None:
        for j in range(max(0, center_i - radius), min(len(event_rows), center_i + radius + 1)):
            f_mark = int(event_rows[j]["frame_idx"])
            if f_mark in unstable_frames:
                if reason not in unstable_frames[f_mark]:
                    unstable_frames[f_mark] += "|" + reason
            else:
                unstable_frames[f_mark] = reason

    switch_radius = max(0, int(config.post_smooth_air_switch_radius_frames))
    step_radius = max(0, int(config.post_smooth_air_step_radius_frames))
    large_step_px = float(config.post_smooth_air_large_step_px)
    for i, row in enumerate(event_rows):
        if i > 0:
            prev = event_rows[i - 1]
            if str(row.get("fusion_source", "")) != str(prev.get("fusion_source", "")):
                mark_neighborhood(i, switch_radius, "post_smooth_air_unstable_source_switch")
        try:
            step = float(row.get("final_step_px")) if row.get("final_step_px") not in (None, "") else None
        except Exception:
            step = None
        if step is not None and step >= large_step_px:
            mark_neighborhood(i, step_radius, "post_smooth_air_unstable_large_step")

    for row in event_rows:
        f = int(row["frame_idx"])
        original = row_final_point(row)
        smooth = smoothed_track.get(f, {}).get("smoothed_point")
        new_row = dict(row)
        new_row.setdefault("post_reconstructed", False)
        new_row["post_smooth_air_display"] = False
        new_row["post_smooth_air_reason"] = "post_smooth_air_kept_stable"
        new_row["post_smooth_air_original_final_px"] = point_to_list(original)
        new_row["post_smooth_air_smoothed_px"] = point_to_list(smooth)
        new_row["post_smooth_air_residual_px"] = smoothed_track.get(f, {}).get("post_rts_residual_px")
        new_row["post_smooth_air_vertex"] = vertices.get(f, "")
        new_row["post_smooth_air_event_accepted"] = False
        if original is None or smooth is None:
            out[f] = new_row
            continue
        source = source_family(str(row.get("fusion_source", "")))
        displacement = distance(original, smooth) or 0.0
        unstable_reason = unstable_frames.get(f, "")
        if not unstable_reason:
            out[f] = new_row
            continue
        if f in vertices:
            max_shift = float(config.post_smooth_air_max_vertex_shift_px)
            if displacement > max_shift:
                smooth = clamp_step(original, smooth, max_shift)
            weight_original = float(config.post_smooth_air_anchor_weight_original)
            reason = "post_smooth_air_vertex_light_blend|" + unstable_reason
        elif source == "stereo3d":
            max_shift = float(config.post_smooth_air_max_anchor_shift_px)
            if displacement > max_shift:
                smooth = clamp_step(original, smooth, max_shift)
            weight_original = float(config.post_smooth_air_anchor_weight_original)
            reason = "post_smooth_air_stereo_anchor_light_blend|" + unstable_reason
        elif source in {"bridge", "interpolation", "cam1", "cam2"}:
            weight_original = float(config.post_smooth_air_blend_weight_original)
            reason = "post_smooth_air_blended_source_switch_jitter|" + unstable_reason
        else:
            weight_original = 0.7
            reason = "post_smooth_air_light_blend|" + unstable_reason
        new_point = blend(original, smooth, weight_original)
        if distance(original, new_point) is not None and (distance(original, new_point) or 0.0) > 0.5:
            new_row["final_field_px"] = point_to_list(new_point)
            new_row["post_smooth_air_display"] = True
            new_row["post_smooth_air_reason"] = reason
        out[f] = new_row
    candidate_rows = [out[int(row["frame_idx"])] for row in event_rows]
    recompute_final_steps(candidate_rows)
    for row in candidate_rows:
        out[int(row["frame_idx"])]["final_step_px"] = row["final_step_px"]
    return out


def accept_post_smoothed_air_event(
    before_rows: List[Dict[str, Any]],
    after_rows: List[Dict[str, Any]],
    config: PipelineConfig,
) -> Tuple[bool, str, Dict[str, Any]]:
    before = summarize_post_rows(before_rows)
    after = summarize_post_rows(after_rows)
    changed = sum(
        1
        for b, a in zip(before_rows, after_rows)
        if distance(row_final_point(b), row_final_point(a)) is not None
        and (distance(row_final_point(b), row_final_point(a)) or 0.0) > 0.5
    )
    changed_fraction = changed / max(1, len(before_rows))
    metrics = {
        "visible_frames_before": before["visible_frames"],
        "visible_frames_after": after["visible_frames"],
        "hidden_frames_before": before["hidden_frames"],
        "hidden_frames_after": after["hidden_frames"],
        "source_switches_before": before["source_switches"],
        "source_switches_after": after["source_switches"],
        "owner_switches_before": before["owner_switches"],
        "owner_switches_after": after["owner_switches"],
        "max_final_step_before": before["max_final_step"],
        "max_final_step_after": after["max_final_step"],
        "median_final_step_before": before["median_final_step"],
        "median_final_step_after": after["median_final_step"],
        "frames_changed": changed,
        "changed_fraction": round(float(changed_fraction), 4),
        "protected_duration_frames_lost": max(0, int(before["visible_frames"]) - int(after["visible_frames"])),
    }
    if int(after["hidden_frames"]) > int(before["hidden_frames"]) or int(metrics["protected_duration_frames_lost"]) > 0:
        return False, "post_smooth_air_rejected_duration_loss", metrics
    if changed_fraction > float(config.post_smooth_air_max_changed_fraction):
        return False, "post_smooth_air_rejected_too_many_changes", metrics
    if float(after["max_final_step"]) > float(before["max_final_step"]) + float(config.post_smooth_air_max_step_increase_px):
        return False, "post_smooth_air_rejected_max_step_increase", metrics
    if float(after["median_final_step"]) > float(before["median_final_step"]) + float(config.post_smooth_air_max_median_increase_px):
        return False, "post_smooth_air_rejected_median_step_increase", metrics
    max_gain = float(before["max_final_step"]) - float(after["max_final_step"])
    median_gain = float(before["median_final_step"]) - float(after["median_final_step"])
    if max_gain > 0.5 or median_gain > 0.5 or changed > 0:
        return True, "post_smooth_air_accepted_display_smoothing", metrics
    return False, "post_smooth_air_rejected_no_metric_gain", metrics


def post_smooth_air_window_summary(
    before_rows: List[Dict[str, Any]],
    after_rows: List[Dict[str, Any]],
    frame_audit: List[Dict[str, Any]],
    windows_spec: str,
    fps: float,
) -> List[Dict[str, Any]]:
    if not windows_spec.strip():
        return []
    before_by_frame = {int(row["frame_idx"]): row for row in before_rows}
    after_by_frame = {int(row["frame_idx"]): row for row in after_rows}
    audit_by_frame = {int(row["frame_idx"]): row for row in frame_audit}
    rows = []
    for label, start, end in parse_diagnose_windows(windows_spec, fps):
        frames = list(range(start, end + 1))
        before_subset = [before_by_frame[f] for f in frames if f in before_by_frame]
        after_subset = [after_by_frame[f] for f in frames if f in after_by_frame]
        audit_subset = [audit_by_frame[f] for f in frames if f in audit_by_frame]
        before = summarize_post_rows(before_subset)
        after = summarize_post_rows(after_subset)
        rows.append(
            {
                "window": label,
                "visible_frames_before": before["visible_frames"],
                "visible_frames_after": after["visible_frames"],
                "hidden_frames_before": before["hidden_frames"],
                "hidden_frames_after": after["hidden_frames"],
                "source_switches_before": before["source_switches"],
                "source_switches_after": after["source_switches"],
                "owner_switches_before": before["owner_switches"],
                "owner_switches_after": after["owner_switches"],
                "max_final_step_before": before["max_final_step"],
                "max_final_step_after": after["max_final_step"],
                "median_final_step_before": before["median_final_step"],
                "median_final_step_after": after["median_final_step"],
                "frames_changed": sum(1 for row in audit_subset if row.get("smoothed")),
                "changed_fraction": round(sum(1 for row in audit_subset if row.get("smoothed")) / max(1, len(after_subset)), 4),
                "protected_duration_frames_lost": max(0, int(before["visible_frames"]) - int(after["visible_frames"])),
                "accepted_frames": sum(1 for row in audit_subset if row.get("accepted")),
                "rejected_frames": sum(1 for row in audit_subset if row.get("rejection_reason")),
                "verdict": "accepted" if any(row.get("accepted") for row in audit_subset) else "unchanged_or_rejected",
            }
        )
    return rows


def post_fusion_smooth_air_display(
    fusion_records: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    output_dir: Path,
    config: PipelineConfig,
    windows_spec: str,
    fps: float,
    write_debug: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    before_records = [dict(row) for row in fusion_records]
    output_rows = [dict(row) for row in fusion_records]
    by_frame = {int(row["frame_idx"]): row for row in output_rows}
    debug_dir = output_dir.parent / "debug_outputs" / "fusion_post_air_display_smoothing"
    if write_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
    event_summary: List[Dict[str, Any]] = []
    frame_audit: List[Dict[str, Any]] = []
    accepted_events = 0
    changed_frames = 0
    for event in events:
        event_rows = [
            dict(by_frame[f])
            for f in range(int(event["start_frame"]), int(event["end_frame"]) + 1)
            if f in by_frame
        ]
        should_smooth, candidate_reason = should_post_smooth_air_event(event, event_rows, config)
        if not should_smooth:
            event_summary.append({**event, "candidate": False, "candidate_reason": candidate_reason, "accepted": False, "acceptance_reason": candidate_reason})
            continue
        smoothed = smooth_final_event_trajectory(event_rows, {}, config)
        vertices = detect_post_reconstruction_vertices(smoothed, event_rows, config)
        candidate_by_frame = build_post_smoothed_air_event(event_rows, smoothed, vertices, config)
        candidate_rows = [candidate_by_frame[int(row["frame_idx"])] for row in event_rows]
        accepted, acceptance_reason, metrics = accept_post_smoothed_air_event(event_rows, candidate_rows, config)
        if accepted:
            accepted_events += 1
            for row in candidate_rows:
                row["post_smooth_air_event_accepted"] = True
                by_frame[int(row["frame_idx"])] = row
                if row.get("post_smooth_air_display"):
                    changed_frames += 1
        event_summary.append({**event, "candidate": True, "candidate_reason": candidate_reason, "accepted": accepted, "acceptance_reason": acceptance_reason, **metrics})
        for row in event_rows:
            f = int(row["frame_idx"])
            candidate = candidate_by_frame[f]
            audit = {
                "frame_idx": f,
                "event_id": event.get("event_id"),
                "fusion_source": row.get("fusion_source"),
                "camera_owner": row.get("camera_owner"),
                "final_before": point_to_list(row_final_point(row)),
                "final_after": candidate.get("final_field_px") if accepted else point_to_list(row_final_point(row)),
                "smoothed_point": candidate.get("post_smooth_air_smoothed_px"),
                "step_before": row.get("final_step_px"),
                "step_after": candidate.get("final_step_px") if accepted else row.get("final_step_px"),
                "vertex_flag": candidate.get("post_smooth_air_vertex", ""),
                "smoothed": bool(accepted and candidate.get("post_smooth_air_display")),
                "accepted": accepted,
                "acceptance_reason": acceptance_reason if accepted else "",
                "rejection_reason": "" if accepted else acceptance_reason,
                "smooth_reason": candidate.get("post_smooth_air_reason", ""),
            }
            frame_audit.append(audit)
    output_rows = [by_frame[int(row["frame_idx"])] for row in output_rows]
    recompute_final_steps(output_rows)
    if write_debug:
        write_csv(debug_dir / "post_air_display_smoothing_event_summary.csv", event_summary)
        write_csv(debug_dir / "post_air_display_smoothing_frame_audit.csv", frame_audit)
        write_csv(debug_dir / "post_air_display_smoothing_before_after_windows.csv", post_smooth_air_window_summary(before_records, output_rows, frame_audit, windows_spec, fps))
    return output_rows, {
        "debug_dir": str(debug_dir),
        "candidate_events": sum(1 for row in event_summary if row.get("candidate")),
        "accepted_events": accepted_events,
        "changed_frames": changed_frames,
        "event_summary": event_summary,
    }


def normalized_point_fields(point: Point, court_hw: Tuple[int, int], config: PipelineConfig, prefix: str) -> Dict[str, Any]:
    h, w = int(court_hw[0]), int(court_hw[1])
    return {
        f"{prefix}_x_px": None if point is None else round(float(point[0]), 3),
        f"{prefix}_y_px": None if point is None else round(float(point[1]), 3),
        f"{prefix}_x_normalized": None if point is None or w <= 0 else round(float(point[0]) / float(w), 6),
        f"{prefix}_y_normalized": None if point is None or h <= 0 else round(float(point[1]) / float(h), 6),
        f"{prefix}_inside_field": in_field(point, court_hw, 0.0),
        f"{prefix}_inside_field_with_margin": in_field(point, court_hw, config.field_margin_px),
    }


def event_phase(frame_idx: int, state: str, event_id: Optional[int], events_by_id: Dict[int, Dict[str, Any]]) -> str:
    if state != "air" or event_id is None:
        return "ground"
    event = events_by_id.get(int(event_id))
    if not event:
        return "mid-air"
    start = int(event["start_frame"])
    end = int(event["end_frame"])
    if frame_idx == start:
        return "air-start"
    if frame_idx <= start + 5:
        return "pre-air" if frame_idx < start else "air-start"
    if frame_idx >= end - 5:
        return "air-end" if frame_idx < end else "landing"
    return "mid-air"


def source_family(source: str) -> str:
    s = str(source)
    if s.startswith("air_transition_") and "_to_" in s:
        return s.rsplit("_to_", 1)[-1]
    if s.startswith("air_stereo3d_transition") or s == "air_stereo3d_primary" or s == "stereo3d":
        return "stereo3d"
    if s.startswith("air_cam2_transition") or "cam2" in s:
        return "cam2"
    if s.startswith("air_cam1_transition") or "cam1" in s:
        return "cam1"
    if s.startswith("air_bridge_transition") or "bridge" in s:
        return "bridge"
    if "interpolation" in s:
        return "interpolation"
    if "hidden" in s:
        return "hidden"
    if "ground_both" in s:
        return "ground_both"
    return s


def best_air_source(
    stereo_row: Dict[str, Any],
    cam1_obs: Dict[str, Any],
    cam2_obs: Dict[str, Any],
    bridge_row: Dict[str, Any],
    config: PipelineConfig,
) -> Tuple[str, str, Point]:
    if stereo_row.get("stereo_valid") and stereo_row.get("stereo_field_px") is not None:
        return "stereo3d", "stereo valid and reprojection accepted", stereo_row["stereo_field_px"]
    if (
        config.air_use_physical_bridge_without_stereo
        and bridge_row.get("bridge_confidence", 0.0) >= 0.35
        and bridge_row.get("bridge_field_px") is not None
    ):
        return "bridge", "true stereo missing; physical bridge is preferred for court-map position", bridge_row["bridge_field_px"]
    if cam2_obs.get("observation_reliable") and cam2_obs.get("observation_field_px") is not None:
        return "cam2", "stereo/bridge missing; cam2 is reliable same-frame observation", cam2_obs["observation_field_px"]
    if cam1_obs.get("observation_reliable") and cam1_obs.get("observation_field_px") is not None:
        return "cam1", "stereo/cam2 missing; cam1 is reliable same-frame observation", cam1_obs["observation_field_px"]
    if bridge_row.get("bridge_confidence", 0.0) >= 0.35 and bridge_row.get("bridge_field_px") is not None:
        return "bridge", "only bridge has usable support", bridge_row["bridge_field_px"]
    return "hidden", "no reliable stereo, observation, or bridge", None


def source_rejection_reasons(
    selected_family: str,
    stereo_row: Dict[str, Any],
    cam1_obs: Dict[str, Any],
    cam2_obs: Dict[str, Any],
    bridge_row: Dict[str, Any],
) -> Dict[str, str]:
    reasons = {}
    reasons["stereo3d"] = "selected" if selected_family == "stereo3d" else (
        "valid but lower priority decision chose another source" if stereo_row.get("stereo_valid") else stereo_row.get("stereo_reject_reason") or "missing"
    )
    reasons["cam2"] = "selected" if selected_family == "cam2" else (
        "reliable but lower priority decision chose another source" if cam2_obs.get("observation_reliable") else cam2_obs.get("observation_reject_reason") or "missing"
    )
    reasons["cam1"] = "selected" if selected_family == "cam1" else (
        "reliable but lower priority decision chose another source" if cam1_obs.get("observation_reliable") else cam1_obs.get("observation_reject_reason") or "missing"
    )
    reasons["bridge"] = "selected" if selected_family == "bridge" else (
        "available but direct evidence has priority" if bridge_row.get("bridge_field_px") is not None else "missing"
    )
    return reasons


def local_track_stats(fields: Dict[int, Dict[str, Any]], frame_idx: int, frames: range, window: int = 4) -> Dict[str, Any]:
    current = fields[frame_idx]["raw_projected_field_px"]
    valid_near = [
        f
        for f in range(max(frames.start, frame_idx - window), min(frames.stop, frame_idx + window + 1))
        if fields[f]["raw_projected_field_px"] is not None
    ]
    prev_point = None
    next_point = None
    for f in range(frame_idx - 1, frames.start - 1, -1):
        prev_point = fields[f]["raw_projected_field_px"]
        if prev_point is not None:
            break
    for f in range(frame_idx + 1, frames.stop):
        next_point = fields[f]["raw_projected_field_px"]
        if next_point is not None:
            break
    prev_step = distance(prev_point, current)
    next_step = distance(current, next_point)
    finite = [v for v in (prev_step, next_step) if v is not None]
    return {
        "local_track_length": len(valid_near),
        "previous_step_px": None if prev_step is None else round(prev_step, 3),
        "next_step_px": None if next_step is None else round(next_step, 3),
        "local_smoothness_px": None if not finite else round(float(np.mean(np.asarray(finite))), 3),
        "is_isolated": current is not None and len(valid_near) <= 1,
    }


def classify_switch(row: Dict[str, Any], previous_row: Dict[str, Any], best_source: str, config: PipelineConfig) -> Tuple[str, bool, bool, bool]:
    jump = row.get("jump_from_previous_final_px")
    large_jump = jump is not None and float(jump) > config.max_final_step_px
    new_family = source_family(str(row.get("selected_final_source_label", "")))
    prev_family = source_family(str(previous_row.get("selected_final_source_label", "")))
    needs_blend = bool(large_jump and best_source == new_family)
    needs_hold = bool(large_jump and best_source == prev_family)
    if new_family != best_source:
        if best_source == "stereo3d":
            label = "should use 3D primary"
        elif best_source == "cam2":
            label = "should use cam2 primary"
        elif best_source == "bridge":
            label = "should use bridge only as fallback"
        elif best_source == "hidden":
            label = "should hide because no reliable source exists"
        else:
            label = "wrong target source"
    elif needs_blend:
        label = "needs short blend"
    elif needs_hold:
        label = "needs short hold"
    elif large_jump:
        label = "good switch with large geometry jump"
    elif new_family == prev_family:
        label = "not a switch"
    else:
        label = "good switch"
    return label, large_jump, needs_blend, needs_hold


def compute_fusion_diagnosis(
    *,
    output_dir: Path,
    frames: range,
    config: PipelineConfig,
    video_info: Dict[str, VideoInfo],
    court_hw: Tuple[int, int],
    events: List[Dict[str, Any]],
    states: Dict[int, str],
    event_by_frame: Dict[int, Optional[int]],
    cam1_detections: Dict[int, Dict[str, Any]],
    cam2_detections: Dict[int, Dict[str, Any]],
    cam1_fields: Dict[int, Dict[str, Any]],
    cam2_fields: Dict[int, Dict[str, Any]],
    cam1_observations: Dict[int, Dict[str, Any]],
    cam2_observations: Dict[int, Dict[str, Any]],
    stereo_records: Dict[int, Dict[str, Any]],
    bridge_records: Dict[int, Dict[str, Any]],
    fusion_records: List[Dict[str, Any]],
    camera_infos: Dict[int, Any],
) -> Dict[str, Any]:
    diagnosis_dir = output_dir.parent / "debug_outputs" / "fusion_diagnosis"
    diagnosis_dir.mkdir(parents=True, exist_ok=True)
    events_by_id = {int(e["event_id"]): e for e in events}
    fusion_by_frame = {int(r["frame_idx"]): r for r in fusion_records}
    previous_final: Point = None
    previous_source = ""
    previous_by_source: Dict[str, Point] = {}

    frame_rows: List[Dict[str, Any]] = []
    stereo_rows: List[Dict[str, Any]] = []
    observation_rows: List[Dict[str, Any]] = []
    bridge_rows: List[Dict[str, Any]] = []
    source_switch_rows: List[Dict[str, Any]] = []

    for f in frames:
        fusion = fusion_by_frame[f]
        final_point = parse_point(fusion.get("final_field_px"))
        cam1_point = cam1_fields[f]["raw_projected_field_px"]
        cam2_point = cam2_fields[f]["raw_projected_field_px"]
        stereo_point = stereo_records[f]["stereo_field_px"]
        bridge_point = bridge_records[f]["bridge_field_px"]
        field_disagreement = distance(cam1_point, cam2_point)
        best_source, selected_reason, best_point = best_air_source(stereo_records[f], cam1_observations[f], cam2_observations[f], bridge_records[f], config) if states[f] == "air" else (
            source_family(str(fusion.get("fusion_source"))),
            "ground fusion path; not part of air source priority diagnosis",
            final_point,
        )
        selected_family = source_family(str(fusion.get("fusion_source")))
        fusion_selected_reason = str(fusion.get("selected_source_reason", ""))
        if states[f] == "air" and ("owner_takeover" in fusion_selected_reason or "landing_takeover" in fusion_selected_reason or "tail_observation_gap_interpolation" in fusion_selected_reason or "owner_observation_gap_interpolation" in fusion_selected_reason or "hidden_unanchored_bridge_preferred_over_delay" in fusion_selected_reason):
            best_source = selected_family
            selected_reason = "stereo is gone; stable owner-camera observations or intentional hiding should avoid bridge delay"
            best_point = final_point
        if states[f] == "air" and selected_family == "bridge":
            direct_options: List[Tuple[float, str, Point]] = []
            for source_name, obs in (("cam2", cam2_observations[f]), ("cam1", cam1_observations[f])):
                obs_point = obs.get("observation_field_px") if obs.get("observation_reliable") else None
                bridge_distance = distance(bridge_point, obs_point)
                if obs_point is not None and bridge_distance is not None and bridge_distance > config.bridge_override_distance_px:
                    direct_options.append((distance(previous_final, obs_point) or 0.0, source_name, obs_point))
            if direct_options:
                _, best_source, best_point = min(direct_options, key=lambda item: item[0])
                selected_reason = "stable direct camera evidence is far from selected bridge"
        physical_bridge_intent = (
            config.air_use_physical_bridge_without_stereo
            and states[f] == "air"
            and selected_family == "bridge"
            and not stereo_records[f].get("stereo_valid")
            and "physical_bridge_primary_when_no_true_stereo" in fusion_selected_reason
        )
        hidden_unanchored_intent = (
            states[f] == "air"
            and selected_family == "hidden"
            and "hidden_unanchored_bridge_preferred_over_delay" in fusion_selected_reason
        )
        rejected = source_rejection_reasons(selected_family, stereo_records[f], cam1_observations[f], cam2_observations[f], bridge_records[f])
        jump_previous = distance(previous_final, final_point)
        same_source_previous = previous_by_source.get(selected_family)
        jump_same_source = distance(same_source_previous, final_point)
        previous_frame_row = frame_rows[-1] if frame_rows else None
        source_switch = bool(previous_source and selected_family != previous_source)

        row = {
            "frame_idx": int(f),
            "physical_state": states[f],
            "event_id": event_by_frame.get(f),
            "air_event_id": event_by_frame.get(f),
            "event_phase": fusion.get("air_phase") or event_phase(f, states[f], event_by_frame.get(f), events_by_id),
            "air_phase": fusion.get("air_phase") or event_phase(f, states[f], event_by_frame.get(f), events_by_id),
            "cam1_detection_available": parse_point(cam1_detections.get(f, {}).get("center_undistorted_px")) is not None,
            "cam2_detection_available": parse_point(cam2_detections.get(f, {}).get("center_undistorted_px")) is not None,
            "cam1_candidate_point": point_to_list(cam1_point),
            "cam2_candidate_point": point_to_list(cam2_point),
            "stereo3d_candidate_point": point_to_list(stereo_point),
            "bridge_candidate_point": point_to_list(bridge_point),
            "cam1_projected_field_point": point_to_list(cam1_point),
            "cam2_projected_field_point": point_to_list(cam2_point),
            "field_disagreement_px": None if field_disagreement is None else round(field_disagreement, 3),
            "stereo3d_available": bool(stereo_records[f].get("stereo_valid")),
            "stereo_valid": bool(stereo_records[f].get("stereo_valid")),
            "cam2_reliable": bool(cam2_observations[f].get("observation_reliable")),
            "cam1_reliable": bool(cam1_observations[f].get("observation_reliable")),
            "bridge_reliable": str(fusion.get("bridge_policy_reason", "")).startswith("bridge_used_because") or selected_family == "bridge",
            "stereo3d_field_point": point_to_list(stereo_point),
            "stereo3d_reprojection_error": stereo_records[f].get("reprojection_error_px"),
            "bridge_available": bridge_point is not None,
            "bridge_field_point": point_to_list(bridge_point),
            "one_camera_observation_candidate": point_to_list(cam2_observations[f]["observation_field_px"] if cam2_observations[f]["observation_reliable"] else cam1_observations[f]["observation_field_px"] if cam1_observations[f]["observation_reliable"] else None),
            "chosen_observation_source": "cam2" if cam2_observations[f]["observation_reliable"] else "cam1" if cam1_observations[f]["observation_reliable"] else "none",
            "selected_final_fusion_point": point_to_list(final_point),
            "selected_point": point_to_list(final_point),
            "selected_final_source_label": fusion.get("fusion_source"),
            "selected_source": fusion.get("fusion_source"),
            "selected_source_family": selected_family,
            "candidate_confidence": fusion.get("candidate_confidence"),
            "previous_selected_source_label": previous_source,
            "source_switch_flag": source_switch,
            "source_switch_distance_px": None if jump_previous is None else round(jump_previous, 3),
            "transition_blend_applied": bool(fusion.get("transition_blend_applied")),
            "transition_blend_frames_remaining": fusion.get("transition_blend_frames_remaining"),
            "distance_final_to_cam1_observation_px": None if distance(final_point, cam1_point) is None else round(distance(final_point, cam1_point) or 0.0, 3),
            "distance_final_to_cam2_observation_px": None if distance(final_point, cam2_point) is None else round(distance(final_point, cam2_point) or 0.0, 3),
            "distance_final_to_stereo3d_px": None if distance(final_point, stereo_point) is None else round(distance(final_point, stereo_point) or 0.0, 3),
            "distance_final_to_bridge_px": None if distance(final_point, bridge_point) is None else round(distance(final_point, bridge_point) or 0.0, 3),
            "final_step_px": None if jump_previous is None else round(jump_previous, 3),
            "jump_from_previous_final_px": None if jump_previous is None else round(jump_previous, 3),
            "jump_from_previous_candidate_same_source_px": None if jump_same_source is None else round(jump_same_source, 3),
            "best_evidence_source": best_source,
            "best_evidence_point": point_to_list(best_point),
            "selected_source_won_reason": selected_reason if selected_family == best_source else f"current fusion selected {selected_family}; diagnostic best is {best_source}",
            "rejected_stereo3d_reason": rejected["stereo3d"],
            "rejected_cam2_reason": rejected["cam2"],
            "rejected_cam1_reason": rejected["cam1"],
            "rejected_bridge_reason": rejected["bridge"],
            "rejection_reasons": fusion.get("rejection_reasons"),
            "policy_diagnostics": fusion.get("policy_diagnostics", ""),
            "selected_differs_from_best": selected_family != best_source,
            "valid_stereo_ignored": bool(states[f] == "air" and stereo_records[f].get("stereo_valid") and selected_family != "stereo3d"),
            "reliable_cam2_ignored": bool(states[f] == "air" and cam2_observations[f].get("observation_reliable") and selected_family in {"bridge", "hidden", "none"} and not physical_bridge_intent and not hidden_unanchored_intent),
            "bridge_used_despite_direct_evidence": bool(states[f] == "air" and selected_family == "bridge" and (stereo_records[f].get("stereo_valid") or cam2_observations[f].get("observation_reliable") or cam1_observations[f].get("observation_reliable")) and not physical_bridge_intent),
            "inside_field_but_far_from_reliable_observation": bool(final_point is not None and in_field(final_point, court_hw, 0.0) and cam2_observations[f]["observation_reliable"] and (distance(final_point, cam2_point) or 0.0) > config.bridge_delay_gate_px and not physical_bridge_intent),
            "inside_field_but_far_from_stereo3d": bool(final_point is not None and in_field(final_point, court_hw, 0.0) and stereo_records[f].get("stereo_valid") and (distance(final_point, stereo_point) or 0.0) > config.bridge_delay_gate_px),
            "inside_field_but_far_from_bridge": bool(final_point is not None and in_field(final_point, court_hw, 0.0) and bridge_point is not None and (distance(final_point, bridge_point) or 0.0) > config.bridge_delay_gate_px),
            "plausible_only_by_bounds_but_visually_wrong": bool(final_point is not None and in_field(final_point, court_hw, 0.0) and selected_family != best_source),
        }
        row.update(normalized_point_fields(final_point, court_hw, config, "final"))
        row.update(normalized_point_fields(cam1_point, court_hw, config, "cam1"))
        row.update(normalized_point_fields(cam2_point, court_hw, config, "cam2"))
        row.update(normalized_point_fields(stereo_point, court_hw, config, "stereo3d"))
        row.update(normalized_point_fields(bridge_point, court_hw, config, "bridge"))
        frame_rows.append(row)

        if source_switch and previous_frame_row is not None and states[f] == "air" and previous_frame_row.get("physical_state") == "air":
            classification, large_jump, needs_blend, needs_hold = classify_switch(row, previous_frame_row, best_source, config)
            source_switch_rows.append(
                {
                    "frame_idx": int(f),
                    "event_id": event_by_frame.get(f),
                    "previous_source": previous_source,
                    "new_source": selected_family,
                    "previous_final_point": previous_frame_row.get("selected_final_fusion_point"),
                    "new_final_point": point_to_list(final_point),
                    "jump_distance": row["jump_from_previous_final_px"],
                    "stereo3d_available_before": previous_frame_row.get("stereo3d_available"),
                    "stereo3d_available_after": row["stereo3d_available"],
                    "cam2_available_before": previous_frame_row.get("chosen_observation_source") == "cam2",
                    "cam2_available_after": row["chosen_observation_source"] == "cam2",
                    "bridge_available_before": previous_frame_row.get("bridge_available"),
                    "bridge_available_after": row["bridge_available"],
                    "large_visual_jump": large_jump,
                    "short_interpolation_would_reduce_jump": needs_blend or large_jump,
                    "old_source_should_be_held": needs_hold,
                    "new_source_should_blend_in": needs_blend,
                    "switch_classification": classification,
                    "best_evidence_source": best_source,
                }
            )

        world_xyz = stereo_records[f].get("world_xyz")
        err1 = err2 = None
        if world_xyz is not None:
            p1 = parse_point(cam1_detections.get(f, {}).get("center_undistorted_px"))
            p2 = parse_point(cam2_detections.get(f, {}).get("center_undistorted_px"))
            for point, cam_id, err_name in ((p1, 1, "err1"), (p2, 2, "err2")):
                projected = project_world_to_camera(world_xyz, camera_infos[cam_id]) if point is not None else None
                err = distance(projected, point)
                if err_name == "err1":
                    err1 = err
                else:
                    err2 = err
        prev_stereo_point = stereo_rows[-1].get("field_point") if stereo_rows else None
        stereo_motion = distance(parse_point(prev_stereo_point), stereo_point)
        stereo_rows.append(
            {
                "frame_idx": int(f),
                "event_id": event_by_frame.get(f),
                "world_xyz": world_to_list(stereo_records[f].get("world_xyz")),
                "field_point": point_to_list(stereo_point),
                "stereo_source": stereo_records[f].get("stereo_source"),
                "stereo_source_metadata": stereo_records[f].get("stereo_source_metadata"),
                "stereo_confidence_score": stereo_records[f].get("stereo_confidence_score"),
                "stereo_confidence_flag": stereo_records[f].get("stereo_confidence_flag"),
                "stereo_reprojection_warning": stereo_records[f].get("stereo_reprojection_warning"),
                "reprojection_error_cam1_px": None if err1 is None else round(err1, 3),
                "reprojection_error_cam2_px": None if err2 is None else round(err2, 3),
                "reprojection_acceptable": bool(stereo_records[f].get("stereo_valid")),
                "z_height": stereo_records[f].get("height_z"),
                "z_physically_plausible": stereo_records[f].get("height_z") is not None and 0.0 <= float(stereo_records[f]["height_z"]) <= 8.0,
                "motion_from_previous_3d_px": None if stereo_motion is None else round(stereo_motion, 3),
                "motion_plausible": stereo_motion is None or stereo_motion <= config.max_final_step_px,
                "agrees_with_cam2_observation": distance(stereo_point, cam2_point) is not None and (distance(stereo_point, cam2_point) or 0.0) <= config.bridge_delay_gate_px,
                "agrees_with_bridge": distance(stereo_point, bridge_point) is not None and (distance(stereo_point, bridge_point) or 0.0) <= config.bridge_delay_gate_px,
                "should_be_primary": best_source == "stereo3d",
                "should_be_helper": stereo_records[f].get("stereo_valid") and best_source != "stereo3d",
                "should_be_rejected": not bool(stereo_records[f].get("stereo_valid")),
                "reject_reason": stereo_records[f].get("stereo_reject_reason"),
            }
        )

        for camera_id, obs, fields in ((1, cam1_observations[f], cam1_fields), (2, cam2_observations[f], cam2_fields)):
            obs_point = obs["observation_field_px"]
            stats = local_track_stats(fields, f, frames)
            observation_rows.append(
                {
                    "frame_idx": int(f),
                    "event_id": event_by_frame.get(f),
                    "camera_id": f"cam{camera_id}",
                    "detection_available": parse_point((cam1_detections if camera_id == 1 else cam2_detections).get(f, {}).get("center_undistorted_px")) is not None,
                    "field_point": point_to_list(obs_point),
                    **stats,
                    "inside_field_with_margin": in_field(obs_point, court_hw, config.air_observation_margin_px if states[f] == "air" else config.field_margin_px),
                    "physically_plausible": obs.get("observation_reliable"),
                    "agrees_with_current_trajectory": distance(obs_point, previous_final) is not None and (distance(obs_point, previous_final) or 0.0) <= config.max_final_step_px,
                    "should_be_primary": best_source == f"cam{camera_id}",
                    "should_be_helper": bool(obs.get("observation_reliable")) and best_source not in {f"cam{camera_id}", "hidden"},
                    "should_be_rejected_as_false_positive": not bool(obs.get("observation_reliable")),
                    "reject_reason": obs.get("observation_reject_reason"),
                    "final_ignores_reliable_observation": bool(obs.get("observation_reliable") and selected_family not in {f"cam{camera_id}", "stereo3d"} and best_source == f"cam{camera_id}"),
                }
            )

        anchors = bridge_records[f].get("bridge_anchors") or []
        bridge_to_cam2 = distance(bridge_point, cam2_point)
        bridge_to_stereo = distance(bridge_point, stereo_point)
        bridge_rows.append(
            {
                "frame_idx": int(f),
                "event_id": event_by_frame.get(f),
                "bridge_available": bridge_point is not None,
                "bridge_field_point": point_to_list(bridge_point),
                "bridge_confidence": bridge_records[f].get("bridge_confidence"),
                "bridge_source": bridge_records[f].get("bridge_source"),
                "nearest_anchor_distance_frames": bridge_records[f].get("nearest_anchor_distance_frames"),
                "nearest_anchor_source": bridge_records[f].get("nearest_anchor_source"),
                "bridge_corrected_by_mono": bridge_records[f].get("bridge_corrected_by_mono"),
                "bridge_anchor_quality": bridge_records[f].get("bridge_anchor_quality"),
                "bridge_stale": bridge_records[f].get("bridge_stale"),
                "bridge_delayed_risk": bridge_records[f].get("bridge_delayed_risk"),
                "bridge_anchor_reject_counts": bridge_records[f].get("bridge_anchor_reject_counts"),
                "bridge_support_count": bridge_records[f].get("bridge_support_count"),
                "anchor_count": len(anchors),
                "pre_air_ground_anchor": next((a for a in anchors if a.get("role") == "pre_air_ground_anchor"), None),
                "first_air_observation_anchor": next((a for a in anchors if "air_anchor" in str(a.get("role")) or "observation_anchor" in str(a.get("role"))), None),
                "stereo3d_anchor_count": sum(1 for a in anchors if a.get("source") == "stereo3d"),
                "one_camera_observation_anchor_count": sum(1 for a in anchors if a.get("source") in {"cam1", "cam2"}),
                "last_air_observation_anchor": next((a for a in reversed(anchors) if "air_anchor" in str(a.get("role")) or "observation_anchor" in str(a.get("role"))), None),
                "post_air_landing_anchor": next((a for a in anchors if a.get("role") == "post_air_ground_anchor"), None),
                "anchors": anchors,
                "distance_bridge_to_cam2_observation_px": None if bridge_to_cam2 is None else round(bridge_to_cam2, 3),
                "distance_bridge_to_3d_point_px": None if bridge_to_stereo is None else round(bridge_to_stereo, 3),
                "distance_bridge_to_final_fusion_px": None if distance(bridge_point, final_point) is None else round(distance(bridge_point, final_point) or 0.0, 3),
                "bridge_leading_or_lagging_observation": "lagging_or_wrong_anchor" if bridge_to_cam2 is not None and bridge_to_cam2 > config.bridge_delay_gate_px else "aligned_or_unknown",
                "bridge_role_recommendation": "primary" if best_source == "bridge" else "fallback" if bridge_point is not None else "missing",
                "waiting_for_both_cameras_suspected": bool(best_source == "cam2" and bridge_point is not None and selected_family == "bridge"),
                "should_rebuild_using_first_reliable_cam2": bool(bridge_to_cam2 is not None and bridge_to_cam2 > config.bridge_delay_gate_px and cam2_observations[f]["observation_reliable"]),
                "should_use_3d_anchors_when_available": bool(stereo_records[f].get("stereo_valid")),
                "should_only_fill_gap_after_3d_lost": bool(best_source in {"stereo3d", "cam2"} and bridge_point is not None),
            }
        )

        if final_point is not None:
            previous_by_source[selected_family] = final_point
        previous_final = final_point if final_point is not None else previous_final
        previous_source = selected_family

    event_rows: List[Dict[str, Any]] = []
    for event in events:
        event_id = int(event["event_id"])
        subset = [r for r in frame_rows if r.get("event_id") == event_id]
        first = lambda pred: next((int(r["frame_idx"]) for r in subset if pred(r)), None)
        disagreements = [r for r in subset if r.get("field_disagreement_px") not in (None, "") and float(r["field_disagreement_px"]) > config.air_enter_px]
        start = int(event["start_frame"])
        end = int(event["end_frame"])
        first_disagreement = first(lambda r: r.get("field_disagreement_px") not in (None, "") and float(r["field_disagreement_px"]) > config.air_enter_px)
        last_return = next((int(r["frame_idx"]) for r in reversed(subset) if r.get("field_disagreement_px") not in (None, "") and float(r["field_disagreement_px"]) < config.air_exit_px), None)
        final_steps = [float(r["final_step_px"]) for r in subset if r.get("final_step_px") not in (None, "")]
        event_problem_rows = [
            r for r in subset
            if r["selected_differs_from_best"]
            or bool(r.get("valid_stereo_ignored"))
            or bool(r.get("reliable_cam2_ignored"))
            or bool(r.get("bridge_used_despite_direct_evidence"))
            or (r.get("final_step_px") is not None and float(r["final_step_px"]) > config.max_final_step_px)
        ]
        event_rows.append(
            {
                "event_id": event_id,
                "start_frame": start,
                "end_frame": end,
                "duration": int(event["duration_frames"]),
                "why_event_started": f"field disagreement exceeded {config.air_enter_px}px" if first_disagreement is not None else "hysteresis carried from previous evidence",
                "why_event_ended": f"field disagreement returned below {config.air_exit_px}px" if last_return is not None else "end of detected air run",
                "first_frame_both_cameras_disagreed_over_threshold": first_disagreement,
                "first_frame_stereo3d_exists": first(lambda r: r["stereo3d_available"]),
                "first_frame_cam1_observation_exists": first(lambda r: r["cam1_detection_available"]),
                "first_frame_cam2_observation_exists": first(lambda r: r["cam2_detection_available"]),
                "first_frame_any_reliable_one_camera_observation_exists": first(lambda r: r["chosen_observation_source"] in {"cam1", "cam2"}),
                "first_frame_bridge_exists": first(lambda r: r["bridge_available"]),
                "first_frame_final_fusion_visible": first(lambda r: r["selected_final_fusion_point"] is not None),
                "air_start_timing": "correct" if first_disagreement == start else "early" if first_disagreement is not None and start < first_disagreement else "late_or_no_disagreement",
                "air_end_timing": "correct_or_hysteresis" if last_return is None or last_return <= end else "early",
                "disagreement_frames": len(disagreements),
                "selected_differs_from_best_frames": sum(1 for r in subset if r["selected_differs_from_best"]),
                "large_source_switches": sum(1 for s in source_switch_rows if s.get("event_id") == event_id and s.get("large_visual_jump")),
                "stereo_frames": sum(1 for r in subset if r["selected_source_family"] == "stereo3d"),
                "cam2_frames": sum(1 for r in subset if r["selected_source_family"] == "cam2"),
                "cam1_frames": sum(1 for r in subset if r["selected_source_family"] == "cam1"),
                "bridge_frames": sum(1 for r in subset if r["selected_source_family"] == "bridge"),
                "hidden_frames": sum(1 for r in subset if r["selected_source_family"] in {"hidden", "none"}),
                "transition_count": sum(1 for r in subset if bool(r.get("transition_blend_applied"))),
                "valid_stereo_ignored_count": sum(1 for r in subset if bool(r.get("valid_stereo_ignored"))),
                "reliable_cam2_ignored_count": sum(1 for r in subset if bool(r.get("reliable_cam2_ignored"))),
                "bridge_used_despite_direct_evidence_count": sum(1 for r in subset if bool(r.get("bridge_used_despite_direct_evidence"))),
                "max_final_step_px": round(max(final_steps), 3) if final_steps else None,
                "median_final_step_px": round(float(np.median(np.asarray(final_steps, dtype=np.float64))), 3) if final_steps else None,
                "first_bad_frame": None if not event_problem_rows else int(event_problem_rows[0]["frame_idx"]),
                "main_weakness": "none" if not event_problem_rows else "source_switch_or_candidate_reliability",
                "recommended_fix": "inspect_video_only" if not event_problem_rows else "review adaptive candidate gates and transition blend",
                "source_counts": dict(Counter(str(r["selected_source_family"]) for r in subset)),
                "best_source_counts": dict(Counter(str(r["best_evidence_source"]) for r in subset)),
            }
        )

    problem_rows = [
        r
        for r in frame_rows
        if r["selected_differs_from_best"]
        or (r.get("jump_from_previous_final_px") is not None and float(r["jump_from_previous_final_px"]) > config.max_final_step_px)
        or r["inside_field_but_far_from_reliable_observation"]
        or r["plausible_only_by_bounds_but_visually_wrong"]
    ]
    ranked_problem_rows = sorted(
        problem_rows,
        key=lambda r: (
            int(bool(r["selected_differs_from_best"])),
            float(r.get("jump_from_previous_final_px") or 0.0),
            float(r.get("distance_final_to_cam2_observation_px") or 0.0),
        ),
        reverse=True,
    )
    switch_ranked = sorted(source_switch_rows, key=lambda r: float(r.get("jump_distance") or 0.0), reverse=True)
    bad_event_id = None
    if event_rows:
        bad_event_id = max(event_rows, key=lambda e: int(e["selected_differs_from_best_frames"]) + int(e["large_source_switches"]) * 3)["event_id"]
    good_event_id = None
    if len(event_rows) >= 2:
        non_bad_events = [e for e in event_rows if e["event_id"] != bad_event_id]
        if non_bad_events:
            good_event_id = max(
                non_bad_events,
                key=lambda e: (
                    int((e.get("best_source_counts") or {}).get("stereo3d", 0)),
                    -int(e["selected_differs_from_best_frames"]),
                    int(e["duration"]),
                ),
            )["event_id"]

    first_bad_rows = [r for r in frame_rows if r.get("event_id") == bad_event_id]
    first_bad_report: List[Dict[str, Any]] = []
    if first_bad_rows:
        segment_start = first_bad_rows[0]["frame_idx"]
        prev_key = (first_bad_rows[0]["selected_source_family"], first_bad_rows[0]["best_evidence_source"])
        for row, next_row in zip(first_bad_rows, first_bad_rows[1:] + [None]):
            key = (row["selected_source_family"], row["best_evidence_source"])
            if key != prev_key:
                first_bad_report.append(
                    {
                        "event_id": bad_event_id,
                        "segment_start": segment_start,
                        "segment_end": int(row["frame_idx"]) - 1,
                        "selected_source": prev_key[0],
                        "best_evidence_source": prev_key[1],
                    }
                )
                segment_start = row["frame_idx"]
                prev_key = key
            if next_row is None:
                first_bad_report.append(
                    {
                        "event_id": bad_event_id,
                        "segment_start": segment_start,
                        "segment_end": row["frame_idx"],
                        "selected_source": key[0],
                        "best_evidence_source": key[1],
                    }
                )

    comparison_rows: List[Dict[str, Any]] = []
    if bad_event_id is not None:
        for label, eid in (("bad_event", bad_event_id), ("good_event", good_event_id)):
            if eid is None:
                continue
            erow = next((e for e in event_rows if e["event_id"] == eid), None)
            if erow:
                comparison_rows.append(
                    {
                        "comparison_label": label,
                        **erow,
                        "why_it_behaves_that_way": (
                            "3D/cam2/bridge switches disagree more often and bridge/out-of-field evidence dominates"
                            if label == "bad_event"
                            else "stereo3D covers most of the event, so fewer source switches are needed"
                        ),
                    }
                )

    write_csv(diagnosis_dir / "frame_diagnosis.csv", frame_rows)
    write_jsonl(diagnosis_dir / "frame_diagnosis.jsonl", frame_rows)
    write_csv(diagnosis_dir / "event_summary.csv", event_rows)
    write_csv(diagnosis_dir / "source_switches.csv", source_switch_rows)
    write_csv(diagnosis_dir / "stereo3d_diagnosis.csv", stereo_rows)
    write_csv(diagnosis_dir / "single_camera_observation_diagnosis.csv", observation_rows)
    write_csv(diagnosis_dir / "bridge_diagnosis.csv", bridge_rows)
    write_csv(diagnosis_dir / "corrected_bridge_frame_audit.csv", bridge_rows)
    anchor_audit: List[Dict[str, Any]] = []
    seen_anchor_keys: set[Tuple[Any, Any, Any]] = set()
    for row in bridge_rows:
        for anchor in row.get("anchors") or []:
            key = (row.get("event_id"), anchor.get("frame_idx"), anchor.get("source"))
            if key in seen_anchor_keys:
                continue
            seen_anchor_keys.add(key)
            anchor_audit.append(
                {
                    "event_id": row.get("event_id"),
                    "frame_idx": anchor.get("frame_idx"),
                    "source": anchor.get("source"),
                    "role": anchor.get("role"),
                    "field_px": anchor.get("field_px"),
                    "weight": anchor.get("weight"),
                    "confidence": anchor.get("confidence"),
                    "stable_run": anchor.get("stable_run"),
                    "reason": anchor.get("reason"),
                }
            )
    write_csv(diagnosis_dir / "corrected_bridge_anchor_audit.csv", anchor_audit)
    corrected_summary: List[Dict[str, Any]] = []
    for event in events:
        event_id = int(event["event_id"])
        subset = [r for r in bridge_rows if r.get("event_id") == event_id]
        anchors = subset[0].get("anchors") if subset else []
        anchors = anchors or []
        corrected_summary.append(
            {
                "event_id": event_id,
                "start_frame": event.get("start_frame"),
                "end_frame": event.get("end_frame"),
                "corrected_bridge_frames": sum(1 for r in subset if r.get("bridge_available")),
                "bridge_corrected_by_mono_frames": sum(1 for r in subset if r.get("bridge_corrected_by_mono")),
                "bridge_stale_frames": sum(1 for r in subset if r.get("bridge_stale")),
                "cam1_anchor_count": sum(1 for a in anchors if a.get("source") == "cam1"),
                "cam2_anchor_count": sum(1 for a in anchors if a.get("source") == "cam2"),
                "stereo_anchor_count": sum(1 for a in anchors if a.get("source") == "stereo3d"),
                "ground_anchor_count": sum(1 for a in anchors if a.get("source") == "ground"),
            }
        )
    write_csv(diagnosis_dir / "corrected_bridge_window_summary.csv", corrected_summary)
    write_csv(diagnosis_dir / "problem_frames.csv", ranked_problem_rows)
    write_csv(diagnosis_dir / "first_bad_air_event_report.csv", first_bad_report)
    write_csv(diagnosis_dir / "good_vs_bad_event_comparison.csv", comparison_rows)

    total_large_switches = sum(1 for row in source_switch_rows if row.get("large_visual_jump"))
    total_ignored_direct = sum(1 for row in frame_rows if row.get("valid_stereo_ignored") or row.get("reliable_cam2_ignored") or row.get("bridge_used_despite_direct_evidence"))
    if total_large_switches == 0 and total_ignored_direct == 0:
        root_cause_text = "adaptive resolver matched the diagnostic best source per air frame; remaining bridge use is from direct-evidence gaps."
    else:
        root_cause_text = "remaining weakness is source switching or direct-evidence rejection; inspect source_switches.csv and problem_frames.csv."
    summary_lines = [
        "Fusion diagnosis summary",
        f"cam1_resolution={video_info['cam1'].width}x{video_info['cam1'].height}",
        f"cam2_resolution={video_info['cam2'].width}x{video_info['cam2'].height}",
        f"field_width_px={court_hw[1]}",
        f"field_height_px={court_hw[0]}",
        f"field_x_range_approximately_0_to_1850={abs(court_hw[1] - 1850) <= 25}",
        f"processed_frames={len(frame_rows)}",
        f"air_events={len(event_rows)}",
        f"source_switches={len(source_switch_rows)}",
        f"problem_frames={len(ranked_problem_rows)}",
        f"main_root_cause={root_cause_text}",
        "top_10_worst_frames=" + json.dumps([r["frame_idx"] for r in ranked_problem_rows[:10]]),
        "top_10_worst_source_switches=" + json.dumps([{k: r[k] for k in ("frame_idx", "event_id", "previous_source", "new_source", "jump_distance", "switch_classification")} for r in switch_ranked[:10]], ensure_ascii=False),
        "best_source_per_air_event=" + json.dumps({str(e["event_id"]): e["best_source_counts"] for e in event_rows}, ensure_ascii=False),
        "recommended_future_policy=air state from disagreement/evidence; stereo3D primary while reliable; when true stereo is missing use a physical bridge for the court-map point and keep cam2/cam1 as observation evidence; blend source changes for 5-10 frames when jump is large; hide when no reliable physical source exists.",
        "do_not_change=preserve existing ground fusion behavior and the stereo-led second air event behavior.",
    ]
    if comparison_rows:
        summary_lines.append("good_vs_bad=" + json.dumps(comparison_rows, ensure_ascii=False))
        bad = next((r for r in comparison_rows if r.get("comparison_label") == "bad_event"), None)
        good = next((r for r in comparison_rows if r.get("comparison_label") == "good_event"), None)
        if bad and good:
            summary_lines.append(
                "first_vs_second_air_event_comparison="
                + json.dumps(
                    {
                        "why_first_event_bad": "longer event with a long direct-evidence gap, so bridge fills more frames",
                        "why_second_event_good": "shorter event with true stereo near the key air segment and a smoother physical bridge through the remaining no-stereo frames",
                        "what_source_should_dominate_first_event": bad.get("best_source_counts"),
                        "what_source_should_dominate_second_event": good.get("best_source_counts"),
                    },
                    ensure_ascii=False,
                )
            )
    (diagnosis_dir / "diagnosis_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "diagnosis_dir": str(diagnosis_dir),
        "frame_rows": len(frame_rows),
        "event_rows": len(event_rows),
        "source_switch_rows": len(source_switch_rows),
        "problem_rows": len(ranked_problem_rows),
        "bad_event_id": bad_event_id,
        "good_event_id": good_event_id,
    }


def make_field_panel(court_image: np.ndarray, rows_by_frame: Dict[int, Dict[str, Any]], frame_idx: int, config: PipelineConfig) -> np.ndarray:
    panel = court_image.copy()
    start = max(0, frame_idx - config.trail_frames)
    trail = [rows_by_frame[f] for f in range(start, frame_idx + 1) if f in rows_by_frame]

    def draw_field_trail(key: str, color: Tuple[int, int, int], thickness: int) -> None:
        previous_point = None
        for trail_row in trail:
            point = parse_point(trail_row.get(key))
            if point is None:
                previous_point = None
                continue
            if previous_point is not None:
                cv2.line(panel, (int(previous_point[0]), int(previous_point[1])), (int(point[0]), int(point[1])), color, thickness, cv2.LINE_AA)
            previous_point = point

    draw_field_trail("cam1_field_px", (255, 120, 0), 1)
    draw_field_trail("cam2_field_px", (0, 220, 255), 1)
    draw_field_trail("bridge_field_px", (180, 180, 180), 1)
    draw_field_trail("stereo_field_px", (255, 0, 255), 1)
    previous = None
    for row in trail:
        point = parse_point(row.get("final_field_px"))
        if point is not None:
            if previous is not None:
                cv2.line(panel, (int(previous[0]), int(previous[1])), (int(point[0]), int(point[1])), (0, 180, 0), 2, cv2.LINE_AA)
            previous = point
        else:
            previous = None
    row = rows_by_frame.get(frame_idx)
    if row:
        for key, color, radius in (
            ("cam1_field_px", (255, 120, 0), 5),
            ("cam2_field_px", (0, 220, 255), 5),
            ("stereo_field_px", (255, 0, 255), 6),
            ("bridge_field_px", (230, 230, 230), 4),
            ("final_field_px", (0, 255, 0), 8),
        ):
            p = parse_point(row.get(key))
            if p is not None:
                cv2.circle(panel, (int(p[0]), int(p[1])), radius, color, -1, cv2.LINE_AA)
        cv2.putText(panel, f"F{frame_idx} {row['physical_state']} {row['fusion_source']}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(panel, f"F{frame_idx} {row['physical_state']} {row['fusion_source']}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "trail: final green | cam1 blue | cam2 yellow | stereo magenta", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(panel, "trail: final green | cam1 blue | cam2 yellow | stereo magenta", (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def resize_keep(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def draw_video_tracking_trail(
    panel: np.ndarray,
    rows_by_frame: Dict[int, Dict[str, Any]],
    frame_idx: int,
    key: str,
    source_size: Tuple[int, int],
    color: Tuple[int, int, int],
    config: PipelineConfig,
) -> None:
    source_w, source_h = max(1, int(source_size[0])), max(1, int(source_size[1]))
    panel_h, panel_w = panel.shape[:2]
    start = max(0, frame_idx - config.trail_frames)
    previous_point = None
    for trail_frame in range(start, frame_idx + 1):
        row = rows_by_frame.get(trail_frame)
        point = parse_point(row.get(key)) if row else None
        if point is None:
            previous_point = None
            continue
        scaled = (int(point[0] * panel_w / source_w), int(point[1] * panel_h / source_h))
        if previous_point is not None:
            cv2.line(panel, previous_point, scaled, color, 2, cv2.LINE_AA)
        previous_point = scaled
    if previous_point is not None:
        cv2.circle(panel, previous_point, 5, color, -1, cv2.LINE_AA)


def render_video(
    output_path: Path,
    cam1_video: str,
    cam2_video: str,
    rows: List[Dict[str, Any]],
    start_frame: int,
    end_frame: int,
    fps: float,
    config: PipelineConfig,
) -> None:
    court_image = cv2.imread(PATH_COURT)
    if court_image is None:
        fail(f"Court image not readable for rendering: {PATH_COURT}")
    cap1 = cv2.VideoCapture(cam1_video)
    cap2 = cv2.VideoCapture(cam2_video)
    if not cap1.isOpened() or not cap2.isOpened():
        fail("Could not open camera videos for rendering.")
    rows_by_frame = {int(r["frame_idx"]): r for r in rows}
    panel_w, panel_h = 640, 360
    field_w, field_h = 640, 360
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25.0, (panel_w * 2 + field_w, panel_h))
    if not writer.isOpened():
        fail(f"Could not create output video: {output_path}")
    cap1.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_iter = range(start_frame, end_frame + 1)
    if tqdm is not None:
        frame_iter = tqdm(frame_iter, total=end_frame - start_frame + 1, desc="Rendering video", unit="frame")
    for frame_idx in frame_iter:
        ok1, frame1 = cap1.read()
        ok2, frame2 = cap2.read()
        if not ok1 or not ok2:
            break
        left = resize_keep(frame1, panel_w, panel_h)
        right = resize_keep(frame2, panel_w, panel_h)
        field = resize_keep(make_field_panel(court_image, rows_by_frame, frame_idx, config), field_w, field_h)
        cv2.putText(left, f"cam1 {frame_idx}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, f"cam2 {frame_idx}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(np.hstack([left, field, right]))
    cap1.release()
    cap2.release()
    writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final production two-camera futsal ball fusion.")
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument("--render-video", default=True,action="store_true", help="Render fusion_final.mp4.")
    render_group.add_argument("--no-render-video", action="store_true",default=True, help="Skip rendering fusion_final.mp4.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--diagnose-only", action="store_true", help="Write logs/CSVs and skip video rendering.")
    parser.add_argument("--fusion-diagnosis", action="store_true", help="Write detailed source-switch diagnosis artifacts.")
    parser.add_argument(
        "--diagnose-windows",
        default="",
        help="Comma-separated time windows like 00:21-00:32,01:44-01:56 to log source switches and largest steps.",
    )
    parser.add_argument("--post-fusion-reconstruct-air", action="store_true", help="Enable optional post-fusion air-event reconstruction.")
    parser.add_argument("--post-fusion-smooth-air-display", action="store_true", help="Enable optional air-only final display trajectory smoothing.")
    parser.add_argument("--write-post-fusion-reconstruction-debug", action="store_true", help="Write post-fusion reconstruction debug CSVs.")
    parser.add_argument("--output-dir", default=str(Path(PATH_VIDEOS) / "ball_2d_map_fusion" / "final_outputs"))
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    config = PipelineConfig()
    config.post_reconstruct_air_enabled = bool(args.post_fusion_reconstruct_air)
    config.post_smooth_air_display_enabled = bool(args.post_fusion_smooth_air_display)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cam1_video = find_video(1)
    cam2_video = find_video(2)
    info1 = read_video_info(cam1_video)
    info2 = read_video_info(cam2_video)
    start_frame = max(0, int(args.start_frame))
    last_frame = min(info1.frame_count, info2.frame_count) - 1
    end_frame = last_frame if args.end_frame is None else min(int(args.end_frame), last_frame)
    if end_frame < start_frame:
        fail(f"Invalid frame range: {start_frame}-{end_frame}")
    frames = range(start_frame, end_frame + 1)

    detection_files = {1: find_detection_file(1), 2: find_detection_file(2)}
    cam1_detections, cam1_detection_records = load_detection_records(1, detection_files[1])
    cam2_detections, cam2_detection_records = load_detection_records(2, detection_files[2])
    camera_infos = load_camera_infos()
    homographies = load_homographies()
    court_hw = court_shape()

    cam1_tracks = build_camera_tracks(cam1_detections, frames, config)
    cam2_tracks = build_camera_tracks(cam2_detections, frames, config)
    preliminary_cam1_fields = build_field_tracks(cam1_tracks, homographies[1], court_hw, config)
    preliminary_cam2_fields = build_field_tracks(cam2_tracks, homographies[2], court_hw, config)
    states, event_by_frame, events = detect_air_events(preliminary_cam1_fields, preliminary_cam2_fields, frames, config)
    air_mask = {f: states[f] == "air" for f in frames}
    cam1_fields = build_field_tracks(cam1_tracks, homographies[1], court_hw, config, air_mask=air_mask)
    cam2_fields = build_field_tracks(cam2_tracks, homographies[2], court_hw, config, air_mask=air_mask)
    stereo_records = build_stereo_records(cam1_tracks, cam2_tracks, camera_infos, court_hw, frames, config)
    raw_cam1_observations = single_camera_reliability(1, cam1_fields, frames, states, court_hw, config)
    raw_cam2_observations = single_camera_reliability(2, cam2_fields, frames, states, court_hw, config)
    raw_bridge_records = build_bridge_tracks(events, states, raw_cam1_observations, raw_cam2_observations, stereo_records, frames, config)
    before_fusion_records = final_fusion(
        frames,
        states,
        event_by_frame,
        cam1_fields,
        cam2_fields,
        raw_cam1_observations,
        raw_cam2_observations,
        stereo_records,
        raw_bridge_records,
        court_hw,
        config,
    )
    cam1_clean_homography_track = build_clean_homography_track(1, raw_cam1_observations, frames, states, events, court_hw, config)
    cam2_clean_homography_track = build_clean_homography_track(2, raw_cam2_observations, frames, states, events, court_hw, config)
    cam1_observations = cleaned_track_to_observations(1, raw_cam1_observations, cam1_clean_homography_track, frames, states, court_hw, config)
    cam2_observations = cleaned_track_to_observations(2, raw_cam2_observations, cam2_clean_homography_track, frames, states, court_hw, config)
    bridge_records = build_bridge_tracks(events, states, cam1_observations, cam2_observations, stereo_records, frames, config)
    fusion_records = final_fusion(
        frames,
        states,
        event_by_frame,
        cam1_fields,
        cam2_fields,
        cam1_observations,
        cam2_observations,
        stereo_records,
        bridge_records,
        court_hw,
        config,
    )
    pre_post_reconstruction_records = [dict(row) for row in fusion_records]
    post_reconstruction_result = None
    post_smooth_air_result = None
    if config.post_reconstruct_air_enabled:
        post_reconstruction_result = post_fusion_air_event_reconstruction(
            fusion_records,
            events,
            output_dir,
            config,
            str(args.diagnose_windows),
            min(info1.fps, info2.fps),
            bool(args.write_post_fusion_reconstruction_debug or args.diagnose_only or args.fusion_diagnosis),
        )
        fusion_records = post_reconstruction_result[0]
    if config.post_smooth_air_display_enabled:
        post_smooth_air_result = post_fusion_smooth_air_display(
            fusion_records,
            events,
            output_dir,
            config,
            str(args.diagnose_windows),
            min(info1.fps, info2.fps),
            bool(args.write_post_fusion_reconstruction_debug or args.diagnose_only or args.fusion_diagnosis),
        )
        fusion_records = post_smooth_air_result[0]
    event_diagnostics, problem_frames, summary_text = diagnose_events(fusion_records, events)
    write_homography_cleaning_diagnosis(
        output_dir,
        frames,
        events,
        cam1_clean_homography_track,
        cam2_clean_homography_track,
        before_fusion_records,
        fusion_records,
        min(info1.fps, info2.fps),
        str(args.diagnose_windows),
    )
    log_diagnose_windows(fusion_records, min(info1.fps, info2.fps), str(args.diagnose_windows))
    diagnosis_result = None
    if args.diagnose_only or args.fusion_diagnosis:
        diagnosis_result = compute_fusion_diagnosis(
            output_dir=output_dir,
            frames=frames,
            config=config,
            video_info={"cam1": info1, "cam2": info2},
            court_hw=court_hw,
            events=events,
            states=states,
            event_by_frame=event_by_frame,
            cam1_detections=cam1_detections,
            cam2_detections=cam2_detections,
            cam1_fields=cam1_fields,
            cam2_fields=cam2_fields,
            cam1_observations=cam1_observations,
            cam2_observations=cam2_observations,
            stereo_records=stereo_records,
            bridge_records=bridge_records,
            fusion_records=fusion_records,
            camera_infos=camera_infos,
        )

    events_out = []
    for event in events:
        diag = next((d for d in event_diagnostics if d["event_id"] == event["event_id"]), {})
        events_out.append({**event, **{k: v for k, v in diag.items() if k not in event}})

    output_paths = {
        "jsonl": output_dir / "fusion_final.jsonl",
        "csv": output_dir / "fusion_final.csv",
        "debug_csv": output_dir / "fusion_final_debug.csv",
        "pre_post_reconstruct_csv": output_dir / "fusion_final_pre_post_reconstruct.csv",
        "post_reconstructed_csv": output_dir / "fusion_final_post_reconstructed.csv",
        "post_smooth_air_csv": output_dir / "fusion_final_post_smooth_air_display.csv",
        "events_csv": output_dir / "fusion_final_events.csv",
        "problem_frames_csv": output_dir / "fusion_final_problem_frames.csv",
        "summary": output_dir / "fusion_final_summary.txt",
        "video": output_dir / "fusion_final.mp4",
    }
    if config.post_reconstruct_air_enabled:
        write_csv(output_paths["pre_post_reconstruct_csv"], pre_post_reconstruction_records)
        write_csv(output_paths["post_reconstructed_csv"], fusion_records)
    if config.post_smooth_air_display_enabled:
        write_csv(output_paths["post_smooth_air_csv"], fusion_records)
    write_jsonl(output_paths["jsonl"], fusion_records)
    write_csv(output_paths["csv"], fusion_records)
    write_csv(output_paths["debug_csv"], fusion_records)
    write_csv(output_paths["events_csv"], events_out)
    write_csv(output_paths["problem_frames_csv"], problem_frames)
    input_summary = {
        "cam1_video": cam1_video,
        "cam2_video": cam2_video,
        "cam1_detection_file": detection_files[1],
        "cam2_detection_file": detection_files[2],
        "calibration_pickle": PATH_CALIBRATION_MATRIX,
        "homography_pickle": PATH_HOMOGRAPHY_MATRIX,
        "court_image": PATH_COURT,
        "optional_3d_pickle": find_existing_3d_pickle(),
        "frame_range": [start_frame, end_frame],
        "video_info": {"cam1": info1.__dict__, "cam2": info2.__dict__},
        "detection_records_loaded": len(cam1_detection_records) + len(cam2_detection_records),
    }
    output_paths["summary"].write_text(summary_text + "\ninputs_used=" + json.dumps(input_summary, indent=2) + "\n", encoding="utf-8")

    should_render = bool(args.render_video) and not args.diagnose_only
    if not args.render_video and not args.no_render_video and not args.diagnose_only:
        should_render = True
    if should_render:
        render_video(output_paths["video"], cam1_video, cam2_video, fusion_records, start_frame, end_frame, min(info1.fps, info2.fps), config)

    return {
        "output_paths": {k: str(v) for k, v in output_paths.items()},
        "inputs": input_summary,
        "rows": len(fusion_records),
        "expected_rows": end_frame - start_frame + 1,
        "events": events_out,
        "source_counts": dict(Counter(str(r["fusion_source"]) for r in fusion_records)),
        "problem_frames": len(problem_frames),
        "rendered": should_render,
        "diagnosis": diagnosis_result,
        "post_reconstruction": None if post_reconstruction_result is None else post_reconstruction_result[1],
        "post_smooth_air_display": None if post_smooth_air_result is None else post_smooth_air_result[1],
    }


def main() -> None:
    args = parse_args()
    result = run_pipeline(args)
    log(f"rows={result['rows']} expected={result['expected_rows']} events={len(result['events'])}")
    log(f"source_counts={result['source_counts']}")
    log(f"problem_frames={result['problem_frames']}")
    if result["diagnosis"] is not None:
        log(f"diagnosis={result['diagnosis']}")
    if result.get("post_reconstruction") is not None:
        log(f"post_reconstruction={result['post_reconstruction']}")
    if result.get("post_smooth_air_display") is not None:
        log(f"post_smooth_air_display={result['post_smooth_air_display']}")
    log(f"outputs={result['output_paths']}")


if __name__ == "__main__":
    main()
