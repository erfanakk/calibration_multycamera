"""
Minimal per-camera 2D ball track pre-stage for ball_motion_fusion.py.

This reads saved detection PKLs and writes camera-space center tracks in the
same undistorted_newK coordinate convention used by the detection files.
Only short constant-velocity gaps are filled; longer gaps stay missing.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_CAM1_DETECTIONS = "data/detections/detections/detections_cam1_cam1_full.pkl"
DEFAULT_CAM2_DETECTIONS = "data/detections/detections/detections_cam2_cam2_full.pkl"
DEFAULT_CAM1_OUTPUT = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam1.jsonl"
DEFAULT_CAM2_OUTPUT = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam2.jsonl"
DEFAULT_REPORT = "data/videos/ball_2d_map_fusion/ball_tracks_2d_report.json"


def log(message: str) -> None:
    print(f"[BALL-2D-TRACKER] {message}", flush=True)


def parse_detection(value: Any) -> Tuple[Optional[Tuple[float, float]], float]:
    if value is None:
        return None, 0.0
    if isinstance(value, dict):
        confidence = value.get("confidence", value.get("conf", 1.0))
        for key in ("center_undist_newK", "center", "point", "xy"):
            if key in value:
                point, parsed_conf = parse_detection(value.get(key))
                try:
                    conf = float(confidence)
                except (TypeError, ValueError):
                    conf = parsed_conf
                return point, conf if math.isfinite(conf) else parsed_conf
        return None, 0.0
    if not isinstance(value, (tuple, list)):
        return None, 0.0

    # Legacy nested format: [[x, y, w, h, conf]]
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        conf = float(value[0][4]) if len(value[0]) >= 5 and isinstance(value[0][4], (int, float)) else 1.0
        return (float(value[0][0]), float(value[0][1])), conf

    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        conf = float(value[4]) if len(value) >= 5 and isinstance(value[4], (int, float)) else 1.0
        x, y = float(value[0]), float(value[1])
        if math.isfinite(x) and math.isfinite(y):
            return (x, y), conf if math.isfinite(conf) else 1.0
    return None, 0.0


def normalize_detections(frame_dict: Any) -> Dict[int, Tuple[Optional[Tuple[float, float]], float]]:
    out: Dict[int, Tuple[Optional[Tuple[float, float]], float]] = {}
    if not isinstance(frame_dict, dict):
        return out
    for key, value in frame_dict.items():
        try:
            frame_idx = int(key)
        except (TypeError, ValueError):
            continue
        out[frame_idx] = parse_detection(value)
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


def find_detection_file(camera_number: int) -> Optional[str]:
    patterns = [
        f"data/detections/detections/detections_cam{camera_number}_cam{camera_number}_full.pkl",
        f"data/detections/detections/detections_cam{camera_number}_*_full.pkl",
        f"data/videos/detections/detections_cam{camera_number}_*_full.pkl",
    ]
    candidates: List[str] = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern))
    for candidate in sorted(set(candidates), key=os.path.getmtime, reverse=True):
        if detection_file_matches_camera(candidate, camera_number):
            return candidate
    return None


def load_detection_map(camera_number: int, explicit_path: str) -> Tuple[Dict[int, Tuple[Optional[Tuple[float, float]], float]], str, int, int]:
    path = explicit_path.strip() or find_detection_file(camera_number)
    if not path:
        raise FileNotFoundError(f"No detection PKL found for camera {camera_number}.")
    with open(path, "rb") as f:
        payload = pickle.load(f)

    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    detections: Dict[int, Tuple[Optional[Tuple[float, float]], float]] = {}
    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        detections = normalize_detections(payload["detections"])
        frame_range = payload.get("frame_range")
        if isinstance(frame_range, (list, tuple)) and len(frame_range) >= 2:
            try:
                start_frame = int(frame_range[0])
                end_frame = int(frame_range[1])
            except (TypeError, ValueError):
                start_frame = end_frame = None
    elif isinstance(payload, dict):
        merged: Dict[Any, Any] = {}
        cam_blob = payload.get(str(camera_number), {})
        if isinstance(cam_blob, dict):
            for maybe_action_dict in cam_blob.values():
                if isinstance(maybe_action_dict, dict):
                    merged.update(maybe_action_dict)
        detections = normalize_detections(merged)

    if not detections:
        raise RuntimeError(f"Detection file has no usable rows for camera {camera_number}: {path}")
    keys = sorted(detections)
    start = keys[0] if start_frame is None else start_frame
    end = keys[-1] if end_frame is None else end_frame
    return detections, str(path), int(start), int(end)


def point_distance(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def float_list(point: Optional[Sequence[float]]) -> Optional[List[float]]:
    if point is None or len(point) < 2:
        return None
    x, y = float(point[0]), float(point[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [x, y]


def predicted_confidence(gap_age: int, max_gap: int) -> float:
    if max_gap <= 1:
        return 0.15
    t = min(1.0, max(0.0, float(gap_age - 1) / float(max_gap - 1)))
    return float(0.45 + t * (0.15 - 0.45))


def track_camera(
    detections: Dict[int, Tuple[Optional[Tuple[float, float]], float]],
    start_frame: int,
    end_frame: int,
    max_prediction_gap: int,
    max_step_px: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    previous_detected_frame: Optional[int] = None
    previous_detected_point: Optional[Tuple[float, float]] = None
    last_detected_frame: Optional[int] = None
    last_detected_point: Optional[Tuple[float, float]] = None
    velocity: Optional[Tuple[float, float]] = None

    for frame_idx in range(int(start_frame), int(end_frame) + 1):
        detected_point, detected_conf = detections.get(frame_idx, (None, 0.0))
        if detected_point is not None:
            if last_detected_point is not None and last_detected_frame is not None:
                dt = max(1, int(frame_idx) - int(last_detected_frame))
                step = point_distance(last_detected_point, detected_point)
                if step is not None and step <= float(max_step_px) * float(dt):
                    velocity = (
                        (float(detected_point[0]) - float(last_detected_point[0])) / float(dt),
                        (float(detected_point[1]) - float(last_detected_point[1])) / float(dt),
                    )
                    previous_detected_frame = last_detected_frame
                    previous_detected_point = last_detected_point
                else:
                    velocity = None
                    previous_detected_frame = None
                    previous_detected_point = None
            last_detected_frame = int(frame_idx)
            last_detected_point = detected_point
            rows.append(
                {
                    "frame_idx": int(frame_idx),
                    "center_undist_newK": float_list(detected_point),
                    "source": "detected",
                    "confidence": float(max(0.0, min(1.0, detected_conf))),
                    "gap_age": 0,
                }
            )
            continue

        gap_age = int(frame_idx) - int(last_detected_frame) if last_detected_frame is not None else 0
        predicted: Optional[Tuple[float, float]] = None
        if (
            last_detected_point is not None
            and previous_detected_point is not None
            and previous_detected_frame is not None
            and velocity is not None
            and 1 <= gap_age <= int(max_prediction_gap)
        ):
            predicted = (
                float(last_detected_point[0]) + float(velocity[0]) * float(gap_age),
                float(last_detected_point[1]) + float(velocity[1]) * float(gap_age),
            )
            if point_distance(last_detected_point, predicted) is not None and point_distance(last_detected_point, predicted) > float(max_step_px) * float(gap_age):
                predicted = None

        if predicted is not None:
            rows.append(
                {
                    "frame_idx": int(frame_idx),
                    "center_undist_newK": float_list(predicted),
                    "source": "short_gap_predicted",
                    "confidence": predicted_confidence(gap_age, int(max_prediction_gap)),
                    "gap_age": int(gap_age),
                }
            )
        else:
            rows.append(
                {
                    "frame_idx": int(frame_idx),
                    "center_undist_newK": None,
                    "source": "missing",
                    "confidence": 0.0,
                    "gap_age": int(gap_age),
                }
            )
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def process_camera(camera_number: int, explicit_path: str, output_path: str, args: argparse.Namespace) -> Dict[str, Any]:
    detections, detection_path, start_frame, end_frame = load_detection_map(camera_number, explicit_path)
    rows = track_camera(
        detections,
        start_frame,
        end_frame,
        int(args.max_prediction_gap),
        float(args.max_step_px),
    )
    write_jsonl(Path(output_path), rows)
    counts = Counter(str(row.get("source", "missing")) for row in rows)
    return {
        "camera": int(camera_number),
        "input": detection_path,
        "output": output_path,
        "frames": int(len(rows)),
        "source_counts": dict(counts),
        "coverage": float((counts.get("detected", 0) + counts.get("short_gap_predicted", 0)) / max(1, len(rows))),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create short-gap-filled per-camera 2D ball tracks.")
    parser.add_argument("--cam1-detections", default=DEFAULT_CAM1_DETECTIONS)
    parser.add_argument("--cam2-detections", default=DEFAULT_CAM2_DETECTIONS)
    parser.add_argument("--cam1-output-jsonl", default=DEFAULT_CAM1_OUTPUT)
    parser.add_argument("--cam2-output-jsonl", default=DEFAULT_CAM2_OUTPUT)
    parser.add_argument("--output-report", default=DEFAULT_REPORT)
    parser.add_argument("--max-prediction-gap", type=int, default=5)
    parser.add_argument("--max-step-px", type=float, default=180.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cam1 = process_camera(1, args.cam1_detections, args.cam1_output_jsonl, args)
    cam2 = process_camera(2, args.cam2_detections, args.cam2_output_jsonl, args)
    report = {
        "module": "trackBallDetections2D.py",
        "config": {
            "max_prediction_gap": int(args.max_prediction_gap),
            "max_step_px": float(args.max_step_px),
        },
        "cam1": cam1,
        "cam2": cam2,
    }
    write_json(Path(args.output_report), report)
    log(f"cam1 source_counts={cam1['source_counts']}")
    log(f"cam2 source_counts={cam2['source_counts']}")
    log(f"wrote report to {args.output_report}")


if __name__ == "__main__":
    main()
