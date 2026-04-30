"""
Per-camera court-map tracker for range ownership fusion.

This stage is intentionally not a fusion step. It projects each camera's own
2D ball observations onto the court with that camera's homography, rejects
implausible court jumps, fills only short court-map gaps, and writes one
tracked court trajectory per camera for ball_range_ownership_fusion.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ball_motion_fusion import (  # type: ignore
    court_px_distance,
    court_px_to_field_m,
    court_shape_from_image,
    find_latest_detection_file,
    finite_float,
    float_list,
    get_homography_matrix,
    load_detection_map,
    load_homography_infos,
    load_track_2d_map,
    parse_point_2d,
    project_point_to_court_px,
    track_point_for_frame,
)
from utils.config import PATH_HOMOGRAPHY_MATRIX, PATH_VIDEOS  # type: ignore


DEFAULT_OUTPUT_DIR = os.path.join(PATH_VIDEOS, "ball_2d_map_fusion")
DEFAULT_CAM1_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "ball_court_track_cam1.jsonl")
DEFAULT_CAM2_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "ball_court_track_cam2.jsonl")
DEFAULT_REPORT = os.path.join(DEFAULT_OUTPUT_DIR, "ball_court_track_report.json")
DEFAULT_CAM1_TRACK_2D = os.path.join(DEFAULT_OUTPUT_DIR, "ball_tracks_2d_cam1.jsonl")
DEFAULT_CAM2_TRACK_2D = os.path.join(DEFAULT_OUTPUT_DIR, "ball_tracks_2d_cam2.jsonl")
SAMPLE_LIMIT = 10


def log(message: str) -> None:
    print(f"[COURT-MAP-TRACKER] {message}", flush=True)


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


def step_stats(values: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return {
        "count": int(len(clean)),
        "median_px": percentile(clean, 50.0),
        "p90_px": percentile(clean, 90.0),
        "p95_px": percentile(clean, 95.0),
        "max_px": percentile(clean, 100.0),
        "gt_50": int(sum(1 for value in clean if value > 50.0)),
        "gt_80": int(sum(1 for value in clean if value > 80.0)),
        "gt_120": int(sum(1 for value in clean if value > 120.0)),
    }


def point_from_track(
    track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
    allow_short_gap: bool,
) -> Tuple[Optional[Tuple[float, float]], str, float, int, bool]:
    point, source, confidence, gap_age = track_point_for_frame(track_map, int(frame_idx))
    if point is None:
        return None, source, 0.0, int(gap_age), False
    if source == "detected":
        return point, "track_detected", float(confidence), int(gap_age), True
    if source == "short_gap_predicted" and bool(allow_short_gap):
        return point, "track_short_gap_predicted", float(confidence), int(gap_age), True
    return None, source, 0.0, int(gap_age), True


def choose_measurement(
    raw_point: Optional[Tuple[float, float]],
    track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
    args: argparse.Namespace,
) -> Tuple[Optional[Tuple[float, float]], str, float, int, bool, str]:
    track_exists = int(frame_idx) in track_map
    track_source = str(track_map.get(int(frame_idx), {}).get("source", "missing")) if track_exists else "missing"
    if raw_point is not None:
        return raw_point, "raw_detected", 1.0, 0, track_exists, track_source
    track_point, track_measurement_source, track_confidence, gap_age, exists = point_from_track(
        track_map,
        int(frame_idx),
        bool(int(args.allow_short_gap_court_track)),
    )
    if exists:
        track_exists = True
    if track_point is not None:
        return track_point, track_measurement_source, track_confidence, int(gap_age), track_exists, track_source
    if track_source == "short_gap_predicted":
        return None, "track_short_gap_predicted_rejected", 0.0, int(gap_age), track_exists, track_source
    return None, "missing", 0.0, int(gap_age), track_exists, track_source


def frame_range(
    detections: Dict[int, Optional[Tuple[float, float]]],
    track_map: Dict[int, Dict[str, Any]],
    frames_arg: str,
    start_frame: int,
    max_frames: int,
) -> List[int]:
    text = str(frames_arg or "").strip()
    if text:
        frames: List[int] = []
        for chunk in text.split(","):
            part = chunk.strip()
            if not part:
                continue
            if "-" in part:
                lo_text, hi_text = part.split("-", 1)
                lo = int(lo_text.strip())
                hi = int(hi_text.strip())
                if hi < lo:
                    lo, hi = hi, lo
                frames.extend(range(lo, hi + 1))
            else:
                frames.append(int(part))
        return sorted(dict.fromkeys(frames))
    if int(max_frames) > 0:
        return list(range(int(start_frame), int(start_frame) + int(max_frames)))
    keys = set(int(k) for k in detections.keys())
    keys.update(int(k) for k in track_map.keys())
    if not keys:
        return []
    return list(range(min(keys), max(keys) + 1))


def initial_row(
    frame_idx: int,
    camera_number: int,
    raw_point: Optional[Tuple[float, float]],
    track_exists: bool,
    track_source: str,
    measurement_source: str,
    measurement_point: Optional[Tuple[float, float]],
    confidence: float,
    gap_age: int,
    court_px: Optional[Tuple[float, float]],
    field_m: Optional[Tuple[float, float]],
    step_raw_px: Optional[float],
    accepted: bool,
    source: str,
    reject_reason: str,
    trusted_for_fusion: bool,
    measurement_allowed_as_anchor: bool,
    video_track_px: Optional[Tuple[float, float]],
    video_track_source: str,
    video_track_confidence: float,
    video_trail_px: Sequence[Sequence[float]],
    video_track_step_px: Optional[float],
) -> Dict[str, Any]:
    return {
        "frame_idx": int(frame_idx),
        "camera": int(camera_number),
        "raw_detection_exists": bool(raw_point is not None),
        "track_2d_exists": bool(track_exists),
        "track_2d_source": str(track_source),
        "measurement_source": str(measurement_source),
        "measurement_allowed_as_anchor": bool(measurement_allowed_as_anchor),
        "image_point_undist_newK": float_list(measurement_point, 2),
        "raw_court_px": float_list(court_px, 2),
        "raw_field_m": float_list(field_m, 2),
        "tracked_court_px": float_list(court_px if accepted else None, 2),
        "tracked_field_m": float_list(field_m if accepted else None, 2),
        "source": str(source),
        "trusted_for_fusion": bool(trusted_for_fusion),
        "confidence": float(np.clip(float(confidence), 0.0, 1.0)) if accepted else 0.0,
        "video_track_px": float_list(video_track_px, 2),
        "video_track_source": str(video_track_source),
        "video_track_confidence": float(np.clip(float(video_track_confidence), 0.0, 1.0)),
        "video_trail_px": [float_list(point, 2) for point in video_trail_px if float_list(point, 2) is not None],
        "video_trail_len": int(len([point for point in video_trail_px if float_list(point, 2) is not None])),
        "video_track_step_px": finite_float(video_track_step_px),
        "trusted_video_for_air": bool(video_track_px is not None and str(video_track_source) != "missing"),
        "trusted_court_for_ground": bool(trusted_for_fusion),
        "step_raw_px": finite_float(step_raw_px),
        "step_tracked_px": None,
        "reject_reason": str(reject_reason),
        "gap_length": int(gap_age),
    }


def source_from_measurement(measurement_source: str) -> str:
    if measurement_source in {"raw_detected", "track_detected"}:
        return "court_detected"
    if measurement_source == "track_short_gap_predicted":
        return "court_short_gap"
    return "court_hidden"


def measurement_anchor_allowed(measurement_source: str, args: argparse.Namespace) -> bool:
    if measurement_source in {"raw_detected", "track_detected"}:
        return True
    if measurement_source == "track_short_gap_predicted":
        return bool(int(args.allow_short_gap_court_anchor))
    return False


def accept_measurement(
    measurement_source: str,
    court_px: Optional[Tuple[float, float]],
    previous_trusted_px: Optional[Tuple[float, float]],
    previous_trusted_frame: Optional[int],
    frame_idx: int,
    args: argparse.Namespace,
) -> Tuple[bool, Optional[float], str]:
    if court_px is None:
        return False, None, "projection_failed" if measurement_source != "missing" else "missing"
    if measurement_source not in {"raw_detected", "track_detected", "track_short_gap_predicted"}:
        return False, None, "no_measurement"
    step = court_px_distance(previous_trusted_px, court_px)
    if previous_trusted_px is None or previous_trusted_frame is None or step is None:
        return True, step, ""
    frame_gap = max(1, int(frame_idx) - int(previous_trusted_frame))
    if frame_gap > int(args.max_court_gap_fill_frames) and measurement_source in {"raw_detected", "track_detected"}:
        return True, step, "new_segment_after_long_gap"
    source_scale = 2.0 if measurement_source in {"raw_detected", "track_detected"} and frame_gap <= 2 else 1.0
    gate = float(args.max_court_step_px) * max(1.0, min(float(frame_gap), source_scale))
    if float(step) <= gate:
        return True, step, ""
    return False, step, "court_step_rejected"


def fill_short_court_gaps(
    rows: List[Dict[str, Any]],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> int:
    filled = 0
    idx = 0
    n = len(rows)
    while idx < n:
        if parse_point_2d(rows[idx].get("tracked_court_px")) is not None:
            idx += 1
            continue
        gap_start = idx
        while idx < n and parse_point_2d(rows[idx].get("tracked_court_px")) is None:
            idx += 1
        gap_end = idx - 1
        left = gap_start - 1
        right = idx
        if left < 0 or right >= n:
            continue
        left_point = parse_point_2d(rows[left].get("tracked_court_px"))
        right_point = parse_point_2d(rows[right].get("tracked_court_px"))
        if left_point is None or right_point is None:
            continue
        gap_len = int(rows[right]["frame_idx"]) - int(rows[left]["frame_idx"]) - 1
        if gap_len < 1 or gap_len > int(args.max_court_gap_fill_frames):
            continue
        span = max(1, int(rows[right]["frame_idx"]) - int(rows[left]["frame_idx"]))
        direct_step = court_px_distance(left_point, right_point)
        if direct_step is not None and direct_step > float(args.max_court_step_px) * float(span):
            continue
        for fill_idx in range(left + 1, right):
            t = float(int(rows[fill_idx]["frame_idx"]) - int(rows[left]["frame_idx"])) / float(span)
            interp = (
                (1.0 - t) * float(left_point[0]) + t * float(right_point[0]),
                (1.0 - t) * float(left_point[1]) + t * float(right_point[1]),
            )
            left_video = parse_point_2d(rows[left].get("video_track_px"))
            right_video = parse_point_2d(rows[right].get("video_track_px"))
            video_interp = None
            if left_video is not None and right_video is not None:
                video_interp = (
                    (1.0 - t) * float(left_video[0]) + t * float(right_video[0]),
                    (1.0 - t) * float(left_video[1]) + t * float(right_video[1]),
                )
            field_m = court_px_to_field_m(interp, float(args.court_width_m), float(args.court_height_m), court_shape)
            rows[fill_idx]["tracked_court_px"] = float_list(interp, 2)
            rows[fill_idx]["tracked_field_m"] = float_list(field_m, 2)
            rows[fill_idx]["source"] = "court_interpolated"
            rows[fill_idx]["trusted_for_fusion"] = True
            rows[fill_idx]["trusted_court_for_ground"] = True
            rows[fill_idx]["confidence"] = 0.65
            if video_interp is not None and parse_point_2d(rows[fill_idx].get("video_track_px")) is None:
                rows[fill_idx]["video_track_px"] = float_list(video_interp, 2)
                rows[fill_idx]["video_track_source"] = "interpolated"
                rows[fill_idx]["video_track_confidence"] = 0.55
                rows[fill_idx]["trusted_video_for_air"] = True
            rows[fill_idx]["reject_reason"] = ""
            rows[fill_idx]["gap_length"] = int(gap_len)
            filled += 1
    return filled


def gaussian_kernel(half_window: int, sigma: float) -> List[Tuple[int, float]]:
    half = max(0, int(half_window))
    sig = max(1e-6, float(sigma))
    return [(offset, math.exp(-0.5 * (float(offset) / sig) ** 2)) for offset in range(-half, half + 1)]


def smooth_court_tracks(rows: List[Dict[str, Any]], court_shape: Tuple[int, int], args: argparse.Namespace) -> None:
    half = max(0, int(args.court_smooth_half))
    if half <= 0:
        return
    kernel = gaussian_kernel(half, float(args.court_smooth_sigma))
    points = [parse_point_2d(row.get("tracked_court_px")) for row in rows]
    segment_ids: List[int] = []
    current_segment = -1
    previous_valid = False
    previous_frame: Optional[int] = None
    for row, point in zip(rows, points):
        frame_idx = int(row["frame_idx"])
        valid = point is not None
        if valid and (not previous_valid or previous_frame is None or frame_idx != previous_frame + 1):
            current_segment += 1
        segment_ids.append(current_segment if valid else -1)
        previous_valid = valid
        previous_frame = frame_idx

    smoothed: List[Optional[Tuple[float, float]]] = [None] * len(rows)
    for idx, point in enumerate(points):
        if point is None or segment_ids[idx] < 0:
            continue
        sx = sy = sw = 0.0
        for offset, weight in kernel:
            j = idx + offset
            if j < 0 or j >= len(rows) or segment_ids[j] != segment_ids[idx]:
                continue
            other = points[j]
            if other is None:
                continue
            sx += float(other[0]) * float(weight)
            sy += float(other[1]) * float(weight)
            sw += float(weight)
        smoothed[idx] = point if sw <= 0.0 else (sx / sw, sy / sw)

    for idx, point in enumerate(smoothed):
        if point is None:
            continue
        field_m = court_px_to_field_m(point, float(args.court_width_m), float(args.court_height_m), court_shape)
        rows[idx]["tracked_court_px"] = float_list(point, 2)
        rows[idx]["tracked_field_m"] = float_list(field_m, 2)


def attach_tracked_steps(rows: List[Dict[str, Any]]) -> List[float]:
    steps: List[float] = []
    previous: Optional[Tuple[float, float]] = None
    previous_frame: Optional[int] = None
    for row in rows:
        point = parse_point_2d(row.get("tracked_court_px"))
        frame_idx = int(row.get("frame_idx", 0))
        if previous_frame is not None and frame_idx != previous_frame + 1:
            previous = None
            previous_frame = None
        step = court_px_distance(previous, point)
        row["step_tracked_px"] = finite_float(step)
        if step is not None:
            steps.append(float(step))
        if point is not None:
            previous = point
            previous_frame = frame_idx
        else:
            previous = None
            previous_frame = None
    return steps


def process_camera(
    camera_number: int,
    detection_path: str,
    track_path: str,
    output_path: str,
    homography: np.ndarray,
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    detections, resolved_detection_path = load_detection_map(camera_number, detection_path)
    track_map, resolved_track_path = load_track_2d_map(track_path)
    frames = frame_range(detections, track_map, args.frames, args.start_frame, args.max_frames)
    rows: List[Dict[str, Any]] = []
    previous_trusted_px: Optional[Tuple[float, float]] = None
    previous_trusted_frame: Optional[int] = None
    previous_video_point: Optional[Tuple[float, float]] = None
    video_trail: List[Tuple[float, float]] = []
    raw_steps: List[float] = []

    for frame_idx in frames:
        raw_point = detections.get(int(frame_idx))
        measurement_point, measurement_source, confidence, gap_age, track_exists, track_source = choose_measurement(
            raw_point,
            track_map,
            int(frame_idx),
            args,
        )
        court_px = project_point_to_court_px(measurement_point, homography)
        field_m = court_px_to_field_m(court_px, float(args.court_width_m), float(args.court_height_m), court_shape)
        allowed_anchor = measurement_anchor_allowed(measurement_source, args)
        accepted, step_raw, reject_reason = accept_measurement(
            measurement_source,
            court_px,
            previous_trusted_px,
            previous_trusted_frame,
            int(frame_idx),
            args,
        )
        if step_raw is not None:
            raw_steps.append(float(step_raw))
        source = source_from_measurement(measurement_source) if accepted else "court_hidden"
        video_source = "missing"
        if measurement_source in {"raw_detected", "track_detected"}:
            video_source = "detected"
        elif measurement_source == "track_short_gap_predicted":
            video_source = "short_gap_predicted"
        video_step = court_px_distance(previous_video_point, measurement_point)
        if measurement_point is not None:
            video_trail.append(measurement_point)
            max_trail = max(0, int(args.video_trail_len))
            if max_trail > 0:
                video_trail = video_trail[-max_trail:]
            else:
                video_trail = []
            previous_video_point = measurement_point
        trusted_for_fusion = bool(
            accepted
            and (
                measurement_source in {"raw_detected", "track_detected"}
                or (measurement_source == "track_short_gap_predicted" and bool(int(args.allow_short_gap_court_anchor)))
            )
        )
        if accepted and measurement_source in {"raw_detected", "track_detected"}:
            previous_trusted_px = court_px
            previous_trusted_frame = int(frame_idx)
        if accepted and measurement_source == "track_short_gap_predicted" and bool(int(args.allow_short_gap_court_anchor)):
            previous_trusted_px = court_px
            previous_trusted_frame = int(frame_idx)
        rows.append(
            initial_row(
                int(frame_idx),
                int(camera_number),
                raw_point,
                bool(track_exists),
                track_source,
                measurement_source,
                measurement_point,
                confidence,
                gap_age,
                court_px,
                field_m,
                step_raw,
                accepted,
                source,
                "" if accepted and reject_reason == "new_segment_after_long_gap" else reject_reason,
                trusted_for_fusion,
                allowed_anchor,
                measurement_point,
                video_source,
                confidence if measurement_point is not None else 0.0,
                list(video_trail),
                video_step,
            )
        )

    filled = fill_short_court_gaps(rows, court_shape, args)
    smooth_court_tracks(rows, court_shape, args)
    tracked_steps = attach_tracked_steps(rows)
    write_jsonl(output_path, rows)

    source_counts = Counter(str(row.get("source", "court_hidden")) for row in rows)
    measurement_counts = Counter(str(row.get("measurement_source", "missing")) for row in rows)
    video_counts = Counter(str(row.get("video_track_source", "missing")) for row in rows)
    reject_counts = Counter(str(row.get("reject_reason", "")) for row in rows if str(row.get("reject_reason", "")))
    return {
        "camera": int(camera_number),
        "detections": str(resolved_detection_path),
        "track_2d": str(resolved_track_path),
        "output_jsonl": str(output_path),
        "frames": int(len(rows)),
        "source_counts": dict(source_counts),
        "measurement_source_counts": dict(measurement_counts),
        "video_track_source_counts": dict(video_counts),
        "reject_reason_counts": dict(reject_counts),
        "trusted_for_fusion_count": int(sum(1 for row in rows if row.get("trusted_for_fusion"))),
        "tracked_point_count": int(sum(1 for row in rows if parse_point_2d(row.get("tracked_court_px")) is not None)),
        "filled_short_gap_count": int(filled),
        "raw_step_stats_px": step_stats(raw_steps),
        "tracked_step_stats_px": step_stats(tracked_steps),
        "sample_rows": rows[:SAMPLE_LIMIT],
    }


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
    parser = argparse.ArgumentParser(description="Track per-camera court-map ball projections.")
    parser.add_argument("--cam", choices=["cam1", "cam2", "both"], default="both")
    parser.add_argument("--cam1-detections", default="")
    parser.add_argument("--cam2-detections", default="")
    parser.add_argument("--cam1-track-2d", default=DEFAULT_CAM1_TRACK_2D)
    parser.add_argument("--cam2-track-2d", default=DEFAULT_CAM2_TRACK_2D)
    parser.add_argument("--cam1-output-jsonl", default=DEFAULT_CAM1_OUTPUT)
    parser.add_argument("--cam2-output-jsonl", default=DEFAULT_CAM2_OUTPUT)
    parser.add_argument("--output-report", default=DEFAULT_REPORT)
    parser.add_argument("--frames", default="")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--court-width-m", type=float, default=45.0)
    parser.add_argument("--court-height-m", type=float, default=25.5)
    parser.add_argument("--allow-short-gap-court-track", type=int, default=1)
    parser.add_argument("--allow-short-gap-court-anchor", type=int, default=0)
    parser.add_argument("--max-court-step-px", type=float, default=120.0)
    parser.add_argument("--max-court-gap-fill-frames", type=int, default=8)
    parser.add_argument("--court-smooth-half", type=int, default=3)
    parser.add_argument("--court-smooth-sigma", type=float, default=1.2)
    parser.add_argument("--video-trail-len", type=int, default=10)
    args = parser.parse_args()
    if not args.cam1_detections and args.cam in {"cam1", "both"}:
        args.cam1_detections = find_latest_detection_file(1) or ""
    if not args.cam2_detections and args.cam in {"cam2", "both"}:
        args.cam2_detections = find_latest_detection_file(2) or ""
    if args.cam in {"cam1", "both"} and not args.cam1_detections:
        raise FileNotFoundError("No cam1 detection PKL found. Run saveDetections.py for cam1 first.")
    if args.cam in {"cam2", "both"} and not args.cam2_detections:
        raise FileNotFoundError("No cam2 detection PKL found. Run saveDetections.py for cam2 first.")
    return args


def main() -> None:
    args = parse_args()
    court_shape = court_shape_from_image()
    homography_infos = load_homography_infos()
    cam1_homography = get_homography_matrix(homography_infos, 1, 0)
    cam2_homography = get_homography_matrix(homography_infos, 2, 0)
    if args.cam in {"cam1", "both"} and cam1_homography is None:
        raise RuntimeError("Missing cam1 -> court homography.")
    if args.cam in {"cam2", "both"} and cam2_homography is None:
        raise RuntimeError("Missing cam2 -> court homography.")

    report: Dict[str, Any] = {
        "module": "trackPerCameraCourtMap.py",
        "inputs": {
            "homography": PATH_HOMOGRAPHY_MATRIX,
            "court_shape": [int(court_shape[0]), int(court_shape[1])],
            "court_width_m": float(args.court_width_m),
            "court_height_m": float(args.court_height_m),
        },
        "config": {
            "cam": str(args.cam),
            "allow_short_gap_court_track": bool(int(args.allow_short_gap_court_track)),
            "allow_short_gap_court_anchor": bool(int(args.allow_short_gap_court_anchor)),
            "max_court_step_px": float(args.max_court_step_px),
            "max_court_gap_fill_frames": int(args.max_court_gap_fill_frames),
            "court_smooth_half": int(args.court_smooth_half),
            "court_smooth_sigma": float(args.court_smooth_sigma),
        },
    }
    if args.cam in {"cam1", "both"}:
        report["cam1"] = process_camera(
            1,
            args.cam1_detections,
            args.cam1_track_2d,
            args.cam1_output_jsonl,
            cam1_homography,
            court_shape,
            args,
        )
        log(f"cam1 source_counts={report['cam1']['source_counts']}")
    if args.cam in {"cam2", "both"}:
        report["cam2"] = process_camera(
            2,
            args.cam2_detections,
            args.cam2_track_2d,
            args.cam2_output_jsonl,
            cam2_homography,
            court_shape,
            args,
        )
        log(f"cam2 source_counts={report['cam2']['source_counts']}")
    write_report(args.output_report, report)
    log(f"wrote report to {args.output_report}")


if __name__ == "__main__":
    main()
