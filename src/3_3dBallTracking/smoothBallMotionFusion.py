"""
Offline smoother for ball_motion_fusion.py court-map JSONL output.

This post-processes the fused court trajectory with full-video context:
trusted observations anchor the path, weak/predicted/fallback points are
excluded by default, short gaps are interpolated, and a light final Gaussian
pass reduces visible court jitter.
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


DEFAULT_INPUT_JSONL = "data/videos/ball_2d_map_fusion/ball_motion_fused_ownership.jsonl"
DEFAULT_OUTPUT_JSONL = "data/videos/ball_2d_map_fusion/ball_motion_fused_smoothed.jsonl"
DEFAULT_OUTPUT_REPORT = "data/videos/ball_2d_map_fusion/ball_motion_fused_smoothed_report.json"

PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "window_half_frames": 25,
        "min_window_observations": 3,
        "outlier_distance_px": 80.0,
        "max_gap_fill_frames": 50,
        "final_smooth_half": 5,
        "final_smooth_sigma": 2.0,
        "include_predicted_as_weak": 0,
        "include_ground_motion_fallback_as_weak": 0,
        "max_display_gap_fill_frames": 12,
        "hide_long_gap_fill": 1,
        "hide_low_confidence_smoothed": 1,
        "min_smoothed_display_confidence": 0.35,
        "min_observation_confidence": 0.35,
        "min_medium_observation_confidence": 0.45,
    },
    "stable": {
        "window_half_frames": 35,
        "min_window_observations": 4,
        "outlier_distance_px": 60.0,
        "max_gap_fill_frames": 25,
        "final_smooth_half": 7,
        "final_smooth_sigma": 2.5,
        "include_predicted_as_weak": 0,
        "include_ground_motion_fallback_as_weak": 0,
        "max_display_gap_fill_frames": 12,
        "hide_long_gap_fill": 1,
        "hide_low_confidence_smoothed": 1,
        "min_smoothed_display_confidence": 0.35,
        "min_observation_confidence": 0.35,
        "min_medium_observation_confidence": 0.45,
    },
    "strict": {
        "window_half_frames": 45,
        "min_window_observations": 4,
        "outlier_distance_px": 50.0,
        "max_gap_fill_frames": 15,
        "final_smooth_half": 9,
        "final_smooth_sigma": 3.0,
        "include_predicted_as_weak": 0,
        "include_ground_motion_fallback_as_weak": 0,
        "max_display_gap_fill_frames": 12,
        "hide_long_gap_fill": 1,
        "hide_low_confidence_smoothed": 1,
        "min_smoothed_display_confidence": 0.35,
        "min_observation_confidence": 0.35,
        "min_medium_observation_confidence": 0.45,
    },
}


def log(message: str) -> None:
    print(f"[BALL-FUSION-SMOOTHER] {message}")


def parse_point(value: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def float_list(value: Optional[Sequence[float]]) -> Optional[List[float]]:
    if value is None:
        return None
    if len(value) < 2:
        return None
    x = float(value[0])
    y = float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [x, y]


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


def step_stats(points: Sequence[Optional[Tuple[float, float]]]) -> Dict[str, Any]:
    steps: List[float] = []
    for prev, cur in zip(points, points[1:]):
        step = point_distance(prev, cur)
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


def visible_step_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    steps: List[float] = []
    for prev, cur in zip(rows, rows[1:]):
        if not prev.get("trusted_for_display") or not cur.get("trusted_for_display"):
            continue
        step = point_distance(parse_point(prev.get("ball_court_px")), parse_point(cur.get("ball_court_px")))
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


def load_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            try:
                row["frame_idx"] = int(row.get("frame_idx"))
            except (TypeError, ValueError):
                continue
            rows.append(row)
    rows.sort(key=lambda row: int(row["frame_idx"]))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def matching_input_report(input_jsonl: Path) -> Optional[Path]:
    candidate = input_jsonl.with_name(input_jsonl.stem + "_report.json")
    return candidate if candidate.exists() else None


def load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_geometry(args: argparse.Namespace, input_report: Dict[str, Any]) -> Tuple[Tuple[int, int], float, float]:
    shape_blob = input_report.get("inputs", {}).get("court_shape")
    config = input_report.get("config", {})
    court_shape = (int(args.court_height_px), int(args.court_width_px))
    if isinstance(shape_blob, list) and len(shape_blob) >= 2:
        try:
            court_shape = (int(shape_blob[0]), int(shape_blob[1]))
        except (TypeError, ValueError):
            pass
    court_width_m = float(config.get("court_width_m", args.court_width_m))
    court_height_m = float(config.get("court_height_m", args.court_height_m))
    return court_shape, court_width_m, court_height_m


def court_px_to_field_m(
    point_px: Optional[Tuple[float, float]],
    court_shape: Tuple[int, int],
    court_width_m: float,
    court_height_m: float,
) -> Optional[Tuple[float, float]]:
    if point_px is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None
    x_m = float(point_px[0]) * float(court_width_m) / float(w - 1)
    y_m = float(point_px[1]) * float(court_height_m) / float(h - 1)
    if not math.isfinite(x_m) or not math.isfinite(y_m):
        return None
    return x_m, y_m


def reason_has_rejected(row: Dict[str, Any]) -> bool:
    fields = [
        row.get("reason", ""),
        row.get("selection_reason", ""),
        row.get("source_selection_reason", ""),
        row.get("homography_assist_reason", ""),
        row.get("ground_owner_reason", ""),
    ]
    return any("rejected" in str(value).lower() for value in fields)


def reason_contains(row: Dict[str, Any], needle: str) -> bool:
    fields = [
        row.get("reason", ""),
        row.get("selection_reason", ""),
        row.get("source_selection_reason", ""),
        row.get("homography_assist_reason", ""),
        row.get("ground_owner_reason", ""),
        row.get("ground_hidden_reason", ""),
    ]
    lowered = str(needle).lower()
    return any(lowered in str(value).lower() for value in fields)


def row_has_short_gap_track(row: Dict[str, Any]) -> bool:
    if str(row.get("range_ownership_policy", "")) == "sportslabkit_style":
        final_sources = row.get("final_measurement_sources")
        if isinstance(final_sources, list):
            return any(str(source) in {"track_short_gap_predicted", "court_short_gap"} for source in final_sources)
        final_source = str(row.get("final_measurement_source", ""))
        return "track_short_gap_predicted" in final_source or "court_short_gap" in final_source
    return (
        str(row.get("cam1_track_2d_source", "missing")) == "short_gap_predicted"
        or str(row.get("cam2_track_2d_source", "missing")) == "short_gap_predicted"
        or str(row.get("ground_cam1_measurement_source", "missing")) == "track_short_gap_predicted"
        or str(row.get("ground_cam2_measurement_source", "missing")) == "track_short_gap_predicted"
        or str(row.get("air_cam1_measurement_source", "missing")) == "short_gap_predicted"
        or str(row.get("air_cam2_measurement_source", "missing")) == "short_gap_predicted"
        or str(row.get("cam1_measurement_source", "missing")) == "track_short_gap_predicted"
        or str(row.get("cam2_measurement_source", "missing")) == "track_short_gap_predicted"
    )


def observation_weight(row: Dict[str, Any], args: argparse.Namespace, counters: Counter) -> Tuple[Optional[float], str]:
    point = parse_point(row.get("ball_court_px"))
    source = str(row.get("source", "missing"))
    court_source = str(row.get("court_source", ""))
    mode = str(row.get("physical_mode", row.get("mode", "unknown")))
    selected_family = str(row.get("selected_family", "unknown"))
    confidence = float(row.get("confidence") or 0.0)

    if point is None:
        counters["excluded_missing"] += 1
        return None, "missing_point"
    if not bool(row.get("trusted_for_display")):
        counters["excluded_untrusted"] += 1
        return None, "untrusted_for_display"
    if source in {"missing", "stereo_rejected"}:
        counters["excluded_missing"] += 1
        return None, source
    if court_source == "hidden":
        counters["excluded_hidden_court_source"] += 1
        return None, "hidden_court_source"
    if selected_family == "hidden":
        counters["excluded_hidden_family"] += 1
        return None, "hidden_family"
    if source == "predicted_only":
        counters["excluded_predicted"] += 1
        return None, "predicted_excluded"
    if reason_contains(row, "predicted"):
        counters["excluded_predicted_reason"] += 1
        return None, "predicted_reason_excluded"
    if reason_contains(row, "weak_transition_hidden"):
        counters["excluded_weak_transition_hidden"] += 1
        return None, "weak_transition_hidden_excluded"
    if row_has_short_gap_track(row):
        counters["excluded_short_gap_track"] += 1
        return None, "short_gap_track_excluded"
    if selected_family == "ground_owner_homography" and mode == "ground":
        if bool(row.get("ground_used_short_gap_track")):
            counters["excluded_ground_short_gap_track"] += 1
            return None, "ground_short_gap_track_excluded"
        counters["direct_ground_owner_homography_used"] += 1
        return 1.00, "ground_owner_homography"
    if court_source == "range_ownership" and selected_family in {"ground_owner_homography", "overlap_blend"}:
        counters["direct_range_ownership_used"] += 1
        return 1.00 if selected_family == "ground_owner_homography" else 0.95, selected_family
    if confidence < float(args.min_observation_confidence):
        counters["excluded_low_confidence"] += 1
        return None, "low_confidence"
    if reason_has_rejected(row):
        counters["excluded_rejected_reason"] += 1
        return None, "rejected_reason"
    if confidence < float(args.min_medium_observation_confidence):
        counters["excluded_low_confidence"] += 1
        return None, "medium_confidence_floor"

    if selected_family == "air_3d_motion" and mode == "air":
        return 0.90 if source in {"stereo_3d", "air_stereo_3d"} else 0.65, "air_3d_motion"
    if selected_family == "transition_blend" and mode.startswith("transition_"):
        return 0.75, "transition_blend"
    if mode == "ground" and court_source == "motion_3d_fallback":
        counters["excluded_ground_motion_fallback"] += 1
        return None, "ground_motion_fallback_excluded"

    counters["excluded_low_weight_policy"] += 1
    return None, "not_in_trust_policy"


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> Optional[float]:
    pairs = sorted(
        (float(v), max(0.0, float(w)))
        for v, w in zip(values, weights)
        if math.isfinite(float(v)) and math.isfinite(float(w)) and float(w) > 0.0
    )
    if not pairs:
        return None
    total = sum(weight for _value, weight in pairs)
    half = total * 0.5
    accum = 0.0
    for value, weight in pairs:
        accum += weight
        if accum >= half:
            return value
    return pairs[-1][0]


def local_weighted_median(
    observations: Sequence[Optional[Tuple[float, float]]],
    weights: Sequence[float],
    center_idx: int,
    half_window: int,
    min_observations: int,
) -> Optional[Tuple[float, float]]:
    lo = max(0, int(center_idx) - int(half_window))
    hi = min(len(observations), int(center_idx) + int(half_window) + 1)
    xs: List[float] = []
    ys: List[float] = []
    ws: List[float] = []
    for idx in range(lo, hi):
        point = observations[idx]
        weight = float(weights[idx])
        if point is None or weight <= 0.0:
            continue
        xs.append(float(point[0]))
        ys.append(float(point[1]))
        ws.append(weight)
    if len(xs) < int(min_observations):
        return None
    x = weighted_median(xs, ws)
    y = weighted_median(ys, ws)
    if x is None or y is None:
        return None
    return x, y


def smoothing_mode_family(row: Dict[str, Any]) -> str:
    mode = str(row.get("physical_mode", row.get("mode", "unknown")))
    if mode == "ground":
        return "ground"
    if mode == "air":
        return "air"
    if mode.startswith("transition_"):
        return "transition"
    return "unknown"


def smoothing_segment_ids(rows: Sequence[Dict[str, Any]]) -> List[int]:
    ids: List[int] = []
    current_id = -1
    previous_family = None
    for row in rows:
        family = smoothing_mode_family(row)
        if family != previous_family:
            current_id += 1
            previous_family = family
        ids.append(current_id)
    return ids


def local_weighted_median_same_family(
    rows: Sequence[Dict[str, Any]],
    observations: Sequence[Optional[Tuple[float, float]]],
    weights: Sequence[float],
    segment_ids: Sequence[int],
    center_idx: int,
    half_window: int,
    min_observations: int,
) -> Optional[Tuple[float, float]]:
    target_family = smoothing_mode_family(rows[center_idx])
    target_segment = int(segment_ids[center_idx])
    lo = max(0, int(center_idx) - int(half_window))
    hi = min(len(observations), int(center_idx) + int(half_window) + 1)
    xs: List[float] = []
    ys: List[float] = []
    ws: List[float] = []
    for idx in range(lo, hi):
        if smoothing_mode_family(rows[idx]) != target_family:
            continue
        if int(segment_ids[idx]) != target_segment:
            continue
        point = observations[idx]
        weight = float(weights[idx])
        if point is None or weight <= 0.0:
            continue
        xs.append(float(point[0]))
        ys.append(float(point[1]))
        ws.append(weight)
    if len(xs) < int(min_observations):
        return None
    x = weighted_median(xs, ws)
    y = weighted_median(ys, ws)
    if x is None or y is None:
        return None
    return x, y


def nearest_valid_left(points: Sequence[Optional[Tuple[float, float]]], idx: int) -> Optional[int]:
    for pos in range(int(idx), -1, -1):
        if points[pos] is not None:
            return pos
    return None


def nearest_valid_right(points: Sequence[Optional[Tuple[float, float]]], idx: int) -> Optional[int]:
    for pos in range(int(idx), len(points)):
        if points[pos] is not None:
            return pos
    return None


def estimate_velocity(
    points: Sequence[Optional[Tuple[float, float]]],
    frame_idxs: Sequence[int],
    idx: int,
    fallback_other_idx: int,
    direction: int,
) -> Tuple[float, float]:
    other = None
    pos = idx + int(direction)
    while 0 <= pos < len(points):
        if points[pos] is not None:
            other = pos
            break
        pos += int(direction)
    if other is None:
        other = fallback_other_idx
    p0 = points[idx]
    p1 = points[other]
    if p0 is None or p1 is None:
        return 0.0, 0.0
    dt = float(frame_idxs[other] - frame_idxs[idx])
    if abs(dt) < 1e-9:
        return 0.0, 0.0
    return (float(p1[0]) - float(p0[0])) / dt, (float(p1[1]) - float(p0[1])) / dt


def hermite_point(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    m0: Tuple[float, float],
    m1: Tuple[float, float],
    t: float,
    duration: float,
) -> Tuple[float, float]:
    tt = float(t)
    t2 = tt * tt
    t3 = t2 * tt
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + tt
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    x = h00 * p0[0] + h10 * duration * m0[0] + h01 * p1[0] + h11 * duration * m1[0]
    y = h00 * p0[1] + h10 * duration * m0[1] + h01 * p1[1] + h11 * duration * m1[1]
    return float(x), float(y)


def fill_short_gaps(
    points: List[Optional[Tuple[float, float]]],
    frame_idxs: Sequence[int],
    mode_families: Sequence[str],
    segment_ids: Sequence[int],
    max_gap_fill_frames: int,
    outlier_distance_px: float,
    source_labels: List[str],
    gap_flags: List[bool],
    gap_lengths: List[int],
) -> int:
    filled = 0
    idx = 0
    n = len(points)
    while idx < n:
        if points[idx] is not None:
            idx += 1
            continue
        gap_start = idx
        while idx < n and points[idx] is None:
            idx += 1
        gap_end = idx - 1
        left = nearest_valid_left(points, gap_start - 1)
        right = nearest_valid_right(points, gap_end + 1)
        if left is None or right is None:
            continue
        if mode_families[left] != mode_families[right]:
            continue
        if int(segment_ids[left]) != int(segment_ids[right]):
            continue
        gap_len = int(frame_idxs[right] - frame_idxs[left] - 1)
        if gap_len < 1 or gap_len > int(max_gap_fill_frames):
            continue

        p0 = points[left]
        p1 = points[right]
        if p0 is None or p1 is None:
            continue
        duration = max(1.0, float(frame_idxs[right] - frame_idxs[left]))
        m0 = estimate_velocity(points, frame_idxs, left, right, -1)
        m1 = estimate_velocity(points, frame_idxs, right, left, 1)
        for fill_idx in range(left + 1, right):
            t = float(frame_idxs[fill_idx] - frame_idxs[left]) / duration
            hermite = hermite_point(p0, p1, m0, m1, t, duration)
            linear = (
                (1.0 - t) * float(p0[0]) + t * float(p1[0]),
                (1.0 - t) * float(p0[1]) + t * float(p1[1]),
            )
            if point_distance(hermite, linear) is not None and point_distance(hermite, linear) > float(outlier_distance_px):
                points[fill_idx] = linear
            else:
                points[fill_idx] = hermite
            source_labels[fill_idx] = "interpolated_gap"
            gap_flags[fill_idx] = True
            gap_lengths[fill_idx] = int(gap_len)
            filled += 1
    return filled


def gaussian_kernel(half_window: int, sigma: float) -> List[Tuple[int, float]]:
    half = max(0, int(half_window))
    sig = max(1e-6, float(sigma))
    out: List[Tuple[int, float]] = []
    for offset in range(-half, half + 1):
        weight = math.exp(-0.5 * (float(offset) / sig) ** 2)
        out.append((offset, weight))
    return out


def final_gaussian_smooth(
    rows: Sequence[Dict[str, Any]],
    points: Sequence[Optional[Tuple[float, float]]],
    source_labels: List[str],
    args: argparse.Namespace,
    segment_ids: Sequence[int],
) -> Tuple[List[Optional[Tuple[float, float]]], Dict[str, Any]]:
    smoothed: List[Optional[Tuple[float, float]]] = [None] * len(points)
    adaptive_enabled = bool(int(args.adaptive_smoothing))
    kernels = {
        "ground": gaussian_kernel(
            args.ground_final_smooth_half if adaptive_enabled else args.final_smooth_half,
            args.ground_final_smooth_sigma if adaptive_enabled else args.final_smooth_sigma,
        ),
        "air": gaussian_kernel(
            args.air_final_smooth_half if adaptive_enabled else 2,
            args.air_final_smooth_sigma if adaptive_enabled else 1.0,
        ),
        "transition": gaussian_kernel(2, 1.0),
    }
    adaptive_counts: Counter = Counter()
    ground_displacements: List[float] = []
    air_displacements: List[float] = []

    def mode_family(row: Dict[str, Any]) -> str:
        mode = str(row.get("physical_mode", row.get("mode", "unknown")))
        if mode == "ground":
            return "ground"
        if mode == "air":
            return "air"
        if mode.startswith("transition_"):
            return "transition"
        return "unknown"

    for idx, point in enumerate(points):
        if point is None:
            continue
        row = rows[idx]
        family = mode_family(row)
        segment_id = int(segment_ids[idx])
        kernel = kernels.get(family, kernels["transition"])
        sx = 0.0
        sy = 0.0
        sw = 0.0
        for offset, kernel_weight in kernel:
            j = idx + offset
            if j < 0 or j >= len(points):
                continue
            other = points[j]
            if other is None:
                continue
            other_family = mode_family(rows[j])
            if other_family != family:
                continue
            if int(segment_ids[j]) != segment_id:
                continue
            sx += float(other[0]) * float(kernel_weight)
            sy += float(other[1]) * float(kernel_weight)
            sw += float(kernel_weight)
        if sw <= 0.0:
            smoothed[idx] = point
            continue
        candidate = (sx / sw, sy / sw)
        if bool(int(args.preserve_air_motion)) and family == "air" and row.get("selected_family") == "air_3d_motion":
            raw = parse_point(row.get("ball_court_px"))
            if raw is not None:
                candidate = (
                    0.85 * float(raw[0]) + 0.15 * float(candidate[0]),
                    0.85 * float(raw[1]) + 0.15 * float(candidate[1]),
                )
        displacement = point_distance(point, candidate)
        if adaptive_enabled and displacement is not None:
            if family == "ground":
                adaptive_counts["ground_rows"] += 1
                ground_displacements.append(float(displacement))
                max_disp = float(args.max_ground_smoothing_displacement_px)
            elif family == "air":
                adaptive_counts["air_rows"] += 1
                air_displacements.append(float(displacement))
                max_disp = float(args.max_air_smoothing_displacement_px)
            else:
                max_disp = None
            if max_disp is not None and float(displacement) > max_disp and float(displacement) > 1e-9:
                ratio = max_disp / float(displacement)
                candidate = (
                    float(point[0]) + (float(candidate[0]) - float(point[0])) * ratio,
                    float(point[1]) + (float(candidate[1]) - float(point[1])) * ratio,
                )
                if family == "ground":
                    adaptive_counts["ground_clamped_rows"] += 1
                elif family == "air":
                    adaptive_counts["air_clamped_rows"] += 1
        smoothed[idx] = candidate
        if source_labels[idx] == "raw_trusted" and point_distance(point, candidate) is not None and point_distance(point, candidate) > 1e-6:
            source_labels[idx] = "gaussian_final"
    report = {
        "enabled": bool(adaptive_enabled),
        "ground_rows": int(adaptive_counts.get("ground_rows", 0)),
        "air_rows": int(adaptive_counts.get("air_rows", 0)),
        "ground_clamped_rows": int(adaptive_counts.get("ground_clamped_rows", 0)),
        "air_clamped_rows": int(adaptive_counts.get("air_clamped_rows", 0)),
        "mean_ground_displacement_px": float(sum(ground_displacements) / len(ground_displacements)) if ground_displacements else None,
        "p95_ground_displacement_px": percentile(ground_displacements, 95.0),
        "mean_air_displacement_px": float(sum(air_displacements) / len(air_displacements)) if air_displacements else None,
        "p95_air_displacement_px": percentile(air_displacements, 95.0),
    }
    return smoothed, report


def worst_steps(rows: Sequence[Dict[str, Any]], points: Sequence[Optional[Tuple[float, float]]], limit: int = 20) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for prev_idx, cur_idx in zip(range(len(rows) - 1), range(1, len(rows))):
        step = point_distance(points[prev_idx], points[cur_idx])
        if step is None:
            continue
        records.append(
            {
                "prev_frame": int(rows[prev_idx]["frame_idx"]),
                "frame_idx": int(rows[cur_idx]["frame_idx"]),
                "step_px": float(step),
                "prev_source": rows[prev_idx].get("source"),
                "source": rows[cur_idx].get("source"),
                "prev_court_source": rows[prev_idx].get("court_source"),
                "court_source": rows[cur_idx].get("court_source"),
                "prev_mode": rows[prev_idx].get("mode"),
                "mode": rows[cur_idx].get("mode"),
            }
        )
    records.sort(key=lambda item: float(item["step_px"]), reverse=True)
    return records[: int(limit)]


def smooth_rows(rows: List[Dict[str, Any]], args: argparse.Namespace, input_report: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    court_shape, court_width_m, court_height_m = infer_geometry(args, input_report)
    counters: Counter = Counter()
    source_counts = Counter(str(row.get("source", "missing")) for row in rows)

    raw_points = [parse_point(row.get("ball_court_px")) for row in rows]
    frame_idxs = [int(row["frame_idx"]) for row in rows]
    segment_ids = smoothing_segment_ids(rows)
    observations: List[Optional[Tuple[float, float]]] = []
    weights: List[float] = []
    trust_reasons: List[str] = []
    for row in rows:
        weight, trust_reason = observation_weight(row, args, counters)
        point = parse_point(row.get("ball_court_px"))
        if weight is None or point is None:
            observations.append(None)
            weights.append(0.0)
        else:
            observations.append(point)
            weights.append(float(weight))
            counters["trusted_observations"] += 1
        trust_reasons.append(trust_reason)

    consensus: List[Optional[Tuple[float, float]]] = []
    for idx in range(len(rows)):
        family = smoothing_mode_family(rows[idx])
        if family == "air":
            half_window = min(4, int(args.window_half_frames))
            min_observations = min(2, int(args.min_window_observations))
        elif family == "transition":
            half_window = min(2, int(args.window_half_frames))
            min_observations = 1
        else:
            half_window = min(max(3, int(args.final_smooth_half) * 2), int(args.window_half_frames))
            min_observations = min(3, int(args.min_window_observations))
        consensus.append(
            local_weighted_median_same_family(
                rows,
                observations,
                weights,
                segment_ids,
                idx,
                half_window,
                min_observations,
            )
        )

    base_points: List[Optional[Tuple[float, float]]] = [None] * len(rows)
    source_labels: List[str] = ["missing"] * len(rows)
    outlier_flags: List[bool] = [False] * len(rows)
    outlier_distances: List[Optional[float]] = [None] * len(rows)
    gap_flags: List[bool] = [False] * len(rows)
    gap_lengths: List[int] = [0] * len(rows)

    for idx, point in enumerate(observations):
        if point is None:
            continue
        if bool(int(args.preserve_air_motion)) and str(rows[idx].get("mode", "unknown")) == "air":
            base_points[idx] = point
            source_labels[idx] = "raw_trusted"
            continue
        local = consensus[idx]
        distance = point_distance(point, local)
        if distance is not None and distance > float(args.outlier_distance_px):
            outlier_flags[idx] = True
            outlier_distances[idx] = float(distance)
            counters["outliers_rejected"] += 1
            if local is not None:
                base_points[idx] = local
                source_labels[idx] = "median_consensus"
            continue
        base_points[idx] = point
        source_labels[idx] = "raw_trusted"

    gap_filled = fill_short_gaps(
        base_points,
        frame_idxs,
        [smoothing_mode_family(row) for row in rows],
        segment_ids,
        args.max_gap_fill_frames,
        args.outlier_distance_px,
        source_labels,
        gap_flags,
        gap_lengths,
    )
    final_points, adaptive_report = final_gaussian_smooth(rows, base_points, source_labels, args, segment_ids)

    output_rows: List[Dict[str, Any]] = []
    output_points: List[Optional[Tuple[float, float]]] = []
    long_gap_hidden_frames = 0
    low_confidence_hidden_frames = 0
    untrusted_output_hidden_frames = 0
    for idx, row in enumerate(rows):
        out = dict(row)
        raw_court = raw_points[idx]
        raw_field = parse_point(row.get("ball_field_m"))
        final_point = final_points[idx]
        hidden_source = ""

        if (
            final_point is not None
            and bool(int(args.hide_long_gap_fill))
            and gap_flags[idx]
            and int(gap_lengths[idx]) > int(args.max_display_gap_fill_frames)
        ):
            hidden_source = "long_gap_hidden"
            long_gap_hidden_frames += 1

        if final_point is not None and not hidden_source and bool(int(args.hide_low_confidence_smoothed)):
            confidence = float(row.get("confidence") or 0.0)
            weak_direct = 0.0 < float(weights[idx]) <= 0.20
            if weak_direct and confidence < float(args.min_smoothed_display_confidence):
                hidden_source = "low_confidence_hidden"
                low_confidence_hidden_frames += 1

        if final_point is not None and not hidden_source and not bool(row.get("trusted_for_display")):
            hidden_source = "untrusted_output_hidden"
            untrusted_output_hidden_frames += 1

        output_point = None if hidden_source else final_point
        if hidden_source:
            out["trusted_for_display"] = False
            source_labels[idx] = hidden_source
            out["selected_family"] = "hidden"
            out["court_source"] = "hidden"
        elif output_point is None:
            out["trusted_for_display"] = False
            out["selected_family"] = "hidden"
            out["court_source"] = "hidden"
            source_labels[idx] = "missing"

        final_field = court_px_to_field_m(output_point, court_shape, court_width_m, court_height_m)

        out["ball_court_px_raw"] = float_list(raw_court)
        out["ball_field_m_raw"] = float_list(raw_field)
        out["ball_court_px"] = float_list(output_point)
        out["ball_field_m"] = float_list(final_field)
        out["smoothing_source"] = source_labels[idx] if output_point is not None or hidden_source else "missing"
        out["smoothing_used"] = bool(point_distance(raw_court, output_point) is not None and point_distance(raw_court, output_point) > 1e-6)
        out["smoothing_weight"] = float(weights[idx])
        out["smoothing_trust_reason"] = trust_reasons[idx]
        out["smoothing_outlier_rejected"] = bool(outlier_flags[idx])
        out["smoothing_outlier_distance_px"] = outlier_distances[idx]
        out["smoothing_gap_filled"] = bool(gap_flags[idx])
        out["smoothing_gap_length_frames"] = int(gap_lengths[idx])
        out["smoothing_hidden"] = bool(hidden_source)
        out["smoothing_hidden_reason"] = hidden_source
        output_rows.append(out)
        output_points.append(output_point)

    remaining_missing = int(sum(1 for point in output_points if point is None))
    selected_family_counts = Counter(str(row.get("selected_family", "unknown")) for row in output_rows)
    physical_mode_counts = Counter(str(row.get("physical_mode", row.get("mode", "unknown"))) for row in output_rows)
    ground_owner_rows_filtered_by_smoother = sum(
        1
        for before, after in zip(rows, output_rows)
        if str(before.get("selected_family")) == "ground_owner_homography"
        and str(before.get("physical_mode", before.get("mode", "unknown"))) == "ground"
        and bool(before.get("trusted_for_display"))
        and str(after.get("selected_family")) == "hidden"
    )
    air_rows_using_homography_final = sum(
        1
        for row in output_rows
        if str(row.get("physical_mode")) == "air"
        and parse_point(row.get("ball_court_px")) is not None
        and (
            str(row.get("selected_family")) == "ground_owner_homography"
            or "homography" in str(row.get("court_source", ""))
        )
    )
    ground_rows_using_motion_fallback_final = sum(
        1
        for row in output_rows
        if str(row.get("physical_mode")) == "ground"
        and parse_point(row.get("ball_court_px")) is not None
        and str(row.get("court_source")) == "motion_3d_fallback"
    )
    predicted_anchor_count = sum(
        1
        for row, weight in zip(rows, weights)
        if float(weight) > 0.0
        and (
            str(row.get("source")) == "predicted_only"
            or row_has_short_gap_track(row)
            or reason_contains(row, "predicted")
            or reason_contains(row, "weak_transition_hidden")
        )
    )
    report = {
        "preset": str(args.preset),
        "input_jsonl": str(args.input_jsonl),
        "output_jsonl": str(args.output_jsonl),
        "frames": int(len(rows)),
        "trusted_observations": int(counters.get("trusted_observations", 0)),
        "excluded_predicted": int(counters.get("excluded_predicted", 0)),
        "excluded_ground_short_gap_track": int(counters.get("excluded_ground_short_gap_track", 0)),
        "excluded_missing": int(counters.get("excluded_missing", 0)),
        "excluded_hidden_court_source": int(counters.get("excluded_hidden_court_source", 0)),
        "excluded_hidden_family": int(counters.get("excluded_hidden_family", 0)),
        "excluded_short_gap_track": int(counters.get("excluded_short_gap_track", 0)),
        "excluded_predicted_reason": int(counters.get("excluded_predicted_reason", 0)),
        "excluded_weak_transition_hidden": int(counters.get("excluded_weak_transition_hidden", 0)),
        "excluded_low_confidence": int(counters.get("excluded_low_confidence", 0)),
        "excluded_ground_motion_fallback": int(counters.get("excluded_ground_motion_fallback", 0)),
        "excluded_rejected_reason": int(counters.get("excluded_rejected_reason", 0)),
        "outliers_rejected": int(counters.get("outliers_rejected", 0)),
        "gap_filled_frames": int(gap_filled),
        "long_gap_hidden_frames": int(long_gap_hidden_frames),
        "low_confidence_hidden_frames": int(low_confidence_hidden_frames),
        "untrusted_output_hidden_frames": int(untrusted_output_hidden_frames),
        "direct_predicted_observations_used": int(counters.get("direct_predicted_observations_used", 0)),
        "direct_ground_owner_homography_used": int(counters.get("direct_ground_owner_homography_used", 0)),
        "direct_range_ownership_used": int(counters.get("direct_range_ownership_used", 0)),
        "direct_ground_motion_fallback_used": int(counters.get("direct_ground_motion_fallback_used", 0)),
        "remaining_missing": remaining_missing,
        "source_family_counts": dict(selected_family_counts),
        "selected_family_counts": dict(selected_family_counts),
        "physical_mode_counts": dict(physical_mode_counts),
        "air_rows_using_homography_final": int(air_rows_using_homography_final),
        "ground_rows_using_motion_fallback_final": int(ground_rows_using_motion_fallback_final),
        "ground_owner_rows_filtered_by_smoother": int(ground_owner_rows_filtered_by_smoother),
        "transition_blend_count": int(selected_family_counts.get("transition_blend", 0)),
        "hidden_long_gap_count": int(long_gap_hidden_frames),
        "real_observation_only_smoothing": {
            "trusted_real_anchors": int(counters.get("trusted_observations", 0) - predicted_anchor_count),
            "interpolated_short_gaps": int(gap_filled),
            "hidden_long_gaps": int(long_gap_hidden_frames),
            "predicted_anchor_count": int(predicted_anchor_count),
        },
        "trusted_display_count_after": int(
            sum(1 for row in output_rows if row.get("trusted_for_display") and parse_point(row.get("ball_court_px")) is not None)
        ),
        "court_shape": [int(court_shape[0]), int(court_shape[1])],
        "court_width_m": float(court_width_m),
        "court_height_m": float(court_height_m),
        "step_stats_before": step_stats(raw_points),
        "step_stats_after": step_stats(output_points),
        "visible_step_stats_after": visible_step_stats(output_rows),
        "source_counts": dict(source_counts),
        "smoothing_source_counts": dict(Counter(row.get("smoothing_source", "missing") for row in output_rows)),
        "trust_reason_counts": dict(Counter(trust_reasons)),
        "worst_remaining_steps": worst_steps(output_rows, output_points),
        "adaptive_smoothing": adaptive_report,
    }
    return output_rows, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline smoother for ball motion fusion JSONL.")
    parser.add_argument("--input-jsonl", default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-jsonl", default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--output-report", default=DEFAULT_OUTPUT_REPORT)
    parser.add_argument("--preset", choices=sorted(PRESET_DEFAULTS.keys()), default="balanced")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--window-half-frames", type=int, default=None)
    parser.add_argument("--min-window-observations", type=int, default=None)
    parser.add_argument("--outlier-distance-px", type=float, default=None)
    parser.add_argument("--max-gap-fill-frames", type=int, default=None)
    parser.add_argument("--final-smooth-half", type=int, default=None)
    parser.add_argument("--final-smooth-sigma", type=float, default=None)
    parser.add_argument("--include-predicted-as-weak", type=int, default=None)
    parser.add_argument("--include-ground-motion-fallback-as-weak", type=int, default=None)
    parser.add_argument("--preserve-air-motion", type=int, default=1)
    parser.add_argument("--smooth-height", type=int, default=1)
    parser.add_argument("--max-display-gap-fill-frames", type=int, default=None)
    parser.add_argument("--hide-long-gap-fill", type=int, default=None)
    parser.add_argument("--hide-low-confidence-smoothed", type=int, default=None)
    parser.add_argument("--min-smoothed-display-confidence", type=float, default=None)
    parser.add_argument("--min-observation-confidence", type=float, default=None)
    parser.add_argument("--min-medium-observation-confidence", type=float, default=None)
    parser.add_argument("--adaptive-smoothing", type=int, default=0)
    parser.add_argument("--ground-final-smooth-half", type=int, default=3)
    parser.add_argument("--ground-final-smooth-sigma", type=float, default=1.2)
    parser.add_argument("--air-final-smooth-half", type=int, default=5)
    parser.add_argument("--air-final-smooth-sigma", type=float, default=2.0)
    parser.add_argument("--max-ground-smoothing-displacement-px", type=float, default=15.0)
    parser.add_argument("--max-air-smoothing-displacement-px", type=float, default=25.0)
    parser.add_argument("--court-width-m", type=float, default=45.0)
    parser.add_argument("--court-height-m", type=float, default=25.5)
    parser.add_argument("--court-width-px", type=int, default=1840)
    parser.add_argument("--court-height-px", type=int, default=1012)
    args = parser.parse_args()
    apply_preset_defaults(args)
    return args


def apply_preset_defaults(args: argparse.Namespace) -> None:
    defaults = PRESET_DEFAULTS[str(args.preset)]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def main() -> None:
    args = parse_args()
    input_jsonl = Path(args.input_jsonl)
    output_jsonl = Path(args.output_jsonl)
    output_report = Path(args.output_report)
    input_report = load_json(matching_input_report(input_jsonl))
    rows = load_rows(input_jsonl)
    output_rows, report = smooth_rows(rows, args, input_report)
    write_jsonl(output_jsonl, output_rows)
    write_json(output_report, report)
    log(f"read rows={len(rows)} from {input_jsonl}")
    log(f"wrote smoothed rows to {output_jsonl}")
    log(f"wrote report to {output_report}")
    log(f"step_stats_before={report['step_stats_before']}")
    log(f"step_stats_after={report['step_stats_after']}")


if __name__ == "__main__":
    main()
