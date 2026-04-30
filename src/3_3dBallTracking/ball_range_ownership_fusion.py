"""
SportsLabKit-style range/ownership ball fusion.

This is a 2D homography-first alternative to ball_motion_fusion.py:
each camera projects its own real/track candidate to the court, camera
responsibility ranges choose the final source, overlap is blended only when
the cameras agree, and weak rows are hidden for offline interpolation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ball_motion_fusion import (  # type: ignore
    court_px_distance,
    court_px_distance_m,
    court_px_to_field_m,
    court_shape_from_image,
    determine_frames,
    find_latest_detection_file,
    finite_float,
    float_list,
    get_homography_matrix,
    compute_reprojection_errors,
    height_from_world_z,
    infer_height_sign,
    is_in_world_bounds,
    load_camera_info,
    load_detection_map,
    load_homography_infos,
    load_track_2d_map,
    parse_point_2d,
    project_point_to_court_px,
    triangulate_stereo_point,
    track_point_for_frame,
    world_xy_to_court_px,
)
from utils.config import PATH_HOMOGRAPHY_MATRIX, PATH_VIDEOS  # type: ignore


DEFAULT_OUTPUT_DIR = os.path.join(PATH_VIDEOS, "ball_2d_map_fusion")
DEFAULT_OUTPUT_JSONL = os.path.join(DEFAULT_OUTPUT_DIR, "ball_range_ownership_fused.jsonl")
DEFAULT_OUTPUT_REPORT = os.path.join(DEFAULT_OUTPUT_DIR, "ball_range_ownership_fused_report.json")
DEFAULT_DEBUG_JSONL = os.path.join(DEFAULT_OUTPUT_DIR, "range_ownership_decision_debug.jsonl")
SAMPLE_ROWS_LIMIT = 12


@dataclass
class Candidate:
    camera: str
    image_point: Optional[Tuple[float, float]]
    court_px: Tuple[float, float]
    field_m: Tuple[float, float]
    source: str
    confidence: float
    gap_age: int
    trusted_for_fusion: bool = True
    measurement_allowed_as_anchor: bool = True
    court_track_source: str = ""

    @property
    def is_real(self) -> bool:
        return self.source in {"raw_detected", "track_detected", "court_detected"}

    @property
    def is_interpolated(self) -> bool:
        return self.source == "court_interpolated"

    @property
    def is_short_gap(self) -> bool:
        return self.source in {"track_short_gap_predicted", "court_short_gap"}


def log(message: str) -> None:
    print(f"[BALL-RANGE-OWNERSHIP] {message}", flush=True)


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


def stats(values: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return {
        "count": int(len(clean)),
        "median": percentile(clean, 50.0),
        "p90": percentile(clean, 90.0),
        "p95": percentile(clean, 95.0),
        "max": percentile(clean, 100.0),
        "gt_50": int(sum(1 for v in clean if v > 50.0)),
        "gt_80": int(sum(1 for v in clean if v > 80.0)),
        "gt_120": int(sum(1 for v in clean if v > 120.0)),
    }


def step_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    steps: List[float] = []
    for prev, cur in zip(rows, rows[1:]):
        step = court_px_distance(parse_point_2d(prev.get("ball_court_px")), parse_point_2d(cur.get("ball_court_px")))
        if step is not None:
            steps.append(float(step))
    out = stats(steps)
    return {
        "step_count": out["count"],
        "median_px": out["median"],
        "p90_px": out["p90"],
        "p95_px": out["p95"],
        "max_px": out["max"],
        "gt_50": out["gt_50"],
        "gt_80": out["gt_80"],
        "gt_120": out["gt_120"],
    }


def source_final_allowed(candidate: Candidate, allow_short_gap_final: bool) -> bool:
    return (
        (candidate.is_real and candidate.trusted_for_fusion)
        or (candidate.is_interpolated and candidate.trusted_for_fusion)
        or (bool(allow_short_gap_final) and candidate.is_short_gap and candidate.trusted_for_fusion)
    )


def candidate_final_allowed(
    candidate: Candidate,
    args: argparse.Namespace,
    step_px: Optional[float] = None,
) -> bool:
    if candidate.is_real:
        return bool(candidate.trusted_for_fusion)
    if candidate.is_interpolated:
        return bool(candidate.trusted_for_fusion)
    if candidate.is_short_gap and not bool(candidate.trusted_for_fusion):
        return False
    if not candidate.is_short_gap or not bool(int(args.allow_short_gap_track_as_final)):
        return False
    if int(candidate.gap_age) > int(args.short_gap_max_age):
        return False
    if step_px is not None and float(step_px) > float(args.short_gap_max_step_px):
        return False
    return True


def side_owner(side: str, args: argparse.Namespace) -> str:
    side = str(side).lower()
    if str(args.cam1_side).lower() == side:
        return "cam1"
    if str(args.cam2_side).lower() == side:
        return "cam2"
    return "unknown"


def other_camera(camera: str) -> str:
    return "cam2" if camera == "cam1" else "cam1" if camera == "cam2" else "unknown"


def blend_points(points: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    valid = [p for p in points if p is not None]
    if not valid:
        return None
    return (
        float(sum(float(p[0]) for p in valid)) / float(len(valid)),
        float(sum(float(p[1]) for p in valid)) / float(len(valid)),
    )


def candidate_step(
    candidate_px: Optional[Tuple[float, float]],
    previous_px: Optional[Tuple[float, float]],
    frame_gap: Optional[int],
    args: argparse.Namespace,
    *,
    allow_reset_after_long_gap: bool,
    max_step_px: Optional[float] = None,
) -> Tuple[bool, Optional[float]]:
    step = court_px_distance(previous_px, candidate_px)
    if candidate_px is None:
        return False, step
    if previous_px is None or step is None:
        return True, step
    if allow_reset_after_long_gap and frame_gap is not None and int(frame_gap) > int(args.max_gap_frames):
        return True, step
    threshold = float(args.max_step_px if max_step_px is None else max_step_px)
    return float(step) <= threshold, step


def make_candidate(
    camera: str,
    raw_point: Optional[Tuple[float, float]],
    track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
    homography: Optional[np.ndarray],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Tuple[Optional[Candidate], str, int]:
    use_track = bool(int(args.use_2d_track)) and bool(track_map)
    selected_point = raw_point
    source = "raw_detected" if raw_point is not None else "missing"
    confidence = 1.0 if raw_point is not None else 0.0
    gap_age = 0

    if selected_point is None and use_track:
        track_point, track_source, track_confidence, track_gap_age = track_point_for_frame(track_map, int(frame_idx))
        gap_age = int(track_gap_age)
        if track_point is not None and str(track_source) == "detected":
            selected_point = track_point
            source = "track_detected"
            confidence = float(track_confidence)
        elif (
            track_point is not None
            and str(track_source) == "short_gap_predicted"
            and bool(int(args.allow_short_gap_track_as_candidate))
        ):
            selected_point = track_point
            source = "track_short_gap_predicted"
            confidence = float(track_confidence)
        elif str(track_source) == "short_gap_predicted":
            source = "track_short_gap_predicted_rejected"

    if selected_point is None:
        return None, source, gap_age

    court_px = project_point_to_court_px(selected_point, homography)
    field_m = court_px_to_field_m(court_px, float(args.court_width_m), float(args.court_height_m), court_shape)
    if court_px is None or field_m is None:
        return None, f"{source}_projection_failed", gap_age

    return (
        Candidate(
            camera=str(camera),
            image_point=selected_point,
            court_px=court_px,
            field_m=field_m,
            source=source,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            gap_age=gap_age,
        ),
        source,
        gap_age,
    )


def load_court_track_map(path: str) -> Tuple[Dict[int, Dict[str, Any]], str]:
    track_path = str(path or "").strip()
    if not track_path or not os.path.exists(track_path):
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


def make_court_track_candidate(
    camera: str,
    court_track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Tuple[Optional[Candidate], str, int]:
    row = court_track_map.get(int(frame_idx))
    if not isinstance(row, dict):
        return None, "missing", 0
    source = str(row.get("source", "court_hidden"))
    gap_age = int(row.get("gap_length") or 0)
    if source in {"court_hidden", "missing"}:
        return None, source, gap_age
    court_px = parse_point_2d(row.get("tracked_court_px"))
    if court_px is None:
        return None, f"{source}_missing_point", gap_age
    field_m = parse_point_2d(row.get("tracked_field_m"))
    if field_m is None:
        field_m = court_px_to_field_m(court_px, float(args.court_width_m), float(args.court_height_m), court_shape)
    if field_m is None:
        return None, f"{source}_field_failed", gap_age
    try:
        confidence = float(row.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return (
        Candidate(
            camera=str(camera),
            image_point=parse_point_2d(row.get("image_point_undist_newK")),
            court_px=court_px,
            field_m=field_m,
            source=source,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            gap_age=gap_age,
            trusted_for_fusion=bool(row.get("trusted_for_fusion")),
            measurement_allowed_as_anchor=bool(row.get("measurement_allowed_as_anchor")),
            court_track_source=source,
        ),
        source,
        gap_age,
    )


def make_best_candidate(
    camera: str,
    raw_point: Optional[Tuple[float, float]],
    track_map: Dict[int, Dict[str, Any]],
    court_track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
    homography: Optional[np.ndarray],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Tuple[Optional[Candidate], str, int]:
    if bool(int(args.prefer_court_track)) and court_track_map:
        candidate, source, gap_age = make_court_track_candidate(camera, court_track_map, int(frame_idx), court_shape, args)
        if candidate is not None or source not in {"missing"}:
            return candidate, source, gap_age
    return make_candidate(camera, raw_point, track_map, int(frame_idx), homography, court_shape, args)


def agreement_m(
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Optional[float]:
    if cam1 is None or cam2 is None:
        return None
    return court_px_distance_m(cam1.court_px, cam2.court_px, args.court_width_m, args.court_height_m, court_shape)


def raw_homography_state(agreement_value_m: Optional[float], args: argparse.Namespace) -> str:
    if agreement_value_m is None:
        return "unknown"
    if float(agreement_value_m) <= float(args.ground_agreement_m):
        return "ground"
    if float(agreement_value_m) >= float(args.air_disagreement_m):
        return "air_or_parallax"
    return "uncertain"


def classify_homography_state(
    agreement_value_m: Optional[float],
    previous_state: str,
    previous_state_frame: Optional[int],
    frame_idx: int,
    ground_streak: int,
    air_streak: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], str, Optional[int], int, int]:
    raw_state = raw_homography_state(agreement_value_m, args)
    if raw_state == "ground":
        ground_streak += 1
        air_streak = 0
    elif raw_state == "air_or_parallax":
        air_streak += 1
        ground_streak = 0
    else:
        ground_streak = 0
        air_streak = 0

    enabled = bool(int(args.use_homography_disagreement_state))
    if not enabled:
        info = {
            "homography_agreement_m": finite_float(agreement_value_m),
            "homography_state_raw": raw_state,
            "homography_state": "ground",
            "homography_state_reason": "homography_disagreement_state_disabled",
            "air_disagreement_triggered": False,
            "ground_agreement_triggered": False,
        }
        return info, "ground", previous_state_frame, ground_streak, air_streak

    previous = previous_state if previous_state in {"ground", "air", "uncertain", "unknown"} else "unknown"
    state = previous
    reason = raw_state
    air_triggered = False
    ground_triggered = False

    if raw_state == "ground":
        if previous == "air" and ground_streak < int(args.ground_enter_frames):
            state = "air"
            reason = f"ground_hysteresis_wait_{ground_streak}_of_{int(args.ground_enter_frames)}"
        else:
            state = "ground"
            ground_triggered = previous != "ground"
            reason = "ground_agreement"
    elif raw_state == "air_or_parallax":
        if previous == "ground" and air_streak < int(args.air_enter_frames):
            state = "ground"
            reason = f"air_hysteresis_wait_{air_streak}_of_{int(args.air_enter_frames)}"
        elif previous in {"unknown", "uncertain"} and air_streak < int(args.air_enter_frames):
            state = "uncertain"
            reason = f"air_entry_wait_{air_streak}_of_{int(args.air_enter_frames)}"
        else:
            state = "air"
            air_triggered = previous != "air"
            reason = "air_disagreement"
    elif raw_state == "uncertain":
        if previous in {"ground", "air"}:
            state = previous
            reason = f"uncertain_using_previous_{previous}"
        else:
            state = "uncertain"
            reason = "uncertain_no_stable_previous_state"
    else:
        if (
            previous in {"ground", "air"}
            and previous_state_frame is not None
            and int(frame_idx) - int(previous_state_frame) <= int(args.max_gap_frames)
        ):
            state = previous
            reason = f"single_camera_using_recent_previous_{previous}"
        else:
            state = "unknown"
            reason = "homography_state_unknown"

    next_state_frame = int(frame_idx) if state in {"ground", "air"} else previous_state_frame
    info = {
        "homography_agreement_m": finite_float(agreement_value_m),
        "homography_state_raw": raw_state,
        "homography_state": state,
        "homography_state_reason": reason,
        "air_disagreement_triggered": bool(air_triggered),
        "ground_agreement_triggered": bool(ground_triggered),
    }
    return info, state, next_state_frame, ground_streak, air_streak


def ownership_reference_x(
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_owner: str,
    previous_field_m: Optional[Tuple[float, float]],
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Optional[float]:
    previous_candidate = cam1 if previous_owner == "cam1" else cam2 if previous_owner == "cam2" else None
    if previous_candidate is not None:
        return float(previous_candidate.field_m[0])
    if cam1 is not None and cam2 is not None and agreement_value_m is not None and agreement_value_m <= float(args.agreement_threshold_m):
        return 0.5 * (float(cam1.field_m[0]) + float(cam2.field_m[0]))
    if cam1 is not None and cam2 is None:
        return float(cam1.field_m[0])
    if cam2 is not None and cam1 is None:
        return float(cam2.field_m[0])
    if previous_field_m is not None:
        return float(previous_field_m[0])
    if cam1 is not None and cam2 is not None:
        return 0.5 * (float(cam1.field_m[0]) + float(cam2.field_m[0]))
    return None


def ownership_reference_debug(
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_owner: str,
    previous_field_m: Optional[Tuple[float, float]],
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[Optional[float], str]:
    previous_candidate = cam1 if previous_owner == "cam1" else cam2 if previous_owner == "cam2" else None
    if previous_candidate is not None:
        return float(previous_candidate.field_m[0]), f"{previous_owner}_candidate"
    if cam1 is not None and cam2 is not None and agreement_value_m is not None and agreement_value_m <= float(args.agreement_threshold_m):
        return 0.5 * (float(cam1.field_m[0]) + float(cam2.field_m[0])), "average_agree"
    if cam1 is not None and cam2 is None:
        return float(cam1.field_m[0]), "cam1_candidate"
    if cam2 is not None and cam1 is None:
        return float(cam2.field_m[0]), "cam2_candidate"
    if previous_field_m is not None:
        return float(previous_field_m[0]), "previous_final"
    if cam1 is not None and cam2 is not None:
        return 0.5 * (float(cam1.field_m[0]) + float(cam2.field_m[0])), "average_disagree"
    return None, "unknown"


def raw_owner_from_x(x_m: Optional[float], args: argparse.Namespace) -> str:
    if x_m is None or not math.isfinite(float(x_m)):
        return "unknown"
    split = float(args.ownership_split_m)
    overlap_half = max(0.0, float(args.ownership_overlap_m)) * 0.5
    if float(x_m) > split + overlap_half:
        return side_owner("right", args)
    if float(x_m) < split - overlap_half:
        return side_owner("left", args)
    return "overlap"


def candidate_inside_camera_range(candidate: Optional[Candidate], camera: str, args: argparse.Namespace) -> Optional[bool]:
    if candidate is None:
        return None
    x_m = float(candidate.field_m[0])
    split = float(args.ownership_split_m)
    overlap_half = max(0.0, float(args.ownership_overlap_m)) * 0.5
    side = str(args.cam1_side if camera == "cam1" else args.cam2_side).lower()
    if side == "right":
        return bool(x_m >= split - overlap_half)
    if side == "left":
        return bool(x_m <= split + overlap_half)
    return None


def track_debug_info(track_map: Dict[int, Dict[str, Any]], frame_idx: int, use_track: bool) -> Tuple[bool, str]:
    if not bool(use_track) or not track_map:
        return False, "missing"
    row = track_map.get(int(frame_idx))
    if not isinstance(row, dict):
        return False, "missing"
    source = str(row.get("source", "missing"))
    return parse_point_2d(row.get("center_undist_newK")) is not None, source


def camera_debug_payload(
    camera: str,
    raw_point: Optional[Tuple[float, float]],
    track_map: Dict[int, Dict[str, Any]],
    track_frame_idx: int,
    candidate: Optional[Candidate],
    selected_source: str,
    previous_px: Optional[Tuple[float, float]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    track_exists, track_source = track_debug_info(track_map, int(track_frame_idx), bool(int(args.use_2d_track)))
    step = court_px_distance(previous_px, candidate.court_px) if candidate is not None else None
    allowed = bool(candidate is not None and candidate_final_allowed(candidate, args, step))
    reject_reason = ""
    if candidate is None:
        if "projection_failed" in str(selected_source):
            reject_reason = "projection_failed"
        elif str(selected_source) == "track_short_gap_predicted_rejected":
            reject_reason = "short_gap_candidate_disabled"
        else:
            reject_reason = "missing"
    elif not allowed:
        if candidate.is_short_gap and not bool(candidate.trusted_for_fusion):
            reject_reason = "short_gap_not_allowed_as_court_anchor"
        elif candidate.is_short_gap and not bool(int(args.allow_short_gap_track_as_final)):
            reject_reason = "short_gap_not_allowed_as_final"
        elif candidate.is_short_gap and int(candidate.gap_age) > int(args.short_gap_max_age):
            reject_reason = "short_gap_age_rejected"
        elif candidate.is_short_gap and step is not None and float(step) > float(args.short_gap_max_step_px):
            reject_reason = "short_gap_step_rejected"
        else:
            reject_reason = "candidate_not_allowed_as_final"
    elif step is not None and float(step) > float(args.max_step_px):
        reject_reason = "candidate_step_rejected"

    inside_key = f"candidate_inside_{camera}_range"
    return {
        "raw_detection_exists": raw_point is not None,
        "track_exists": bool(track_exists),
        "track_source": str(track_source),
        "selected_candidate_source": str(selected_source if candidate is not None else "missing"),
        "candidate_allowed_as_final": bool(allowed),
        "candidate_trusted_for_fusion": bool(candidate.trusted_for_fusion) if candidate is not None else False,
        "measurement_allowed_as_anchor": bool(candidate.measurement_allowed_as_anchor) if candidate is not None else False,
        "court_track_source": str(candidate.court_track_source) if candidate is not None else "",
        "candidate_court_px": float_list(candidate.court_px if candidate else None, 2),
        "candidate_field_m": float_list(candidate.field_m if candidate else None, 2),
        inside_key: candidate_inside_camera_range(candidate, camera, args),
        "candidate_step_from_prev_px": finite_float(step),
        "candidate_reject_reason": reject_reason,
    }


def make_debug_row(
    frame_idx: int,
    raw_cam1: Optional[Tuple[float, float]],
    raw_cam2: Optional[Tuple[float, float]],
    cam1_track_map: Dict[int, Dict[str, Any]],
    cam2_track_map: Dict[int, Dict[str, Any]],
    cam2_frame_idx: int,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    cam1_source: str,
    cam2_source: str,
    previous_owner_before: str,
    previous_px_before: Optional[Tuple[float, float]],
    owner: str,
    region: str,
    owner_x_m: Optional[float],
    owner_reference: str,
    raw_owner: str,
    agreement_value_m: Optional[float],
    homography_info: Dict[str, Any],
    row: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    selected_point = parse_point_2d(row.get("ball_court_px"))
    selected_field = parse_point_2d(row.get("ball_field_m"))
    debug = {
        "frame_idx": int(frame_idx),
        "cam1": camera_debug_payload(
            "cam1", raw_cam1, cam1_track_map, int(frame_idx), cam1, cam1_source, previous_px_before, args
        ),
        "cam2": camera_debug_payload(
            "cam2", raw_cam2, cam2_track_map, int(cam2_frame_idx), cam2, cam2_source, previous_px_before, args
        ),
        "ownership": {
            "previous_owner": str(previous_owner_before),
            "raw_owner_from_x": str(raw_owner),
            "owner_after_hysteresis": str(owner),
            "ownership_reference": str(owner_reference),
            "ownership_x_m": finite_float(owner_x_m),
            "split_m": float(args.ownership_split_m),
            "overlap_m": float(args.ownership_overlap_m),
            "hysteresis_m": float(args.ownership_hysteresis_m),
            "owner_switched": bool(
                previous_owner_before in {"cam1", "cam2"}
                and owner in {"cam1", "cam2"}
                and previous_owner_before != owner
            ),
            "ownership_region": str(region),
        },
        "agreement": {
            "both_candidates_exist": bool(cam1 is not None and cam2 is not None),
            "agreement_m": finite_float(agreement_value_m),
            "agreement_threshold_m": float(args.agreement_threshold_m),
            "agreement_ok": bool(
                agreement_value_m is not None and float(agreement_value_m) <= float(args.agreement_threshold_m)
            ),
        },
        "homography": dict(homography_info),
        "selection": {
            "source": str(row.get("source", "missing")),
            "selected_camera": "both"
            if row.get("source") == "range_overlap_blend"
            else str(row.get("owner_camera", "none") if row.get("trusted_for_display") else "none"),
            "selected_court_px": float_list(selected_point, 2),
            "selected_field_m": float_list(selected_field, 2),
            "trusted_for_display": bool(row.get("trusted_for_display")),
            "hidden": not bool(row.get("trusted_for_display")),
            "selection_reason": str(row.get("selection_reason", "")),
            "ground_policy": str(row.get("ground_policy_decision", "")),
            "ground_policy_selected": str(row.get("ground_policy_selected", row.get("ground_policy_decision", ""))),
            "cam1_weighted_score": finite_float(row.get("cam1_weighted_score")),
            "cam2_weighted_score": finite_float(row.get("cam2_weighted_score")),
            "weighted_selected_camera": str(row.get("weighted_selected_camera", "")),
            "weighted_selection_reason": str(row.get("weighted_selection_reason", "")),
            "step_px": finite_float(row.get("step_px")),
            "step_gate_px": float(args.max_step_px),
            "nonowner_fallback_used": bool(row.get("source") == "range_nonowner_fallback"),
            "overlap_blend_used": bool(row.get("source") == "range_overlap_blend"),
            "short_gap_final_used": bool(
                any(
                    str(source) in {"track_short_gap_predicted", "court_short_gap"}
                    for source in list(row.get("final_measurement_sources") or [])
                )
            ),
        },
    }
    debug.update(
        {
            "homography_agreement_m": homography_info.get("homography_agreement_m"),
            "homography_state_raw": homography_info.get("homography_state_raw"),
            "homography_state": homography_info.get("homography_state"),
            "homography_state_reason": homography_info.get("homography_state_reason"),
            "air_disagreement_triggered": bool(homography_info.get("air_disagreement_triggered")),
            "ground_agreement_triggered": bool(homography_info.get("ground_agreement_triggered")),
        }
    )
    return debug


def determine_owner(
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_owner: str,
    previous_field_m: Optional[Tuple[float, float]],
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[str, str]:
    x = ownership_reference_x(cam1, cam2, previous_owner, previous_field_m, agreement_value_m, args)
    if x is None or not math.isfinite(float(x)):
        return "unknown", "unknown"

    split = float(args.ownership_split_m)
    overlap_half = max(0.0, float(args.ownership_overlap_m)) * 0.5
    hysteresis = max(0.0, float(args.ownership_hysteresis_m))
    left_boundary = split - overlap_half
    right_boundary = split + overlap_half

    if previous_owner in {"cam1", "cam2"} and left_boundary - hysteresis <= x <= right_boundary + hysteresis:
        region = f"{previous_owner}_range"
        return previous_owner, region
    if x > right_boundary:
        owner = side_owner("right", args)
        return owner, f"{owner}_range" if owner in {"cam1", "cam2"} else "unknown"
    if x < left_boundary:
        owner = side_owner("left", args)
        return owner, f"{owner}_range" if owner in {"cam1", "cam2"} else "unknown"
    return "overlap", "overlap"


def make_output_row(
    frame_idx: int,
    source: str,
    selected_family: str,
    court_source: str,
    ball_court_px: Optional[Tuple[float, float]],
    ball_field_m: Optional[Tuple[float, float]],
    confidence: float,
    trusted: bool,
    reason: str,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner_camera: str,
    previous_owner_camera: str,
    ownership_region: str,
    agreement_value_m: Optional[float],
    step_px: Optional[float],
) -> Dict[str, Any]:
    cam1_source = cam1.source if cam1 is not None else "missing"
    cam2_source = cam2.source if cam2 is not None else "missing"
    final_sources: List[str] = []
    if trusted:
        if source == "range_overlap_blend":
            final_sources = [cam1_source, cam2_source]
        elif owner_camera == "cam1":
            final_sources = [cam1_source]
        elif owner_camera == "cam2":
            final_sources = [cam2_source]
    final_uses_short_gap = any(source_name in {"track_short_gap_predicted", "court_short_gap"} for source_name in final_sources)
    return {
        "frame_idx": int(frame_idx),
        "source": str(source),
        "selected_family": str(selected_family),
        "court_source": str(court_source),
        "ball_court_px": float_list(ball_court_px, 2),
        "ball_field_m": float_list(ball_field_m, 2),
        "ball_world_m": None,
        "height_m": 0.0 if trusted else None,
        "mode": "ground" if trusted else "unknown",
        "physical_mode": "ground" if trusted else "unknown",
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "trusted_for_display": bool(trusted),
        "reason": str(reason),
        "selection_reason": str(reason),
        "source_selection_reason": str(reason),
        "range_ownership_policy": "sportslabkit_style",
        "cam1_center_undist_newK": float_list(cam1.image_point if cam1 else None, 2),
        "cam2_center_undist_newK": float_list(cam2.image_point if cam2 else None, 2),
        "cam1_court_px": float_list(cam1.court_px if cam1 else None, 2),
        "cam2_court_px": float_list(cam2.court_px if cam2 else None, 2),
        "cam1_homography_court_px": float_list(cam1.court_px if cam1 else None, 2),
        "cam2_homography_court_px": float_list(cam2.court_px if cam2 else None, 2),
        "homography_court_px": float_list(ball_court_px, 2),
        "owner_homography_court_px": float_list(ball_court_px, 2),
        "motion_court_px": float_list(ball_court_px, 2),
        "motion_3d_court_px": None,
        "cam1_field_m": float_list(cam1.field_m if cam1 else None, 2),
        "cam2_field_m": float_list(cam2.field_m if cam2 else None, 2),
        "cam1_measurement_source": cam1_source,
        "cam2_measurement_source": cam2_source,
        "final_measurement_source": "|".join(final_sources) if final_sources else "missing",
        "final_measurement_sources": final_sources,
        "ground_cam1_measurement_source": cam1_source,
        "ground_cam2_measurement_source": cam2_source,
        "ground_used_short_gap_track": bool(final_uses_short_gap),
        "owner_camera": str(owner_camera),
        "ground_owner": str(owner_camera),
        "ground_owner_candidate": str(owner_camera),
        "previous_owner_camera": str(previous_owner_camera),
        "ground_owner_previous": str(previous_owner_camera),
        "ownership_region": str(ownership_region),
        "agreement_m": finite_float(agreement_value_m),
        "homography_agreement_m": finite_float(agreement_value_m),
        "step_px": finite_float(step_px),
    }


def hidden_row(
    frame_idx: int,
    reason: str,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner_camera: str,
    previous_owner_camera: str,
    ownership_region: str,
    agreement_value_m: Optional[float],
    step_px: Optional[float],
) -> Dict[str, Any]:
    return make_output_row(
        frame_idx,
        "missing",
        "hidden",
        "hidden",
        None,
        None,
        0.0,
        False,
        reason,
        cam1,
        cam2,
        owner_camera,
        previous_owner_camera,
        ownership_region,
        agreement_value_m,
        step_px,
    )


def attach_homography_state(row: Dict[str, Any], homography_info: Dict[str, Any]) -> None:
    row.update(
        {
            "homography_agreement_m": homography_info.get("homography_agreement_m"),
            "homography_state_raw": homography_info.get("homography_state_raw"),
            "homography_state": homography_info.get("homography_state"),
            "homography_state_reason": homography_info.get("homography_state_reason"),
            "air_disagreement_triggered": bool(homography_info.get("air_disagreement_triggered")),
            "ground_agreement_triggered": bool(homography_info.get("ground_agreement_triggered")),
        }
    )
    if str(homography_info.get("homography_state")) == "air":
        row["mode"] = "air"
        row["physical_mode"] = "air"
        if row.get("height_m") is None:
            row["height_m"] = None


def video_measurement_for_frame(
    raw_point: Optional[Tuple[float, float]],
    track_map: Dict[int, Dict[str, Any]],
    frame_idx: int,
) -> Dict[str, Any]:
    if raw_point is not None:
        return {
            "point": raw_point,
            "source": "raw_detected",
            "track_source": "detected",
            "confidence": 1.0,
            "gap_age": 0,
            "is_real": True,
            "is_short_gap": False,
        }
    point, source, confidence, gap_age = track_point_for_frame(track_map, int(frame_idx))
    if point is None:
        return {
            "point": None,
            "source": "missing",
            "track_source": str(source),
            "confidence": 0.0,
            "gap_age": int(gap_age),
            "is_real": False,
            "is_short_gap": False,
        }
    if str(source) == "detected":
        return {
            "point": point,
            "source": "track_detected",
            "track_source": "detected",
            "confidence": float(confidence),
            "gap_age": int(gap_age),
            "is_real": True,
            "is_short_gap": False,
        }
    if str(source) == "short_gap_predicted":
        return {
            "point": point,
            "source": "track_short_gap_predicted",
            "track_source": "short_gap_predicted",
            "confidence": float(confidence),
            "gap_age": int(gap_age),
            "is_real": False,
            "is_short_gap": True,
        }
    return {
        "point": None,
        "source": str(source),
        "track_source": str(source),
        "confidence": 0.0,
        "gap_age": int(gap_age),
        "is_real": False,
        "is_short_gap": False,
    }


def attach_video_evidence(row: Dict[str, Any], cam1_video: Dict[str, Any], cam2_video: Dict[str, Any]) -> None:
    row.update(
        {
            "cam1_air_video_track_px": float_list(cam1_video.get("point"), 2),
            "cam2_air_video_track_px": float_list(cam2_video.get("point"), 2),
            "cam1_air_video_track_source": str(cam1_video.get("source", "missing")),
            "cam2_air_video_track_source": str(cam2_video.get("source", "missing")),
            "cam1_air_video_track_confidence": finite_float(float(cam1_video.get("confidence") or 0.0)),
            "cam2_air_video_track_confidence": finite_float(float(cam2_video.get("confidence") or 0.0)),
            "cam1_air_video_gap_age": int(cam1_video.get("gap_age") or 0),
            "cam2_air_video_gap_age": int(cam2_video.get("gap_age") or 0),
            "air_video_both_real": bool(cam1_video.get("is_real") and cam2_video.get("is_real")),
            "air_video_any_real": bool(cam1_video.get("is_real") or cam2_video.get("is_real")),
            "air_video_any_short_gap": bool(cam1_video.get("is_short_gap") or cam2_video.get("is_short_gap")),
        }
    )


def make_air_hidden_row(
    frame_idx: int,
    reason: str,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner: str,
    previous_owner: str,
    region: str,
    agreement_value_m: Optional[float],
    step_px: Optional[float],
    recovery_source: str = "hidden",
) -> Dict[str, Any]:
    row = hidden_row(frame_idx, reason, cam1, cam2, owner, previous_owner, region, agreement_value_m, step_px)
    row["mode"] = "air"
    row["physical_mode"] = "air"
    row["air_recovery_source"] = recovery_source
    row["air_recovery_reason"] = str(reason)
    return row


def make_air_stereo_row(
    frame_idx: int,
    world_xyz: Sequence[float],
    court_px: Tuple[float, float],
    field_m: Tuple[float, float],
    height_m: float,
    cam1_video: Dict[str, Any],
    cam2_video: Dict[str, Any],
    reproj1: Optional[float],
    reproj2: Optional[float],
    confidence: float,
    step_px: Optional[float],
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner: str,
    previous_owner: str,
    region: str,
    agreement_value_m: Optional[float],
) -> Dict[str, Any]:
    row = make_output_row(
        frame_idx,
        "air_stereo_3d",
        "air_3d_motion",
        "air_stereo_3d",
        court_px,
        field_m,
        confidence,
        True,
        "valid_air_stereo",
        cam1,
        cam2,
        owner,
        previous_owner,
        region,
        agreement_value_m,
        step_px,
    )
    row.update(
        {
            "ball_world_m": float_list(world_xyz, 3),
            "height_m": finite_float(height_m),
            "mode": "air",
            "physical_mode": "air",
            "motion_court_px": float_list(court_px, 2),
            "motion_3d_court_px": float_list(court_px, 2),
            "air_recovery_source": "stereo_3d",
            "air_recovery_reason": "valid_air_stereo",
            "air_reproj_error_cam1_px": finite_float(reproj1),
            "air_reproj_error_cam2_px": finite_float(reproj2),
            "reproj_error_cam1_px": finite_float(reproj1),
            "reproj_error_cam2_px": finite_float(reproj2),
            "air_cam1_measurement_source": str(cam1_video.get("source", "missing")),
            "air_cam2_measurement_source": str(cam2_video.get("source", "missing")),
        }
    )
    return row


def try_air_stereo_recovery(
    frame_idx: int,
    cam1_video: Dict[str, Any],
    cam2_video: Dict[str, Any],
    cam1_info: Any,
    cam2_info: Any,
    height_sign: float,
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner: str,
    previous_owner: str,
    region: str,
    agreement_value_m: Optional[float],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Optional[Tuple[float, float]]]:
    if not bool(cam1_video.get("is_real")) or not bool(cam2_video.get("is_real")):
        return (
            make_air_hidden_row(
                frame_idx,
                "missing_real_stereo_video_track",
                cam1,
                cam2,
                owner,
                previous_owner,
                region,
                agreement_value_m,
                None,
                "hidden",
            ),
            None,
        )
    point1 = parse_point_2d(cam1_video.get("point"))
    point2 = parse_point_2d(cam2_video.get("point"))
    if point1 is None or point2 is None:
        return (
            make_air_hidden_row(frame_idx, "missing_video_track", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    try:
        point3d = triangulate_stereo_point(point1, point2, cam1_info, cam2_info)
        reproj1, reproj2 = compute_reprojection_errors(point3d, point1, point2, cam1_info, cam2_info)
    except Exception:
        return (
            make_air_hidden_row(frame_idx, "stereo_triangulation_failed", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    if not is_in_world_bounds(point3d):
        return (
            make_air_hidden_row(frame_idx, "stereo_world_bounds_rejected", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    if reproj1 is None or reproj2 is None:
        return (
            make_air_hidden_row(frame_idx, "stereo_reproj_unavailable", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    if reproj1 > float(args.air_stereo_max_reproj_px) or reproj2 > float(args.air_stereo_max_reproj_px):
        return (
            make_air_hidden_row(frame_idx, "stereo_reproj_rejected", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    field_m = (float(point3d[0]), float(point3d[1]))
    court_px = world_xy_to_court_px(field_m, float(args.court_width_m), float(args.court_height_m), court_shape)
    if court_px is None:
        return (
            make_air_hidden_row(frame_idx, "stereo_court_projection_failed", cam1, cam2, owner, previous_owner, region, agreement_value_m, None, "hidden"),
            None,
        )
    frame_gap = None if previous_frame is None else int(frame_idx) - int(previous_frame)
    step_ok, step = candidate_step(
        court_px,
        previous_px,
        frame_gap,
        args,
        allow_reset_after_long_gap=True,
        max_step_px=float(args.air_max_step_px),
    )
    if not step_ok:
        return (
            make_air_hidden_row(frame_idx, "air_stereo_step_rejected", cam1, cam2, owner, previous_owner, region, agreement_value_m, step, "hidden"),
            None,
        )
    max_reproj = max(float(reproj1), float(reproj2))
    confidence = 0.92 - min(0.25, max_reproj / max(1e-9, float(args.air_stereo_max_reproj_px)) * 0.25)
    height = height_from_world_z(float(point3d[2]), height_sign)
    return (
        make_air_stereo_row(
            frame_idx,
            point3d,
            court_px,
            field_m,
            height,
            cam1_video,
            cam2_video,
            reproj1,
            reproj2,
            confidence,
            step,
            cam1,
            cam2,
            owner,
            previous_owner,
            region,
            agreement_value_m,
        ),
        court_px,
    )


def candidate_quality(candidate: Candidate) -> Tuple[int, float]:
    if candidate.is_real:
        rank = 3
    elif candidate.is_interpolated:
        rank = 2
    elif candidate.is_short_gap:
        rank = 1
    else:
        rank = 0
    return rank, float(candidate.confidence)


def source_quality_score(candidate: Candidate) -> float:
    if candidate.source in {"raw_detected", "court_detected"}:
        return 1.0
    if candidate.source == "track_detected":
        return 0.9
    if candidate.source == "court_interpolated":
        return 0.65
    if candidate.source in {"court_short_gap", "track_short_gap_predicted"}:
        return 0.45
    return 0.0


def weighted_candidate_score(
    candidate: Candidate,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner: str,
    ownership_region: str,
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    frame_idx: int,
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, Any], Optional[float], bool]:
    frame_gap = None if previous_frame is None else int(frame_idx) - int(previous_frame)
    _step_ok, step = candidate_step(
        candidate.court_px,
        previous_px,
        frame_gap,
        args,
        allow_reset_after_long_gap=True,
        max_step_px=float(args.weighted_max_step_px),
    )
    score_step = step
    if frame_gap is not None and int(frame_gap) > int(args.max_gap_frames):
        score_step = None
    allowed = candidate_final_allowed(candidate, args, score_step)
    if not allowed:
        return -999.0, {"allowed": False, "reject_reason": "candidate_not_allowed"}, step, False

    inside_range = bool(candidate_inside_camera_range(candidate, candidate.camera, args))
    if owner == candidate.camera or inside_range:
        ownership_score = 1.0
    elif owner == "overlap" or ownership_region == "overlap":
        ownership_score = 0.6
    elif bool(int(args.allow_nonowner_temporal_fallback)):
        ownership_score = 0.25
    else:
        ownership_score = 0.0

    if previous_px is None or score_step is None:
        continuity_score = 1.0
    else:
        continuity_score = max(0.0, 1.0 - float(score_step) / max(1e-9, float(args.weighted_max_step_px)))

    source_score = source_quality_score(candidate)
    confidence_score = float(np.clip(candidate.confidence, 0.0, 1.0))
    if cam1 is not None and cam2 is not None:
        agreement_score = 1.0 if agreement_value_m is not None and float(agreement_value_m) <= float(args.agreement_threshold_m) else 0.2
    else:
        agreement_score = 0.5
    if score_step is None:
        step_penalty = 0.0
    else:
        step_penalty = max(0.0, (float(score_step) - float(args.weighted_max_step_px)) / max(1e-9, float(args.weighted_max_step_px)))

    score = (
        float(args.ownership_weight) * ownership_score
        + float(args.continuity_weight) * continuity_score
        + float(args.source_quality_weight) * source_score
        + float(args.confidence_weight) * confidence_score
        + float(args.agreement_weight) * agreement_score
        - float(args.step_penalty_weight) * step_penalty
    )
    components = {
        "allowed": True,
        "ownership_score": float(ownership_score),
        "continuity_score": float(continuity_score),
        "source_score": float(source_score),
        "confidence_score": float(confidence_score),
        "agreement_score": float(agreement_score),
        "step_penalty": float(step_penalty),
        "step_px": finite_float(step),
        "score_step_px": finite_float(score_step),
        "inside_preferred_range": bool(inside_range),
        "weighted_total": float(score),
        "candidate_source": str(candidate.source),
    }
    return float(score), components, step, True


def select_weighted_candidate(
    frame_idx: int,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    owner: str,
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    previous_owner: str,
    ownership_region: str,
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Optional[Candidate]]:
    scored: List[Tuple[float, Candidate, Optional[float], Dict[str, Any]]] = []
    components: Dict[str, Dict[str, Any]] = {"cam1": {}, "cam2": {}}
    for candidate in (cam1, cam2):
        if candidate is None:
            continue
        score, payload, step, allowed = weighted_candidate_score(
            candidate,
            cam1,
            cam2,
            owner,
            ownership_region,
            previous_px,
            previous_frame,
            frame_idx,
            agreement_value_m,
            args,
        )
        components[candidate.camera] = payload
        if allowed:
            scored.append((score, candidate, step, payload))

    if not scored:
        row = hidden_row(frame_idx, "weighted_no_valid_candidate", cam1, cam2, owner, previous_owner, ownership_region, agreement_value_m, None)
        row.update(
            {
                "ground_policy": "weighted",
                "ground_policy_decision": "weighted",
                "ground_policy_selected": "none",
                "cam1_weighted_score": finite_float(components.get("cam1", {}).get("weighted_total")),
                "cam2_weighted_score": finite_float(components.get("cam2", {}).get("weighted_total")),
                "weighted_score_components": components,
                "weighted_selected_camera": "none",
                "weighted_selection_reason": "weighted_no_valid_candidate",
            }
        )
        return row, None

    score, selected, step, _payload = max(scored, key=lambda item: (float(item[0]), candidate_quality(item[1])[0], float(item[1].confidence)))
    closest_items = [item for item in scored if item[2] is not None]
    continuity_override = False
    if closest_items:
        closest_score, closest_candidate, closest_step, _closest_payload = min(closest_items, key=lambda item: float(item[2]))
        selected_step_value = float(step) if step is not None else 0.0
        if (
            closest_candidate.camera != selected.camera
            and closest_step is not None
            and selected_step_value - float(closest_step) >= 30.0
            and float(closest_score) >= float(args.weighted_min_score) * 0.8
        ):
            score, selected, step = closest_score, closest_candidate, closest_step
            continuity_override = True
    if float(score) < float(args.weighted_min_score):
        row = hidden_row(frame_idx, "weighted_low_score", cam1, cam2, owner, previous_owner, ownership_region, agreement_value_m, step)
        row.update(
            {
                "ground_policy": "weighted",
                "ground_policy_decision": "weighted",
                "ground_policy_selected": "none",
                "cam1_weighted_score": finite_float(components.get("cam1", {}).get("weighted_total")),
                "cam2_weighted_score": finite_float(components.get("cam2", {}).get("weighted_total")),
                "weighted_score_components": components,
                "weighted_selected_camera": "none",
                "weighted_selection_reason": "weighted_low_score",
            }
        )
        return row, None

    if continuity_override:
        reason = "weighted_continuity_override"
    else:
        reason = "weighted_owner_selected" if selected.camera == owner else "weighted_continuity_or_quality_selected"
    row = make_output_row(
        frame_idx,
        f"range_weighted_{selected.camera}",
        "ground_owner_homography",
        "range_ownership",
        selected.court_px,
        selected.field_m,
        selected.confidence,
        True,
        reason,
        cam1,
        cam2,
        selected.camera,
        previous_owner,
        ownership_region,
        agreement_value_m,
        step,
    )
    row.update(
        {
            "ground_policy": "weighted",
            "ground_policy_decision": "weighted",
            "ground_policy_selected": "weighted",
            "cam1_weighted_score": finite_float(components.get("cam1", {}).get("weighted_total")),
            "cam2_weighted_score": finite_float(components.get("cam2", {}).get("weighted_total")),
            "weighted_score_components": components,
            "weighted_selected_camera": selected.camera,
            "weighted_selection_reason": reason,
            "weighted_selected_score": finite_float(score),
        }
    )
    return row, selected


def select_candidate_by_policy(
    frame_idx: int,
    policy: str,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    previous_owner: str,
    ownership_region: str,
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Optional[Candidate]]:
    frame_gap = None if previous_frame is None else int(frame_idx) - int(previous_frame)
    valid: List[Tuple[Candidate, Optional[float]]] = []
    for candidate in (cam1, cam2):
        if candidate is None:
            continue
        step_ok, step = candidate_step(candidate.court_px, previous_px, frame_gap, args, allow_reset_after_long_gap=True)
        if candidate_final_allowed(candidate, args, step) and step_ok:
            valid.append((candidate, step))
    if not valid:
        return hidden_row(frame_idx, "no_valid_candidate", cam1, cam2, "unknown", previous_owner, ownership_region, agreement_value_m, None), None

    selected: Candidate
    selected_step: Optional[float]
    reason = ""
    if policy == "closest_to_previous" and previous_px is not None:
        selected, selected_step = min(valid, key=lambda item: float(item[1]) if item[1] is not None else 0.0)
        reason = "ground_closest_to_previous"
    elif policy == "best_candidate":
        selected, selected_step = max(
            valid,
            key=lambda item: (
                candidate_quality(item[0])[0],
                candidate_quality(item[0])[1],
                -float(item[1] if item[1] is not None else 0.0),
            ),
        )
        reason = "ground_best_candidate"
    else:
        if previous_px is not None:
            selected, selected_step = min(valid, key=lambda item: float(item[1]) if item[1] is not None else 0.0)
            if previous_owner in {"cam1", "cam2"} and selected.camera != previous_owner:
                reason = "ground_hybrid_temporal_override"
            else:
                reason = "ground_hybrid_closest_to_previous"
        else:
            selected, selected_step = max(valid, key=lambda item: (candidate_quality(item[0])[0], candidate_quality(item[0])[1]))
            reason = "ground_hybrid_best_candidate"

    row = make_output_row(
        frame_idx,
        f"range_{policy}_{selected.camera}",
        "ground_owner_homography",
        "range_ownership",
        selected.court_px,
        selected.field_m,
        selected.confidence,
        True,
        reason,
        cam1,
        cam2,
        selected.camera,
        previous_owner,
        ownership_region,
        agreement_value_m,
        selected_step,
    )
    row["ground_policy_decision"] = policy
    if "closest" in reason or "temporal_override" in reason:
        row["ground_policy_selected"] = "closest_to_previous"
    elif "best" in reason:
        row["ground_policy_selected"] = "best_candidate"
    elif "previous_owner" in reason:
        row["ground_policy_selected"] = "previous_owner"
    else:
        row["ground_policy_selected"] = policy
    return row, selected


def select_owner_candidate(
    frame_idx: int,
    owner: str,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    previous_owner: str,
    ownership_region: str,
    agreement_value_m: Optional[float],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Optional[Candidate]]:
    candidates = {"cam1": cam1, "cam2": cam2}
    owner_candidate = candidates.get(owner)
    nonowner_candidate = candidates.get(other_camera(owner))
    frame_gap = None if previous_frame is None else int(frame_idx) - int(previous_frame)

    if owner_candidate is not None:
        step_ok, step = candidate_step(owner_candidate.court_px, previous_px, frame_gap, args, allow_reset_after_long_gap=True)
        if candidate_final_allowed(owner_candidate, args, step) and step_ok:
            reason = f"{owner}_range_owner"
            return (
                make_output_row(
                    frame_idx,
                    f"range_owner_{owner}",
                    "ground_owner_homography",
                    "range_ownership",
                    owner_candidate.court_px,
                    owner_candidate.field_m,
                    owner_candidate.confidence,
                    True,
                    reason,
                    cam1,
                    cam2,
                    owner,
                    previous_owner,
                    ownership_region,
                    agreement_value_m,
                    step,
                ),
                owner_candidate,
            )
        if owner_candidate.is_short_gap and not bool(int(args.allow_short_gap_track_as_final)):
            return (
                hidden_row(
                    frame_idx,
                    "owner_short_gap_not_final",
                    cam1,
                    cam2,
                    owner,
                    previous_owner,
                    ownership_region,
                    agreement_value_m,
                    step,
                ),
                None,
            )
        if owner_candidate.is_short_gap and int(owner_candidate.gap_age) > int(args.short_gap_max_age):
            return (
                hidden_row(
                    frame_idx,
                    "owner_short_gap_age_rejected",
                    cam1,
                    cam2,
                    owner,
                    previous_owner,
                    ownership_region,
                    agreement_value_m,
                    step,
                ),
                None,
            )
        if owner_candidate.is_short_gap and step is not None and float(step) > float(args.short_gap_max_step_px):
            return (
                hidden_row(
                    frame_idx,
                    "owner_short_gap_step_rejected",
                    cam1,
                    cam2,
                    owner,
                    previous_owner,
                    ownership_region,
                    agreement_value_m,
                    step,
                ),
                None,
            )
        return (
            hidden_row(
                frame_idx,
                "candidate_step_rejected" if not step_ok else "owner_candidate_not_final_allowed",
                cam1,
                cam2,
                owner,
                previous_owner,
                ownership_region,
                agreement_value_m,
                step,
            ),
            None,
        )

    if (
        bool(int(args.allow_nonowner_temporal_fallback))
        and nonowner_candidate is not None
        and nonowner_candidate.is_real
        and previous_px is not None
        and frame_gap is not None
    ):
        step_ok, step = candidate_step(
            nonowner_candidate.court_px,
            previous_px,
            frame_gap,
            args,
            allow_reset_after_long_gap=False,
            max_step_px=float(args.nonowner_max_step_px),
        )
        if step_ok:
            return (
                make_output_row(
                    frame_idx,
                    "range_nonowner_fallback",
                    "ground_owner_homography",
                    "range_ownership",
                    nonowner_candidate.court_px,
                    nonowner_candidate.field_m,
                    max(0.0, min(0.75, nonowner_candidate.confidence)),
                    True,
                    "nonowner_temporal_fallback",
                    cam1,
                    cam2,
                    nonowner_candidate.camera,
                    previous_owner,
                    ownership_region,
                    agreement_value_m,
                    step,
                ),
                nonowner_candidate,
            )
        return (
            hidden_row(
                frame_idx,
                "nonowner_candidate_step_rejected",
                cam1,
                cam2,
                owner,
                previous_owner,
                ownership_region,
                agreement_value_m,
                step,
            ),
            None,
        )

    return (
        hidden_row(
            frame_idx,
            "owner_missing" if owner in {"cam1", "cam2"} else "no_valid_candidate",
            cam1,
            cam2,
            owner,
            previous_owner,
            ownership_region,
            agreement_value_m,
            None,
        ),
        None,
    )


def select_overlap_candidate(
    frame_idx: int,
    cam1: Optional[Candidate],
    cam2: Optional[Candidate],
    previous_px: Optional[Tuple[float, float]],
    previous_frame: Optional[int],
    previous_owner: str,
    agreement_value_m: Optional[float],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Optional[Candidate]]:
    frame_gap = None if previous_frame is None else int(frame_idx) - int(previous_frame)

    if cam1 is not None and cam2 is not None:
        blended_px = blend_points([cam1.court_px, cam2.court_px])
        blended_step = court_px_distance(previous_px, blended_px)
        both_allowed = candidate_final_allowed(cam1, args, blended_step) and candidate_final_allowed(cam2, args, blended_step)
        if both_allowed and agreement_value_m is not None and agreement_value_m <= float(args.agreement_threshold_m):
            blended_field = court_px_to_field_m(blended_px, args.court_width_m, args.court_height_m, court_shape)
            step_ok, step = candidate_step(blended_px, previous_px, frame_gap, args, allow_reset_after_long_gap=True)
            if blended_px is not None and blended_field is not None and step_ok:
                pseudo = Candidate(
                    camera="overlap",
                    image_point=cam1.image_point,
                    court_px=blended_px,
                    field_m=blended_field,
                    source="overlap_blend",
                    confidence=min(cam1.confidence, cam2.confidence),
                    gap_age=max(cam1.gap_age, cam2.gap_age),
                )
                return (
                    make_output_row(
                        frame_idx,
                        "range_overlap_blend",
                        "overlap_blend",
                        "range_ownership",
                        blended_px,
                        blended_field,
                        min(cam1.confidence, cam2.confidence),
                        True,
                        "overlap_agreement_blend",
                        cam1,
                        cam2,
                        "overlap",
                        previous_owner,
                        "overlap",
                        agreement_value_m,
                        step,
                    ),
                    pseudo,
                )

        ordered: List[Candidate] = []
        if previous_owner == "cam1" and cam1 is not None:
            ordered.append(cam1)
        if previous_owner == "cam2" and cam2 is not None:
            ordered.append(cam2)
        if previous_px is not None:
            rest = [c for c in (cam1, cam2) if c is not None and c not in ordered]
            rest.sort(key=lambda c: court_px_distance(previous_px, c.court_px) or float("inf"))
            ordered.extend(rest)
        for candidate in ordered:
            step_ok, step = candidate_step(candidate.court_px, previous_px, frame_gap, args, allow_reset_after_long_gap=True)
            if not candidate_final_allowed(candidate, args, step):
                continue
            if step_ok:
                return (
                    make_output_row(
                        frame_idx,
                        f"range_owner_{candidate.camera}",
                        "ground_owner_homography",
                        "range_ownership",
                        candidate.court_px,
                        candidate.field_m,
                        candidate.confidence,
                        True,
                        "overlap_disagreement_previous_or_closer_owner",
                        cam1,
                        cam2,
                        candidate.camera,
                        previous_owner,
                        "overlap",
                        agreement_value_m,
                        step,
                    ),
                    candidate,
                )
        return (
            hidden_row(
                frame_idx,
                "overlap_disagreement",
                cam1,
                cam2,
                "overlap",
                previous_owner,
                "overlap",
                agreement_value_m,
                None,
            ),
            None,
        )

    single = cam1 if cam1 is not None else cam2
    if single is not None and single.is_real:
        step_ok, step = candidate_step(single.court_px, previous_px, frame_gap, args, allow_reset_after_long_gap=True)
        if step_ok:
            return (
                make_output_row(
                    frame_idx,
                    f"range_owner_{single.camera}",
                    "ground_owner_homography",
                    "range_ownership",
                    single.court_px,
                    single.field_m,
                    single.confidence,
                    True,
                    "overlap_single_real_candidate",
                    cam1,
                    cam2,
                    single.camera,
                    previous_owner,
                    "overlap",
                    agreement_value_m,
                    step,
                ),
                single,
            )
        return (
            hidden_row(
                frame_idx,
                "candidate_step_rejected",
                cam1,
                cam2,
                "overlap",
                previous_owner,
                "overlap",
                agreement_value_m,
                step,
            ),
            None,
        )

    return (
        hidden_row(
            frame_idx,
            "no_valid_candidate",
            cam1,
            cam2,
            "overlap",
            previous_owner,
            "overlap",
            agreement_value_m,
            None,
        ),
        None,
    )


def top_runs(rows: Sequence[Dict[str, Any]], max_runs: int = 12) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    start: Optional[int] = None
    end: Optional[int] = None
    reason_counts: Counter = Counter()
    region_counts: Counter = Counter()
    for row in rows:
        hidden = not bool(row.get("trusted_for_display"))
        frame_idx = int(row.get("frame_idx", 0))
        if hidden:
            if start is None:
                start = frame_idx
                reason_counts = Counter()
                region_counts = Counter()
            end = frame_idx
            reason_counts[str(row.get("selection_reason", "unknown"))] += 1
            region_counts[str(row.get("ownership_region", "unknown"))] += 1
        elif start is not None and end is not None:
            runs.append(
                {
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "length": int(end - start + 1),
                    "top_reason": reason_counts.most_common(1)[0][0] if reason_counts else "unknown",
                    "reason_counts": dict(reason_counts),
                    "region_counts": dict(region_counts),
                }
            )
            start = end = None
    if start is not None and end is not None:
        runs.append(
            {
                "start_frame": int(start),
                "end_frame": int(end),
                "length": int(end - start + 1),
                "top_reason": reason_counts.most_common(1)[0][0] if reason_counts else "unknown",
                "reason_counts": dict(reason_counts),
                "region_counts": dict(region_counts),
            }
        )
    runs.sort(key=lambda item: int(item["length"]), reverse=True)
    return runs[: int(max_runs)]


def build_debug_report_sections(rows: Sequence[Dict[str, Any]], debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    visible_count = int(
        sum(1 for row in rows if row.get("trusted_for_display") and parse_point_2d(row.get("ball_court_px")) is not None)
    )
    hidden_rows = [row for row in rows if not row.get("trusted_for_display")]
    hidden_reason_counts = Counter(str(row.get("selection_reason", "unknown")) for row in hidden_rows)
    candidate_reject_counts: Counter = Counter()
    visibility_by_region: Dict[str, Dict[str, Any]] = {
        key: {"visible": 0, "hidden": 0, "hidden_reason_counts": Counter()}
        for key in ("cam1_range", "cam2_range", "overlap", "unknown")
    }
    availability: Counter = Counter()
    step_rejected: List[Dict[str, Any]] = []

    for row in rows:
        region = str(row.get("ownership_region", "unknown"))
        if region not in visibility_by_region:
            region = "unknown"
        if row.get("trusted_for_display"):
            visibility_by_region[region]["visible"] += 1
        else:
            visibility_by_region[region]["hidden"] += 1
            visibility_by_region[region]["hidden_reason_counts"][str(row.get("selection_reason", "unknown"))] += 1

    owner_switch_frames: List[int] = []
    frames_with_both_candidates = 0
    frames_with_agreement_ok = 0
    frames_with_agreement_bad = 0
    frames_with_owner_candidate_missing = 0
    frames_with_only_nonowner_candidate = 0
    frames_where_short_gap_was_only_candidate = 0

    for debug in debug_rows:
        cam1 = debug.get("cam1", {})
        cam2 = debug.get("cam2", {})
        selection = debug.get("selection", {})
        ownership = debug.get("ownership", {})
        agreement = debug.get("agreement", {})
        frame_idx = int(debug.get("frame_idx", 0))
        cam1_source = str(cam1.get("selected_candidate_source", "missing"))
        cam2_source = str(cam2.get("selected_candidate_source", "missing"))
        cam1_has = cam1_source != "missing" and cam1.get("candidate_court_px") is not None
        cam2_has = cam2_source != "missing" and cam2.get("candidate_court_px") is not None
        cam1_real = cam1_source in {"raw_detected", "track_detected", "court_detected"}
        cam2_real = cam2_source in {"raw_detected", "track_detected", "court_detected"}

        for camera_payload in (cam1, cam2):
            reason = str(camera_payload.get("candidate_reject_reason", ""))
            if reason:
                candidate_reject_counts[reason] += 1

        if cam1_source == "raw_detected":
            availability["cam1_raw_detected"] += 1
        if cam2_source == "raw_detected":
            availability["cam2_raw_detected"] += 1
        if cam1_source == "track_detected":
            availability["cam1_track_detected"] += 1
        if cam2_source == "track_detected":
            availability["cam2_track_detected"] += 1
        if cam1_source == "track_short_gap_predicted":
            availability["cam1_short_gap_candidate"] += 1
        if cam2_source == "track_short_gap_predicted":
            availability["cam2_short_gap_candidate"] += 1
        if cam1_source == "court_detected":
            availability["cam1_court_detected"] += 1
        if cam2_source == "court_detected":
            availability["cam2_court_detected"] += 1
        if cam1_source == "court_interpolated":
            availability["cam1_court_interpolated"] += 1
        if cam2_source == "court_interpolated":
            availability["cam2_court_interpolated"] += 1
        if cam1_source == "court_short_gap":
            availability["cam1_court_short_gap_candidate"] += 1
        if cam2_source == "court_short_gap":
            availability["cam2_court_short_gap_candidate"] += 1
        if cam1_real and cam2_real:
            availability["both_real_candidates"] += 1
        if cam1_has and not cam2_has:
            availability["only_cam1_candidate"] += 1
        elif cam2_has and not cam1_has:
            availability["only_cam2_candidate"] += 1
        elif not cam1_has and not cam2_has:
            availability["no_candidate"] += 1

        if bool(ownership.get("owner_switched")):
            owner_switch_frames.append(frame_idx)
        if bool(agreement.get("both_candidates_exist")):
            frames_with_both_candidates += 1
            if bool(agreement.get("agreement_ok")):
                frames_with_agreement_ok += 1
            else:
                frames_with_agreement_bad += 1

        owner = str(ownership.get("owner_after_hysteresis", "unknown"))
        owner_payload = cam1 if owner == "cam1" else cam2 if owner == "cam2" else {}
        nonowner_payload = cam2 if owner == "cam1" else cam1 if owner == "cam2" else {}
        owner_missing = owner in {"cam1", "cam2"} and owner_payload.get("candidate_court_px") is None
        if owner_missing:
            frames_with_owner_candidate_missing += 1
            if nonowner_payload.get("candidate_court_px") is not None:
                frames_with_only_nonowner_candidate += 1

        if (
            bool(selection.get("hidden"))
            and (cam1_source in {"track_short_gap_predicted", "court_short_gap"} or cam2_source in {"track_short_gap_predicted", "court_short_gap"})
            and not cam1_real
            and not cam2_real
        ):
            frames_where_short_gap_was_only_candidate += 1

        if "step_rejected" in str(selection.get("selection_reason", "")):
            step_rejected.append(
                {
                    "frame_idx": frame_idx,
                    "selection_reason": selection.get("selection_reason"),
                    "step_px": selection.get("step_px"),
                    "owner": owner,
                    "region": ownership.get("ownership_region"),
                    "cam1_step_px": cam1.get("candidate_step_from_prev_px"),
                    "cam2_step_px": cam2.get("candidate_step_from_prev_px"),
                    "cam1_source": cam1_source,
                    "cam2_source": cam2_source,
                }
            )

    for payload in visibility_by_region.values():
        payload["hidden_reason_counts"] = dict(payload["hidden_reason_counts"])

    step_rejected.sort(
        key=lambda item: max(
            float(item.get("step_px") or -1.0),
            float(item.get("cam1_step_px") or -1.0),
            float(item.get("cam2_step_px") or -1.0),
        ),
        reverse=True,
    )

    optimization_hints: List[str] = []
    if hidden_reason_counts:
        reason, count = hidden_reason_counts.most_common(1)[0]
        optimization_hints.append(f"Most hidden frames are '{reason}' ({count}); tune the gate or input path that creates this reason first.")
    if frames_with_only_nonowner_candidate:
        optimization_hints.append(
            f"{frames_with_only_nonowner_candidate} frames have only a non-owner candidate; inspect non-owner fallback limits before increasing coverage."
        )
    if frames_where_short_gap_was_only_candidate:
        optimization_hints.append(
            f"{frames_where_short_gap_was_only_candidate} hidden frames only have short-gap candidates; enabling short-gap finals could recover them but adds prediction risk."
        )
    if frames_with_both_candidates and frames_with_agreement_bad > frames_with_agreement_ok:
        optimization_hints.append(
            "Most two-camera candidate frames fail agreement; raising agreement_threshold_m may recover overlap frames but risks averaging disagreeing cameras."
        )
    if not any(row.get("source") == "range_overlap_blend" for row in rows):
        optimization_hints.append(
            "Overlap blend is never used; either frames rarely resolve to overlap after hysteresis or camera agreement is too strict."
        )

    return {
        "debug_summary": {
            "visible_count": visible_count,
            "hidden_count": int(len(hidden_rows)),
            "hidden_reason_counts": dict(hidden_reason_counts),
            "candidate_reject_reason_counts": dict(candidate_reject_counts),
            "owner_switch_count": int(len(owner_switch_frames)),
            "owner_switch_frames": owner_switch_frames[:100],
            "frames_with_both_candidates": int(frames_with_both_candidates),
            "frames_with_agreement_ok": int(frames_with_agreement_ok),
            "frames_with_agreement_bad": int(frames_with_agreement_bad),
            "frames_with_owner_candidate_missing": int(frames_with_owner_candidate_missing),
            "frames_with_only_nonowner_candidate": int(frames_with_only_nonowner_candidate),
            "frames_where_short_gap_was_only_candidate": int(frames_where_short_gap_was_only_candidate),
        },
        "visibility_by_region": visibility_by_region,
        "candidate_availability": dict(availability),
        "step_gate": {
            "candidate_step_rejected": int(sum(1 for row in rows if "step_rejected" in str(row.get("selection_reason", "")))),
            "owner_step_rejected": int(sum(1 for row in rows if str(row.get("selection_reason")) == "candidate_step_rejected")),
            "nonowner_step_rejected": int(
                sum(1 for row in rows if str(row.get("selection_reason")) == "nonowner_candidate_step_rejected")
            ),
            "top_step_rejected_frames": step_rejected[:20],
        },
        "optimization_hints": optimization_hints,
    }


def homography_disagreement_report(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    values: List[float] = []
    worst: List[Dict[str, Any]] = []
    state_counts: Counter = Counter()
    air_trigger_frames: List[int] = []
    for row in rows:
        state = str(row.get("homography_state", "unknown"))
        raw_state = str(row.get("homography_state_raw", "unknown"))
        if state == "air":
            state_counts["air_or_parallax_frames"] += 1
        elif state == "ground":
            state_counts["ground_frames"] += 1
        elif state == "uncertain":
            state_counts["uncertain_frames"] += 1
        else:
            state_counts["unknown_frames"] += 1
        if bool(row.get("air_disagreement_triggered")):
            air_trigger_frames.append(int(row.get("frame_idx", 0)))
        value = row.get("homography_agreement_m")
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        values.append(numeric)
        worst.append(
            {
                "frame_idx": int(row.get("frame_idx", 0)),
                "agreement_m": float(numeric),
                "homography_state_raw": raw_state,
                "homography_state": state,
                "source": row.get("source"),
                "selection_reason": row.get("selection_reason"),
                "cam1_field_m": row.get("cam1_field_m"),
                "cam2_field_m": row.get("cam2_field_m"),
            }
        )
    worst.sort(key=lambda item: float(item["agreement_m"]), reverse=True)
    return {
        "both_projected_frames": int(len(values)),
        "mean_agreement_m": float(sum(values) / len(values)) if values else None,
        "median_agreement_m": percentile(values, 50.0),
        "p75_agreement_m": percentile(values, 75.0),
        "p90_agreement_m": percentile(values, 90.0),
        "p95_agreement_m": percentile(values, 95.0),
        "max_agreement_m": percentile(values, 100.0),
        "ground_frames": int(state_counts.get("ground_frames", 0)),
        "air_or_parallax_frames": int(state_counts.get("air_or_parallax_frames", 0)),
        "uncertain_frames": int(state_counts.get("uncertain_frames", 0)),
        "unknown_frames": int(state_counts.get("unknown_frames", 0)),
        "air_trigger_frames": air_trigger_frames[:200],
        "top_30_worst_agreement_frames": worst[:30],
    }


def recover_air_video_trail_interpolation(
    rows: List[Dict[str, Any]],
    court_shape: Tuple[int, int],
    args: argparse.Namespace,
) -> int:
    if str(args.air_policy) not in {"video_trail_interpolate", "hybrid", "hybrid_weighted"}:
        return 0
    recovered = 0
    n = len(rows)
    for idx, row in enumerate(rows):
        if str(row.get("homography_state")) != "air":
            continue
        if row.get("trusted_for_display") and parse_point_2d(row.get("ball_court_px")) is not None:
            continue
        has_video = parse_point_2d(row.get("cam1_air_video_track_px")) is not None or parse_point_2d(row.get("cam2_air_video_track_px")) is not None
        if not has_video:
            continue
        left = None
        right = None
        for pos in range(idx - 1, -1, -1):
            if rows[pos].get("trusted_for_display") and parse_point_2d(rows[pos].get("ball_court_px")) is not None:
                left = pos
                break
        for pos in range(idx + 1, n):
            if rows[pos].get("trusted_for_display") and parse_point_2d(rows[pos].get("ball_court_px")) is not None:
                right = pos
                break
        if left is None or right is None:
            continue
        left_frame = int(rows[left].get("frame_idx", 0))
        right_frame = int(rows[right].get("frame_idx", 0))
        gap_len = int(right_frame - left_frame - 1)
        max_gap = int(getattr(args, "air_interpolate_max_gap_frames", args.air_max_gap_fill_frames))
        if gap_len < 1 or gap_len > max_gap:
            continue
        left_point = parse_point_2d(rows[left].get("ball_court_px"))
        right_point = parse_point_2d(rows[right].get("ball_court_px"))
        if left_point is None or right_point is None:
            continue
        frame_idx = int(row.get("frame_idx", 0))
        t = float(frame_idx - left_frame) / float(max(1, right_frame - left_frame))
        point = (
            (1.0 - t) * float(left_point[0]) + t * float(right_point[0]),
            (1.0 - t) * float(left_point[1]) + t * float(right_point[1]),
        )
        field_m = court_px_to_field_m(point, float(args.court_width_m), float(args.court_height_m), court_shape)
        row["source"] = "air_video_trail_interpolate"
        row["selected_family"] = "air_3d_motion"
        row["court_source"] = "air_video_trail_interpolate"
        row["ball_court_px"] = float_list(point, 2)
        row["ball_field_m"] = float_list(field_m, 2)
        row["height_m"] = None
        row["mode"] = "air"
        row["physical_mode"] = "air"
        row["confidence"] = 0.55
        row["trusted_for_display"] = True
        row["selection_reason"] = "air_video_trail_interpolated"
        row["reason"] = "air_video_trail_interpolated"
        row["source_selection_reason"] = "air_video_trail_interpolated"
        row["air_recovery_source"] = "video_trail_interpolate"
        row["air_recovery_reason"] = "short_air_gap_video_trail_interpolated"
        row["smoothing_candidate"] = True
        recovered += 1
    return recovered


def reject_bad_air_mono_holds(rows: List[Dict[str, Any]], args: argparse.Namespace) -> int:
    rejected = 0
    max_step = float(args.air_mono_hold_max_step_px)
    max_search = max(1, int(args.air_mono_hold_max_frames) + 1)

    def trusted_non_hold(index: int) -> bool:
        row = rows[index]
        return (
            bool(row.get("trusted_for_display"))
            and parse_point_2d(row.get("ball_court_px")) is not None
            and str(row.get("air_recovery_source")) != "mono_video_hold"
        )

    for idx, row in enumerate(rows):
        if str(row.get("air_recovery_source")) != "mono_video_hold":
            continue
        point = parse_point_2d(row.get("ball_court_px"))
        if point is None:
            continue
        reject = False
        for direction in (-1, 1):
            for offset in range(1, max_search + 1):
                j = idx + direction * offset
                if j < 0 or j >= len(rows):
                    break
                if not trusted_non_hold(j):
                    continue
                other = parse_point_2d(rows[j].get("ball_court_px"))
                distance = court_px_distance(point, other)
                if distance is not None and float(distance) > max_step:
                    reject = True
                break
            if reject:
                break
        if not reject:
            continue
        row["trusted_for_display"] = False
        row["source"] = "missing"
        row["selected_family"] = "hidden"
        row["court_source"] = "hidden"
        row["ball_court_px"] = None
        row["ball_field_m"] = None
        row["selection_reason"] = "air_mono_hold_step_rejected_post"
        row["reason"] = "air_mono_hold_step_rejected_post"
        row["source_selection_reason"] = "air_mono_hold_step_rejected_post"
        row["air_recovery_source"] = "hidden"
        row["air_recovery_reason"] = "air_mono_hold_step_rejected_post"
        rejected += 1
    return rejected


def process(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    cam1_map, cam1_path = load_detection_map(1, args.cam1_detections)
    cam2_map, cam2_path = load_detection_map(2, args.cam2_detections)
    cam1_track_map, cam1_track_path = load_track_2d_map(args.cam1_track_2d) if bool(int(args.use_2d_track)) else ({}, "")
    cam2_track_map, cam2_track_path = load_track_2d_map(args.cam2_track_2d) if bool(int(args.use_2d_track)) else ({}, "")
    cam1_court_track_map, cam1_court_track_path = load_court_track_map(args.cam1_court_track) if bool(int(args.prefer_court_track)) else ({}, "")
    cam2_court_track_map, cam2_court_track_path = load_court_track_map(args.cam2_court_track) if bool(int(args.prefer_court_track)) else ({}, "")

    court_shape = court_shape_from_image()
    homography_infos = load_homography_infos()
    cam1_homography = get_homography_matrix(homography_infos, 1, 0)
    cam2_homography = get_homography_matrix(homography_infos, 2, 0)
    if cam1_homography is None:
        raise RuntimeError("Missing cam1 -> court homography.")
    if cam2_homography is None:
        raise RuntimeError("Missing cam2 -> court homography.")
    cam1_info = cam2_info = None
    height_sign = 1.0
    if str(args.air_policy) in {"stereo_3d", "hybrid", "hybrid_weighted", "stereo_or_hide"}:
        cam1_info = load_camera_info(1)
        cam2_info = load_camera_info(2)
        height_sign = infer_height_sign([cam1_info, cam2_info])

    if args.ownership_split_m is None:
        args.ownership_split_m = float(args.court_width_m) * 0.5

    frames = determine_frames(cam1_map, cam2_map, args.frames, args.start_frame, args.max_frames, args.cam2_shift)
    if bool(int(args.prefer_court_track)) and not str(args.frames).strip() and int(args.max_frames) <= 0:
        court_frames = set(int(f) for f in cam1_court_track_map.keys())
        court_frames.update(int(f) - int(args.cam2_shift) for f in cam2_court_track_map.keys())
        if court_frames:
            frames = list(range(min(court_frames | set(frames)), max(court_frames | set(frames)) + 1))
    rows: List[Dict[str, Any]] = []
    debug_rows: List[Dict[str, Any]] = []
    agreement_values: List[float] = []
    source_counts: Counter = Counter()
    owner_counts: Counter = Counter()
    measurement_counts: Counter = Counter()
    reason_counts: Counter = Counter()

    previous_final_px: Optional[Tuple[float, float]] = None
    previous_final_field_m: Optional[Tuple[float, float]] = None
    previous_trusted_frame: Optional[int] = None
    previous_owner = "unknown"
    previous_homography_state = "unknown"
    previous_homography_state_frame: Optional[int] = None
    ground_state_streak = 0
    air_state_streak = 0

    short_gap_candidates_seen = 0
    short_gap_final_used = 0
    nonowner_fallback_used = 0
    overlap_blend_used = 0
    candidate_step_rejected = 0
    overlap_disagreement_rejected = 0
    air_parallax_hidden_count = 0
    ground_range_owner_used_count = 0
    homography_air_misuse_count = 0
    owner_policy_used_count = 0
    closest_previous_used_count = 0
    best_candidate_used_count = 0
    ownership_disagreed_with_closest_previous_count = 0
    ownership_likely_wrong_frames: List[Dict[str, Any]] = []
    air_weighted_counts: Counter = Counter()

    for frame_idx in frames:
        cam2_frame_idx = int(frame_idx) + int(args.cam2_shift)
        raw_cam1 = cam1_map.get(int(frame_idx))
        raw_cam2 = cam2_map.get(cam2_frame_idx)
        cam1_video = video_measurement_for_frame(raw_cam1, cam1_track_map, int(frame_idx))
        cam2_video = video_measurement_for_frame(raw_cam2, cam2_track_map, cam2_frame_idx)
        previous_owner_before = previous_owner
        previous_px_before = previous_final_px
        previous_field_before = previous_final_field_m
        cam1, cam1_source, _cam1_gap = make_best_candidate(
            "cam1",
            raw_cam1,
            cam1_track_map,
            cam1_court_track_map,
            int(frame_idx),
            cam1_homography,
            court_shape,
            args,
        )
        cam2, cam2_source, _cam2_gap = make_best_candidate(
            "cam2",
            raw_cam2,
            cam2_track_map,
            cam2_court_track_map,
            cam2_frame_idx,
            cam2_homography,
            court_shape,
            args,
        )
        measurement_counts[f"cam1:{cam1_source}"] += 1
        measurement_counts[f"cam2:{cam2_source}"] += 1
        measurement_counts[f"pair:{cam1_source}|{cam2_source}"] += 1
        short_gap_candidates_seen += int(cam1_source in {"track_short_gap_predicted", "court_short_gap"})
        short_gap_candidates_seen += int(cam2_source in {"track_short_gap_predicted", "court_short_gap"})

        agree_m = agreement_m(cam1, cam2, court_shape, args)
        if agree_m is not None:
            agreement_values.append(float(agree_m))
        homography_info, homography_state, previous_homography_state_frame, ground_state_streak, air_state_streak = classify_homography_state(
            agree_m,
            previous_homography_state,
            previous_homography_state_frame,
            int(frame_idx),
            ground_state_streak,
            air_state_streak,
            args,
        )
        previous_homography_state = str(homography_state)

        owner_x_m, owner_reference = ownership_reference_debug(
            cam1, cam2, previous_owner_before, previous_field_before, agree_m, args
        )
        raw_owner = raw_owner_from_x(owner_x_m, args)
        owner, region = determine_owner(cam1, cam2, previous_owner, previous_final_field_m, agree_m, args)
        closest_camera = "unknown"
        if previous_final_px is not None:
            closest_items = []
            for candidate in (cam1, cam2):
                if candidate is None:
                    continue
                dist = court_px_distance(previous_final_px, candidate.court_px)
                if dist is not None:
                    closest_items.append((float(dist), candidate.camera))
            if closest_items:
                closest_camera = min(closest_items, key=lambda item: item[0])[1]
        if owner in {"cam1", "cam2"} and closest_camera in {"cam1", "cam2"} and owner != closest_camera:
            ownership_disagreed_with_closest_previous_count += 1
            if len(ownership_likely_wrong_frames) < 80:
                ownership_likely_wrong_frames.append(
                    {
                        "frame_idx": int(frame_idx),
                        "owner": owner,
                        "closest_to_previous": closest_camera,
                        "homography_state": homography_state,
                        "agreement_m": finite_float(agree_m),
                    }
                )
        if bool(int(args.use_homography_disagreement_state)) and homography_state == "air":
            if str(args.air_policy) in {"stereo_3d", "hybrid", "hybrid_weighted", "stereo_or_hide"} and cam1_info is not None and cam2_info is not None:
                if bool(cam1_video.get("is_real")) and bool(cam2_video.get("is_real")):
                    air_weighted_counts["stereo_attempts"] += 1
                row, selected_px = try_air_stereo_recovery(
                    int(frame_idx),
                    cam1_video,
                    cam2_video,
                    cam1_info,
                    cam2_info,
                    height_sign,
                    previous_final_px,
                    previous_trusted_frame,
                    cam1,
                    cam2,
                    owner,
                    previous_owner,
                    region,
                    agree_m,
                    court_shape,
                    args,
                )
                selected = None
                if row.get("trusted_for_display") and selected_px is not None:
                    air_weighted_counts["stereo_used"] += 1
                    selected = Candidate(
                        camera="air",
                        image_point=parse_point_2d(cam1_video.get("point")),
                        court_px=selected_px,
                        field_m=parse_point_2d(row.get("ball_field_m")) or (0.0, 0.0),
                        source="air_stereo_3d",
                        confidence=float(row.get("confidence") or 0.0),
                        gap_age=0,
                        trusted_for_fusion=True,
                        measurement_allowed_as_anchor=True,
                        court_track_source="air_stereo_3d",
                    )
                else:
                    recovery_reason = str(row.get("selection_reason", ""))
                    if recovery_reason == "stereo_reproj_rejected":
                        air_weighted_counts["stereo_rejected_reproj"] += 1
                    if recovery_reason == "air_stereo_step_rejected":
                        air_weighted_counts["stereo_rejected_step"] += 1
                if (
                    selected is None
                    and str(args.air_policy) in {"hybrid", "hybrid_weighted"}
                    and bool(int(args.air_allow_mono_video_hold))
                    and previous_final_px is not None
                    and previous_final_field_m is not None
                    and previous_trusted_frame is not None
                    and (cam1_video.get("point") is not None or cam2_video.get("point") is not None)
                ):
                    air_weighted_counts["mono_hold_attempts"] += 1
                    frame_gap = int(frame_idx) - int(previous_trusted_frame)
                    confidence = max(float(cam1_video.get("confidence") or 0.0), float(cam2_video.get("confidence") or 0.0))
                    allow_mono_hold = True
                    if frame_gap > int(args.air_mono_hold_max_frames):
                        air_weighted_counts["mono_hold_rejected_age"] += 1
                        allow_mono_hold = False
                    elif confidence < float(args.air_mono_min_confidence):
                        air_weighted_counts["mono_hold_rejected_confidence"] += 1
                        allow_mono_hold = False
                    hold_step = 0.0
                    if allow_mono_hold and hold_step > float(args.air_mono_hold_max_step_px):
                        air_weighted_counts["mono_hold_rejected_step"] += 1
                        allow_mono_hold = False
                    if allow_mono_hold:
                        row = make_output_row(
                            int(frame_idx),
                            "air_mono_video_hold",
                            "air_3d_motion",
                            "air_mono_video_hold",
                            previous_final_px,
                            previous_final_field_m,
                            max(0.35, min(0.55, confidence)),
                            True,
                            "air_mono_video_hold",
                            cam1,
                            cam2,
                            owner,
                            previous_owner,
                            region,
                            agree_m,
                            0.0,
                        )
                        row["mode"] = "air"
                        row["physical_mode"] = "air"
                        row["air_recovery_source"] = "mono_video_hold"
                        row["air_recovery_reason"] = "air_mono_video_hold"
                        air_weighted_counts["mono_hold_used"] += 1
                        selected = Candidate(
                            camera="air",
                            image_point=None,
                            court_px=previous_final_px,
                            field_m=previous_final_field_m,
                            source="air_mono_video_hold",
                            confidence=max(0.35, min(0.55, confidence)),
                            gap_age=frame_gap,
                        )
            elif str(args.air_policy) in {"hold_short"} and previous_final_px is not None and previous_trusted_frame is not None:
                frame_gap = int(frame_idx) - int(previous_trusted_frame)
                if (
                    bool(int(args.air_allow_mono_video_hold))
                    and 0 <= frame_gap <= int(args.air_mono_hold_max_frames)
                    and (cam1_video.get("point") is not None or cam2_video.get("point") is not None)
                    and previous_final_field_m is not None
                ):
                    row = make_output_row(
                        int(frame_idx),
                        "air_mono_video_hold",
                        "air_3d_motion",
                        "air_mono_video_hold",
                        previous_final_px,
                        previous_final_field_m,
                        0.35,
                        True,
                        "air_mono_video_hold",
                        cam1,
                        cam2,
                        owner,
                        previous_owner,
                        region,
                        agree_m,
                        0.0,
                    )
                    row["mode"] = "air"
                    row["physical_mode"] = "air"
                    row["air_recovery_source"] = "mono_video_hold"
                    row["air_recovery_reason"] = "air_mono_video_hold"
                    selected = Candidate(
                        camera="air",
                        image_point=None,
                        court_px=previous_final_px,
                        field_m=previous_final_field_m,
                        source="air_mono_video_hold",
                        confidence=0.35,
                        gap_age=frame_gap,
                    )
                else:
                    row = make_air_hidden_row(
                        int(frame_idx),
                        "air_parallax_homography_disabled",
                        cam1,
                        cam2,
                        owner,
                        previous_owner,
                        region,
                        agree_m,
                        None,
                    )
                    selected = None
            else:
                reason = "air_video_interpolation_pending" if str(args.air_policy) in {"video_trail_interpolate", "hybrid", "hybrid_weighted"} else "air_parallax_homography_disabled"
                row = make_air_hidden_row(int(frame_idx), reason, cam1, cam2, owner, previous_owner, region, agree_m, None)
                selected = None
        elif bool(int(args.use_homography_disagreement_state)) and homography_state == "unknown":
            row = hidden_row(int(frame_idx), "homography_state_unknown", cam1, cam2, owner, previous_owner, region, agree_m, None)
            selected = None
        elif bool(int(args.use_homography_disagreement_state)) and homography_state == "uncertain" and previous_final_px is None:
            row = hidden_row(
                int(frame_idx),
                "homography_uncertain_no_stable_state",
                cam1,
                cam2,
                owner,
                previous_owner,
                region,
                agree_m,
                None,
            )
            selected = None
        elif str(args.ground_policy) == "weighted":
            row, selected = select_weighted_candidate(
                int(frame_idx),
                cam1,
                cam2,
                owner,
                previous_final_px,
                previous_trusted_frame,
                previous_owner,
                region,
                agree_m,
                args,
            )
        elif str(args.ground_policy) != "ownership":
            ownership_confident = not (
                str(args.ground_policy) == "hybrid"
                and owner in {"cam1", "cam2"}
                and closest_camera in {"cam1", "cam2"}
                and owner != closest_camera
            )
            use_owner_first = str(args.ground_policy) == "hybrid" and owner in {"cam1", "cam2", "overlap"} and ownership_confident
            row = None
            selected = None
            if use_owner_first:
                if owner == "overlap":
                    row, selected = select_overlap_candidate(
                        int(frame_idx), cam1, cam2, previous_final_px, previous_trusted_frame, previous_owner, agree_m, court_shape, args
                    )
                else:
                    row, selected = select_owner_candidate(
                        int(frame_idx), owner, cam1, cam2, previous_final_px, previous_trusted_frame, previous_owner, region, agree_m, args
                    )
                if row.get("trusted_for_display"):
                    row["ground_policy_decision"] = "ownership"
                    row["ground_policy_selected"] = "ownership"
                    owner_policy_used_count += 1
                else:
                    row = None
                    selected = None
            if row is None:
                row, selected = select_candidate_by_policy(
                    int(frame_idx),
                    "closest_to_previous" if str(args.ground_policy) == "closest_to_previous" else "best_candidate" if str(args.ground_policy) == "best_candidate" else "hybrid",
                    cam1,
                    cam2,
                    previous_final_px,
                    previous_trusted_frame,
                    previous_owner,
                    region,
                    agree_m,
                    args,
                )
                decision = str(row.get("ground_policy_selected", row.get("ground_policy_decision", args.ground_policy)))
                closest_previous_used_count += int("closest" in decision or "temporal_override" in decision)
                best_candidate_used_count += int("best" in decision)
        elif owner == "overlap":
            row, selected = select_overlap_candidate(
                int(frame_idx), cam1, cam2, previous_final_px, previous_trusted_frame, previous_owner, agree_m, court_shape, args
            )
            row["ground_policy_decision"] = "ownership"
            row["ground_policy_selected"] = "ownership"
            owner_policy_used_count += int(bool(row.get("trusted_for_display")))
        elif owner in {"cam1", "cam2"}:
            row, selected = select_owner_candidate(
                int(frame_idx), owner, cam1, cam2, previous_final_px, previous_trusted_frame, previous_owner, region, agree_m, args
            )
            row["ground_policy_decision"] = "ownership"
            row["ground_policy_selected"] = "ownership"
            owner_policy_used_count += int(bool(row.get("trusted_for_display")))
        else:
            row = hidden_row(
                int(frame_idx), "ownership_unknown", cam1, cam2, owner, previous_owner, region, agree_m, None
            )
            selected = None
        if row.get("ground_policy_decision") and not row.get("ground_policy_selected"):
            row["ground_policy_selected"] = row.get("ground_policy_decision")
        attach_homography_state(row, homography_info)
        attach_video_evidence(row, cam1_video, cam2_video)

        debug_rows.append(
            make_debug_row(
                int(frame_idx),
                raw_cam1,
                raw_cam2,
                cam1_track_map,
                cam2_track_map,
                cam2_frame_idx,
                cam1,
                cam2,
                cam1_source,
                cam2_source,
                previous_owner_before,
                previous_px_before,
                owner,
                region,
                owner_x_m,
                owner_reference,
                raw_owner,
                agree_m,
                homography_info,
                row,
                args,
            )
        )

        trusted_output_point = parse_point_2d(row.get("ball_court_px"))
        if (
            row.get("trusted_for_display")
            and trusted_output_point is not None
            and str(row.get("air_recovery_source")) != "mono_video_hold"
        ):
            previous_final_px = trusted_output_point
            previous_final_field_m = parse_point_2d(row.get("ball_field_m"))
            previous_trusted_frame = int(frame_idx)
            if selected is not None and selected.camera in {"cam1", "cam2"}:
                previous_owner = selected.camera
            elif str(row.get("owner_camera")) in {"cam1", "cam2"}:
                previous_owner = str(row.get("owner_camera"))
            short_gap_final_used += int(
                any(
                    str(source) in {"track_short_gap_predicted", "court_short_gap"}
                    for source in list(row.get("final_measurement_sources") or [])
                )
            )
        source_counts[str(row.get("source", "missing"))] += 1
        owner_counts[str(row.get("owner_camera", "unknown"))] += 1
        reason_counts[str(row.get("selection_reason", "unknown"))] += 1
        nonowner_fallback_used += int(row.get("source") == "range_nonowner_fallback")
        overlap_blend_used += int(row.get("source") == "range_overlap_blend")
        reason = str(row.get("selection_reason", ""))
        candidate_step_rejected += int("step_rejected" in reason)
        overlap_disagreement_rejected += int(reason == "overlap_disagreement")
        air_parallax_hidden_count += int(str(row.get("homography_state")) == "air" and not row.get("trusted_for_display"))
        ground_range_owner_used_count += int(
            str(row.get("homography_state")) == "ground"
            and str(row.get("source")) in {"range_owner_cam1", "range_owner_cam2", "range_overlap_blend", "range_nonowner_fallback"}
            and bool(row.get("trusted_for_display"))
        )
        homography_air_misuse_count += int(
            str(row.get("homography_state")) == "air"
            and str(row.get("source")) in {"range_owner_cam1", "range_owner_cam2", "range_overlap_blend", "range_nonowner_fallback"}
            and bool(row.get("trusted_for_display"))
        )
        rows.append(row)

    air_video_interpolated_count = recover_air_video_trail_interpolation(rows, court_shape, args)
    air_mono_hold_post_rejected = reject_bad_air_mono_holds(rows, args)
    air_weighted_counts["interpolation_used"] = int(air_video_interpolated_count)
    air_weighted_counts["mono_hold_rejected_step"] += int(air_mono_hold_post_rejected)
    source_counts = Counter(str(row.get("source", "missing")) for row in rows)
    owner_counts = Counter(str(row.get("owner_camera", "unknown")) for row in rows)
    reason_counts = Counter(str(row.get("selection_reason", "unknown")) for row in rows)
    air_parallax_hidden_count = int(sum(1 for row in rows if str(row.get("homography_state")) == "air" and not row.get("trusted_for_display")))
    ground_range_owner_used_count = int(
        sum(
            1
            for row in rows
            if str(row.get("homography_state")) == "ground"
            and str(row.get("source"))
            in {
                "range_owner_cam1",
                "range_owner_cam2",
                "range_overlap_blend",
                "range_nonowner_fallback",
                "range_closest_to_previous_cam1",
                "range_closest_to_previous_cam2",
                "range_best_candidate_cam1",
                "range_best_candidate_cam2",
                "range_hybrid_cam1",
                "range_hybrid_cam2",
                "range_weighted_cam1",
                "range_weighted_cam2",
            }
            and bool(row.get("trusted_for_display"))
        )
    )
    homography_air_misuse_count = int(
        sum(
            1
            for row in rows
            if str(row.get("homography_state")) == "air"
            and str(row.get("source"))
            in {
                "range_owner_cam1",
                "range_owner_cam2",
                "range_overlap_blend",
                "range_nonowner_fallback",
                "range_closest_to_previous_cam1",
                "range_closest_to_previous_cam2",
                "range_best_candidate_cam1",
                "range_best_candidate_cam2",
                "range_hybrid_cam1",
                "range_hybrid_cam2",
                "range_weighted_cam1",
                "range_weighted_cam2",
            }
            and bool(row.get("trusted_for_display"))
        )
    )
    air_stereo_3d_used = int(sum(1 for row in rows if str(row.get("source")) == "air_stereo_3d" and row.get("trusted_for_display")))
    air_mono_hold_used = int(sum(1 for row in rows if str(row.get("source")) == "air_mono_video_hold" and row.get("trusted_for_display")))
    air_weighted_counts["hidden_after_recovery"] = int(
        sum(1 for row in rows if str(row.get("homography_state")) == "air" and not row.get("trusted_for_display"))
    )
    weighted_rows = [row for row in rows if str(row.get("ground_policy_decision")) == "weighted"]
    weighted_score_values = [
        float(row.get("weighted_selected_score"))
        for row in weighted_rows
        if row.get("weighted_selected_score") is not None and math.isfinite(float(row.get("weighted_selected_score")))
    ]
    weighted_ground_policy = {
        "enabled": bool(str(args.ground_policy) == "weighted"),
        "cam1_selected": int(sum(1 for row in weighted_rows if row.get("weighted_selected_camera") == "cam1" and row.get("trusted_for_display"))),
        "cam2_selected": int(sum(1 for row in weighted_rows if row.get("weighted_selected_camera") == "cam2" and row.get("trusted_for_display"))),
        "owner_selected": int(
            sum(
                1
                for row in weighted_rows
                if row.get("weighted_selected_camera") in {"cam1", "cam2"}
                and row.get("weighted_selected_camera") == row.get("owner_camera")
                and row.get("trusted_for_display")
            )
        ),
        "nonowner_selected": int(
            sum(
                1
                for row in weighted_rows
                if row.get("weighted_selected_camera") in {"cam1", "cam2"}
                and row.get("owner_camera") in {"cam1", "cam2"}
                and row.get("weighted_selected_camera") != row.get("owner_camera")
                and row.get("trusted_for_display")
            )
        ),
        "continuity_overrode_owner": int(
            sum(
                1
                for row in weighted_rows
                if row.get("weighted_selection_reason") == "weighted_continuity_or_quality_selected"
                and row.get("owner_camera") in {"cam1", "cam2"}
                and row.get("weighted_selected_camera") != row.get("owner_camera")
                and row.get("trusted_for_display")
            )
        ),
        "hidden_low_score": int(sum(1 for row in weighted_rows if row.get("selection_reason") == "weighted_low_score")),
        "score_stats": stats(weighted_score_values),
    }

    report = {
        "fusion_mode": "range_ownership",
        "module": "ball_range_ownership_fusion.py",
        "inputs": {
            "cam1_detections": cam1_path,
            "cam2_detections": cam2_path,
            "cam1_track_2d": cam1_track_path,
            "cam2_track_2d": cam2_track_path,
            "cam1_court_track": cam1_court_track_path,
            "cam2_court_track": cam2_court_track_path,
            "homography": PATH_HOMOGRAPHY_MATRIX,
            "court_shape": [int(court_shape[0]), int(court_shape[1])],
            "court_width_m": float(args.court_width_m),
            "court_height_m": float(args.court_height_m),
        },
        "config": {
            "cam1_side": str(args.cam1_side),
            "cam2_side": str(args.cam2_side),
            "ownership_split_m": float(args.ownership_split_m),
            "ownership_overlap_m": float(args.ownership_overlap_m),
            "ownership_hysteresis_m": float(args.ownership_hysteresis_m),
            "agreement_threshold_m": float(args.agreement_threshold_m),
            "max_step_px": float(args.max_step_px),
            "max_gap_frames": int(args.max_gap_frames),
            "allow_nonowner_temporal_fallback": bool(int(args.allow_nonowner_temporal_fallback)),
            "nonowner_max_step_px": float(args.nonowner_max_step_px),
            "use_2d_track": bool(int(args.use_2d_track)),
            "allow_short_gap_track_as_candidate": bool(int(args.allow_short_gap_track_as_candidate)),
            "allow_short_gap_track_as_final": bool(int(args.allow_short_gap_track_as_final)),
            "short_gap_max_age": int(args.short_gap_max_age),
            "short_gap_max_step_px": float(args.short_gap_max_step_px),
            "cam2_shift": int(args.cam2_shift),
            "prefer_court_track": bool(int(args.prefer_court_track)),
            "use_homography_disagreement_state": bool(int(args.use_homography_disagreement_state)),
            "ground_agreement_m": float(args.ground_agreement_m),
            "air_disagreement_m": float(args.air_disagreement_m),
            "air_enter_frames": int(args.air_enter_frames),
            "ground_enter_frames": int(args.ground_enter_frames),
            "air_policy": str(args.air_policy),
            "air_stereo_max_reproj_px": float(args.air_stereo_max_reproj_px),
            "air_max_step_px": float(args.air_max_step_px),
            "air_max_gap_fill_frames": int(args.air_max_gap_fill_frames),
            "air_allow_mono_video_hold": bool(int(args.air_allow_mono_video_hold)),
            "air_mono_hold_max_frames": int(args.air_mono_hold_max_frames),
            "air_mono_hold_max_step_px": float(args.air_mono_hold_max_step_px),
            "air_mono_min_confidence": float(args.air_mono_min_confidence),
            "air_interpolate_max_gap_frames": int(args.air_interpolate_max_gap_frames),
            "air_interpolate_require_bracketed": bool(int(args.air_interpolate_require_bracketed)),
            "ground_policy": str(args.ground_policy),
            "ownership_weight": float(args.ownership_weight),
            "continuity_weight": float(args.continuity_weight),
            "source_quality_weight": float(args.source_quality_weight),
            "confidence_weight": float(args.confidence_weight),
            "agreement_weight": float(args.agreement_weight),
            "step_penalty_weight": float(args.step_penalty_weight),
            "weighted_max_step_px": float(args.weighted_max_step_px),
            "weighted_min_score": float(args.weighted_min_score),
        },
        "source_counts": dict(source_counts),
        "owner_counts": dict(owner_counts),
        "measurement_source_counts": dict(measurement_counts),
        "selection_reason_counts": dict(reason_counts),
        "agreement_stats_m": stats(agreement_values),
        "step_stats_px": step_stats(rows),
        "trusted_display_count": int(
            sum(1 for row in rows if row.get("trusted_for_display") and parse_point_2d(row.get("ball_court_px")) is not None)
        ),
        "hidden_count": int(sum(1 for row in rows if not row.get("trusted_for_display"))),
        "short_gap_candidates_seen": int(short_gap_candidates_seen),
        "short_gap_final_used": int(short_gap_final_used),
        "nonowner_fallback_used": int(nonowner_fallback_used),
        "overlap_blend_used": int(overlap_blend_used),
        "candidate_step_rejected": int(candidate_step_rejected),
        "overlap_disagreement_rejected": int(overlap_disagreement_rejected),
        "air_parallax_hidden_count": int(air_parallax_hidden_count),
        "air_stereo_3d_used": int(air_stereo_3d_used),
        "air_video_trail_interpolated_count": int(air_video_interpolated_count),
        "air_mono_hold_post_rejected_count": int(air_mono_hold_post_rejected),
        "air_mono_hold_used": int(air_mono_hold_used),
        "ground_range_owner_used_count": int(ground_range_owner_used_count),
        "homography_air_misuse_count": int(homography_air_misuse_count),
        "ground_policy": str(args.ground_policy),
        "owner_policy_used_count": int(owner_policy_used_count),
        "closest_previous_used_count": int(closest_previous_used_count),
        "best_candidate_used_count": int(best_candidate_used_count),
        "ownership_disagreed_with_closest_previous_count": int(ownership_disagreed_with_closest_previous_count),
        "ownership_likely_wrong_frames": ownership_likely_wrong_frames,
        "weighted_ground_policy": weighted_ground_policy,
        "air_recovery_weighted": dict(air_weighted_counts),
        "homography_disagreement": homography_disagreement_report(rows),
        "sample_rows": rows[:SAMPLE_ROWS_LIMIT],
    }
    report.update(build_debug_report_sections(rows, debug_rows))
    return rows, report, debug_rows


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


def parse_debug_frames(value: str) -> Optional[set[int]]:
    text = str(value or "").strip()
    if not text:
        return None
    frames: set[int] = set()
    for chunk in text.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            lo_text, hi_text = part.split("-", 1)
            try:
                lo = int(lo_text.strip())
                hi = int(hi_text.strip())
            except ValueError:
                continue
            if hi < lo:
                lo, hi = hi, lo
            frames.update(range(lo, hi + 1))
        else:
            try:
                frames.add(int(part))
            except ValueError:
                continue
    return frames


def filter_debug_rows(rows: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    frame_filter = parse_debug_frames(args.debug_frames)
    selected = [row for row in rows if frame_filter is None or int(row.get("frame_idx", -1)) in frame_filter]
    max_rows = int(args.debug_max_rows)
    if max_rows > 0:
        selected = selected[:max_rows]
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Range ownership homography fusion for two-camera ball tracking.")
    parser.add_argument("--cam1-detections", default="")
    parser.add_argument("--cam2-detections", default="")
    parser.add_argument("--cam1-track-2d", default="")
    parser.add_argument("--cam2-track-2d", default="")
    parser.add_argument("--cam1-court-track", default=os.path.join(DEFAULT_OUTPUT_DIR, "ball_court_track_cam1.jsonl"))
    parser.add_argument("--cam2-court-track", default=os.path.join(DEFAULT_OUTPUT_DIR, "ball_court_track_cam2.jsonl"))
    parser.add_argument("--prefer-court-track", type=int, default=1)
    parser.add_argument("--output-jsonl", default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--output-report", default=DEFAULT_OUTPUT_REPORT)
    parser.add_argument("--frames", default="")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--cam2-shift", type=int, default=0)
    parser.add_argument("--court-width-m", type=float, default=45.0)
    parser.add_argument("--court-height-m", type=float, default=25.5)
    parser.add_argument("--cam1-side", choices=["left", "right"], default="right")
    parser.add_argument("--cam2-side", choices=["left", "right"], default="left")
    parser.add_argument("--ownership-split-m", type=float, default=None)
    parser.add_argument("--ownership-overlap-m", type=float, default=4.0)
    parser.add_argument("--ownership-hysteresis-m", type=float, default=2.0)
    parser.add_argument("--agreement-threshold-m", type=float, default=2.0)
    parser.add_argument("--max-step-px", type=float, default=90.0)
    parser.add_argument("--max-gap-frames", type=int, default=12)
    parser.add_argument("--allow-nonowner-temporal-fallback", type=int, default=1)
    parser.add_argument("--nonowner-max-step-px", type=float, default=None)
    parser.add_argument("--use-2d-track", type=int, default=1)
    parser.add_argument("--allow-short-gap-track-as-candidate", type=int, default=1)
    parser.add_argument("--allow-short-gap-track-as-final", type=int, default=0)
    parser.add_argument("--short-gap-max-age", type=int, default=2)
    parser.add_argument("--short-gap-max-step-px", type=float, default=60.0)
    parser.add_argument("--use-homography-disagreement-state", type=int, default=1)
    parser.add_argument("--ground-agreement-m", type=float, default=2.0)
    parser.add_argument("--air-disagreement-m", type=float, default=4.0)
    parser.add_argument("--air-enter-frames", type=int, default=2)
    parser.add_argument("--ground-enter-frames", type=int, default=3)
    parser.add_argument("--air-policy", choices=["hide", "stereo_3d", "video_trail_interpolate", "hybrid", "hybrid_weighted", "hold_short", "stereo_or_hide", "interpolate_only"], default="hybrid_weighted")
    parser.add_argument("--air-stereo-max-reproj-px", type=float, default=10.0)
    parser.add_argument("--air-max-step-px", type=float, default=140.0)
    parser.add_argument("--air-max-gap-fill-frames", type=int, default=8)
    parser.add_argument("--air-allow-mono-video-hold", type=int, default=1)
    parser.add_argument("--air-mono-hold-max-frames", type=int, default=3)
    parser.add_argument("--air-mono-hold-max-step-px", type=float, default=70.0)
    parser.add_argument("--air-mono-min-confidence", type=float, default=0.45)
    parser.add_argument("--air-interpolate-max-gap-frames", type=int, default=10)
    parser.add_argument("--air-interpolate-require-bracketed", type=int, default=1)
    parser.add_argument("--ground-policy", choices=["ownership", "closest_to_previous", "best_candidate", "hybrid", "weighted"], default="weighted")
    parser.add_argument("--ownership-weight", type=float, default=0.35)
    parser.add_argument("--continuity-weight", type=float, default=0.35)
    parser.add_argument("--source-quality-weight", type=float, default=0.15)
    parser.add_argument("--confidence-weight", type=float, default=0.10)
    parser.add_argument("--agreement-weight", type=float, default=0.05)
    parser.add_argument("--step-penalty-weight", type=float, default=0.35)
    parser.add_argument("--weighted-max-step-px", type=float, default=130.0)
    parser.add_argument("--weighted-min-score", type=float, default=0.35)
    parser.add_argument("--debug-range-decisions", type=int, default=0)
    parser.add_argument("--debug-output-jsonl", default=DEFAULT_DEBUG_JSONL)
    parser.add_argument("--debug-max-rows", type=int, default=0)
    parser.add_argument("--debug-frames", default="")
    args = parser.parse_args()
    if not args.cam1_detections:
        args.cam1_detections = find_latest_detection_file(1) or ""
    if not args.cam2_detections:
        args.cam2_detections = find_latest_detection_file(2) or ""
    if not args.cam1_detections:
        raise FileNotFoundError("No cam1 detection PKL found. Run saveDetections.py for cam1 first.")
    if not args.cam2_detections:
        raise FileNotFoundError("No cam2 detection PKL found. Run saveDetections.py for cam2 first.")
    if args.nonowner_max_step_px is None:
        args.nonowner_max_step_px = float(args.max_step_px)
    return args


def main() -> None:
    args = parse_args()
    rows, report, debug_rows = process(args)
    write_jsonl(args.output_jsonl, rows)
    if bool(int(args.debug_range_decisions)):
        selected_debug_rows = filter_debug_rows(debug_rows, args)
        write_jsonl(args.debug_output_jsonl, selected_debug_rows)
        report["debug_output"] = {
            "enabled": True,
            "path": str(args.debug_output_jsonl),
            "rows_written": int(len(selected_debug_rows)),
            "debug_max_rows": int(args.debug_max_rows),
            "debug_frames": str(args.debug_frames),
        }
    else:
        report["debug_output"] = {
            "enabled": False,
            "path": str(args.debug_output_jsonl),
            "rows_written": 0,
        }
    write_report(args.output_report, report)
    log(f"wrote rows={len(rows)} to {args.output_jsonl}")
    if bool(int(args.debug_range_decisions)):
        log(f"wrote debug rows to {args.debug_output_jsonl}")
    log(f"wrote report to {args.output_report}")
    log(f"source_counts={report.get('source_counts')}")
    log(f"owner_counts={report.get('owner_counts')}")
    log(f"step_stats_px={report.get('step_stats_px')}")


if __name__ == "__main__":
    main()
