"""End-to-end quality audit for the final range ownership fusion output.

This script is read-only. It compares raw range-fusion rows, smoothed viewer
rows, per-frame decision debug rows, and per-camera court tracks to identify
ground smoothing lag, hidden air evidence, ownership/continuity conflicts, and
candidate-to-final alignment problems.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_DIR = "data/videos/ball_2d_map_fusion"
DEFAULT_RAW_JSONL = f"{DEFAULT_DIR}/ball_range_ownership_fused.jsonl"
DEFAULT_SMOOTHED_JSONL = f"{DEFAULT_DIR}/ball_range_ownership_smoothed.jsonl"
DEFAULT_DEBUG_JSONL = f"{DEFAULT_DIR}/range_ownership_decision_debug.jsonl"
DEFAULT_CAM1_COURT = f"{DEFAULT_DIR}/ball_court_track_cam1.jsonl"
DEFAULT_CAM2_COURT = f"{DEFAULT_DIR}/ball_court_track_cam2.jsonl"
DEFAULT_OUTPUT_JSON = f"{DEFAULT_DIR}/final_fusion_quality_report.json"
DEFAULT_OUTPUT_TXT = f"{DEFAULT_DIR}/final_fusion_quality_summary.txt"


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


def stats(values: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return {
        "count": int(len(clean)),
        "mean": float(sum(clean) / len(clean)) if clean else None,
        "median": percentile(clean, 50.0),
        "p90": percentile(clean, 90.0),
        "p95": percentile(clean, 95.0),
        "max": percentile(clean, 100.0),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                row["frame_idx"] = int(row.get("frame_idx"))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            rows.append(row)
    rows.sort(key=lambda row: int(row["frame_idx"]))
    return rows


def by_frame(rows: Iterable[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    return {int(row["frame_idx"]): row for row in rows if "frame_idx" in row}


def hidden_runs(rows: Sequence[Dict[str, Any]], limit: int = 12) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    start: Optional[int] = None
    end: Optional[int] = None
    reasons: Counter = Counter()
    for row in rows:
        hidden = not bool(row.get("trusted_for_display")) or parse_point(row.get("ball_court_px")) is None
        frame_idx = int(row.get("frame_idx", 0))
        if hidden:
            if start is None:
                start = frame_idx
                reasons = Counter()
            end = frame_idx
            reasons[str(row.get("selection_reason") or row.get("smoothing_hidden_reason") or "unknown")] += 1
            continue
        if start is not None and end is not None:
            runs.append(
                {
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "length": int(end - start + 1),
                    "reason_counts": dict(reasons),
                }
            )
            start = end = None
    if start is not None and end is not None:
        runs.append(
            {
                "start_frame": int(start),
                "end_frame": int(end),
                "length": int(end - start + 1),
                "reason_counts": dict(reasons),
            }
        )
    runs.sort(key=lambda item: int(item["length"]), reverse=True)
    return runs[:limit]


def point_has_video(row: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(row, dict):
        return False
    return parse_point(row.get("video_track_px")) is not None or parse_point(row.get("center_undist_newK")) is not None


def candidate_point(row: Dict[str, Any], camera: str) -> Optional[Tuple[float, float]]:
    debug_candidate = row.get(camera, {}) if camera in {"cam1", "cam2"} else {}
    point = parse_point(debug_candidate.get("candidate_court_px"))
    if point is not None:
        return point
    return parse_point(row.get(f"{camera}_court_px"))


def selected_candidate_distance(row: Dict[str, Any], final_point: Optional[Tuple[float, float]]) -> Optional[float]:
    if final_point is None:
        return None
    selected = str(row.get("weighted_selected_camera") or row.get("owner_camera") or "")
    if selected not in {"cam1", "cam2"}:
        source = str(row.get("source", ""))
        if source.endswith("cam1"):
            selected = "cam1"
        elif source.endswith("cam2"):
            selected = "cam2"
    if selected not in {"cam1", "cam2"}:
        return None
    return point_distance(final_point, candidate_point(row, selected))


def closest_candidate_distance(row: Dict[str, Any], final_point: Optional[Tuple[float, float]]) -> Optional[float]:
    if final_point is None:
        return None
    distances = [
        point_distance(final_point, candidate_point(row, "cam1")),
        point_distance(final_point, candidate_point(row, "cam2")),
    ]
    clean = [float(v) for v in distances if v is not None and math.isfinite(float(v))]
    return min(clean) if clean else None


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    raw_rows = load_jsonl(Path(args.raw_jsonl))
    smoothed_rows = load_jsonl(Path(args.smoothed_jsonl))
    debug_rows = load_jsonl(Path(args.decision_debug_jsonl))
    cam1_court = by_frame(load_jsonl(Path(args.court_track_cam1)))
    cam2_court = by_frame(load_jsonl(Path(args.court_track_cam2)))

    raw_by_frame = by_frame(raw_rows)
    smooth_by_frame = by_frame(smoothed_rows)
    debug_by_frame = by_frame(debug_rows)
    all_frames = sorted(set(raw_by_frame) | set(smooth_by_frame))

    ground_lag_values: List[float] = []
    ground_lag_frames: List[Dict[str, Any]] = []
    ground_lag_by_source: Dict[str, List[float]] = defaultdict(list)
    selected_distances: List[float] = []
    closest_distances: List[float] = []
    misaligned: List[Dict[str, Any]] = []
    transition_frames: List[Dict[str, Any]] = []
    air_reject_reasons: Counter = Counter()
    ownership_suspicion: List[Dict[str, Any]] = []
    owner_switch_count = 0
    hard_owner_but_continuity_better = 0

    air_frames = 0
    air_visible_raw = 0
    air_visible_smoothed = 0
    air_hidden = 0
    air_hidden_with_any_video = 0
    air_hidden_with_both_video = 0
    air_hidden_with_one_video = 0
    air_stereo = 0
    air_interp = 0
    air_hold = 0

    previous_source = None
    previous_mode = None
    for frame in all_frames:
        raw = raw_by_frame.get(frame, {})
        smooth = smooth_by_frame.get(frame, {})
        debug = debug_by_frame.get(frame, {})
        state = str(smooth.get("homography_state") or raw.get("homography_state") or debug.get("homography_state") or "")
        raw_point = parse_point(raw.get("ball_court_px"))
        smooth_point = parse_point(smooth.get("ball_court_px"))
        raw_visible = bool(raw.get("trusted_for_display")) and raw_point is not None
        smooth_visible = bool(smooth.get("trusted_for_display")) and smooth_point is not None
        mode = str(smooth.get("physical_mode") or raw.get("physical_mode") or raw.get("mode") or "")

        if state == "air":
            air_frames += 1
            air_visible_raw += int(raw_visible)
            air_visible_smoothed += int(smooth_visible)
            air_stereo += int(str(raw.get("air_recovery_source")) == "stereo_3d" and raw_visible)
            air_interp += int(str(raw.get("air_recovery_source")) == "video_trail_interpolate" and raw_visible)
            air_hold += int(str(raw.get("air_recovery_source")) == "mono_video_hold" and raw_visible)
            if not smooth_visible:
                air_hidden += 1
                reason = str(raw.get("air_recovery_reason") or raw.get("selection_reason") or "unknown")
                air_reject_reasons[reason] += 1
                cam1_video = point_has_video(cam1_court.get(frame)) or parse_point(raw.get("cam1_air_video_track_px")) is not None
                cam2_video = point_has_video(cam2_court.get(frame)) or parse_point(raw.get("cam2_air_video_track_px")) is not None
                air_hidden_with_any_video += int(cam1_video or cam2_video)
                air_hidden_with_both_video += int(cam1_video and cam2_video)
                air_hidden_with_one_video += int((cam1_video or cam2_video) and not (cam1_video and cam2_video))

        if mode == "ground" and raw_visible and smooth_visible:
            distance = point_distance(raw_point, smooth_point)
            if distance is not None:
                ground_lag_values.append(distance)
                ground_lag_by_source[str(smooth.get("smoothing_source", "missing"))].append(float(distance))
                if distance >= float(args.lag_frame_threshold_px):
                    ground_lag_frames.append(
                        {
                            "frame_idx": int(frame),
                            "raw_to_smoothed_px": float(distance),
                            "source": raw.get("source"),
                            "smoothing_source": smooth.get("smoothing_source"),
                            "raw_court_px": raw.get("ball_court_px"),
                            "smoothed_court_px": smooth.get("ball_court_px"),
                        }
                    )

        align_row = dict(raw)
        align_row.update({k: v for k, v in debug.items() if k in {"cam1", "cam2"}})
        selected_distance = selected_candidate_distance(align_row, smooth_point)
        closest_distance = closest_candidate_distance(align_row, smooth_point)
        if selected_distance is not None:
            selected_distances.append(selected_distance)
        if closest_distance is not None:
            closest_distances.append(closest_distance)
        if selected_distance is not None and closest_distance is not None and selected_distance - closest_distance >= 15.0:
            misaligned.append(
                {
                    "frame_idx": int(frame),
                    "selected_distance_px": float(selected_distance),
                    "closest_distance_px": float(closest_distance),
                    "source": raw.get("source"),
                    "owner_camera": raw.get("owner_camera"),
                    "weighted_selected_camera": raw.get("weighted_selected_camera"),
                }
            )

        source = str(raw.get("source", "missing"))
        if previous_source is not None and (source != previous_source or mode != previous_mode):
            transition_frames.append(
                {
                    "frame_idx": int(frame),
                    "prev_source": previous_source,
                    "source": source,
                    "prev_mode": previous_mode,
                    "mode": mode,
                }
            )
        previous_source = source
        previous_mode = mode

    for debug in debug_rows:
        ownership = debug.get("ownership", {})
        cam1 = debug.get("cam1", {})
        cam2 = debug.get("cam2", {})
        selection = debug.get("selection", {})
        if ownership.get("owner_switched"):
            owner_switch_count += 1
        owner = str(ownership.get("owner_after_hysteresis", "unknown"))
        selected = str(selection.get("selected_camera", "none"))
        cam_steps = {
            "cam1": cam1.get("candidate_step_from_prev_px"),
            "cam2": cam2.get("candidate_step_from_prev_px"),
        }
        try:
            owner_step = float(cam_steps.get(owner)) if owner in cam_steps and cam_steps.get(owner) is not None else None
        except (TypeError, ValueError):
            owner_step = None
        other = "cam2" if owner == "cam1" else "cam1" if owner == "cam2" else "unknown"
        try:
            other_step = float(cam_steps.get(other)) if other in cam_steps and cam_steps.get(other) is not None else None
        except (TypeError, ValueError):
            other_step = None
        if owner in {"cam1", "cam2"} and selected == owner and owner_step is not None and other_step is not None:
            if other_step + 15.0 < owner_step:
                hard_owner_but_continuity_better += 1
                if len(ownership_suspicion) < 60:
                    ownership_suspicion.append(
                        {
                            "frame_idx": int(debug.get("frame_idx", 0)),
                            "owner": owner,
                            "selected": selected,
                            "owner_step_px": float(owner_step),
                            "other_camera": other,
                            "other_step_px": float(other_step),
                            "selection_reason": selection.get("selection_reason"),
                        }
                    )

    ground_lag_frames.sort(key=lambda item: float(item["raw_to_smoothed_px"]), reverse=True)
    misaligned.sort(key=lambda item: float(item["selected_distance_px"]) - float(item["closest_distance_px"]), reverse=True)

    recommendations: List[str] = []
    lag_stats = stats(ground_lag_values)
    lag_source_stats = {source: stats(values) for source, values in sorted(ground_lag_by_source.items())}
    median_consensus_p95 = lag_source_stats.get("median_consensus", {}).get("p95")
    gaussian_p95 = lag_source_stats.get("gaussian_final", {}).get("p95")
    if lag_stats["p95"] is not None and float(lag_stats["p95"]) > 15.0:
        if median_consensus_p95 is not None and float(median_consensus_p95) > 30.0:
            recommendations.append("Large ground displacement is mostly median_consensus/outlier replacement; inspect candidate flips and outlier_distance before reducing Gaussian smoothing further.")
        elif gaussian_p95 is not None and float(gaussian_p95) > 15.0:
            recommendations.append("Ground Gaussian smoothing is moving anchors too far; keep adaptive smoothing enabled or reduce ground_final_smooth_half.")
        else:
            recommendations.append("Ground has isolated large raw-to-smoothed displacement; inspect top lag frames before changing smoothing.")
    if air_hidden_with_any_video > 0:
        recommendations.append("Air is hidden even with video evidence; test hybrid_weighted air recovery with short mono hold and bracketed interpolation.")
    if hard_owner_but_continuity_better > 0:
        recommendations.append("Ownership is sometimes worse than continuity; use weighted ground candidate selection.")
    if not recommendations:
        recommendations.append("No single severe metric dominates; inspect top lag/misalignment frames visually.")

    return {
        "inputs": {
            "raw_jsonl": str(args.raw_jsonl),
            "smoothed_jsonl": str(args.smoothed_jsonl),
            "decision_debug_jsonl": str(args.decision_debug_jsonl),
            "court_track_cam1": str(args.court_track_cam1),
            "court_track_cam2": str(args.court_track_cam2),
            "raw_rows": int(len(raw_rows)),
            "smoothed_rows": int(len(smoothed_rows)),
            "debug_rows": int(len(debug_rows)),
        },
        "ground_smoothing_lag": {
            "ground_visible_frames": int(len(ground_lag_values)),
            "mean_raw_to_smoothed_px": lag_stats["mean"],
            "median_raw_to_smoothed_px": lag_stats["median"],
            "p90_raw_to_smoothed_px": lag_stats["p90"],
            "p95_raw_to_smoothed_px": lag_stats["p95"],
            "max_raw_to_smoothed_px": lag_stats["max"],
            "by_smoothing_source": lag_source_stats,
            "top_lag_frames": ground_lag_frames[:30],
        },
        "air_visibility": {
            "air_frames": int(air_frames),
            "air_visible_raw": int(air_visible_raw),
            "air_visible_smoothed": int(air_visible_smoothed),
            "air_hidden": int(air_hidden),
            "air_recovered_by_stereo": int(air_stereo),
            "air_recovered_by_interpolation": int(air_interp),
            "air_recovered_by_mono_hold": int(air_hold),
            "air_hidden_with_any_video_track": int(air_hidden_with_any_video),
            "air_hidden_with_both_video_tracks": int(air_hidden_with_both_video),
            "air_hidden_with_one_video_track": int(air_hidden_with_one_video),
            "air_reject_reason_counts": dict(air_reject_reasons),
        },
        "ownership_quality": {
            "owner_switch_count": int(owner_switch_count),
            "ownership_vs_closest_previous_disagreements": int(
                sum(1 for row in raw_rows if row.get("owner_camera") != row.get("weighted_selected_camera") and row.get("weighted_selected_camera") in {"cam1", "cam2"})
            ),
            "hard_owner_selected_but_continuity_better": int(hard_owner_but_continuity_better),
            "top_ownership_suspicion_frames": ownership_suspicion,
        },
        "candidate_alignment": {
            "final_to_selected_candidate_distance_px": stats(selected_distances),
            "final_to_closest_candidate_distance_px": stats(closest_distances),
            "top_misaligned_frames": misaligned[:30],
        },
        "smoothing_source_analysis": {
            "source_counts_before": dict(Counter(str(row.get("source", "missing")) for row in raw_rows)),
            "source_counts_after": dict(Counter(str(row.get("source", "missing")) for row in smoothed_rows)),
            "smoothing_source_counts_after": dict(Counter(str(row.get("smoothing_source", "missing")) for row in smoothed_rows)),
            "hidden_runs": hidden_runs(smoothed_rows),
            "transition_frames": transition_frames[:120],
        },
        "recommendations": recommendations,
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary(path: Path, report: Dict[str, Any]) -> None:
    ground = report.get("ground_smoothing_lag", {})
    air = report.get("air_visibility", {})
    ownership = report.get("ownership_quality", {})
    lines = [
        "Final Fusion Quality Audit",
        "",
        "Is ground too smoothed?",
        f"  ground visible={ground.get('ground_visible_frames')} mean lag={ground.get('mean_raw_to_smoothed_px')} p90={ground.get('p90_raw_to_smoothed_px')} p95={ground.get('p95_raw_to_smoothed_px')} max={ground.get('max_raw_to_smoothed_px')}",
        f"  lag by smoothing source={ground.get('by_smoothing_source')}",
        "",
        "Is air missing because evidence is absent or gates are strict?",
        f"  air frames={air.get('air_frames')} visible_raw={air.get('air_visible_raw')} visible_smoothed={air.get('air_visible_smoothed')} hidden={air.get('air_hidden')}",
        f"  hidden with any video={air.get('air_hidden_with_any_video_track')} both video={air.get('air_hidden_with_both_video_tracks')} one video={air.get('air_hidden_with_one_video_track')}",
        f"  reject reasons={air.get('air_reject_reason_counts')}",
        "",
        "Is ownership harming candidate selection?",
        f"  owner switches={ownership.get('owner_switch_count')} hard-owner-continuity conflicts={ownership.get('hard_owner_selected_but_continuity_better')}",
        "",
        "Which parameter should change first?",
    ]
    for rec in report.get("recommendations", []):
        lines.append(f"  - {rec}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit final range ownership fusion quality.")
    parser.add_argument("--raw-jsonl", default=DEFAULT_RAW_JSONL)
    parser.add_argument("--smoothed-jsonl", default=DEFAULT_SMOOTHED_JSONL)
    parser.add_argument("--decision-debug-jsonl", default=DEFAULT_DEBUG_JSONL)
    parser.add_argument("--court-track-cam1", default=DEFAULT_CAM1_COURT)
    parser.add_argument("--court-track-cam2", default=DEFAULT_CAM2_COURT)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-txt", default=DEFAULT_OUTPUT_TXT)
    parser.add_argument("--lag-frame-threshold-px", type=float, default=15.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    write_json(Path(args.output_json), report)
    write_summary(Path(args.output_txt), report)
    print(f"[FINAL-FUSION-QUALITY] wrote {args.output_json}")
    print(f"[FINAL-FUSION-QUALITY] wrote {args.output_txt}")


if __name__ == "__main__":
    main()
