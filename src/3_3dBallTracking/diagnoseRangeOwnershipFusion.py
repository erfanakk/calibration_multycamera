"""Structured diagnostics for range-ownership ball fusion decisions.

This script is read-only: it consumes the range ownership JSONL/report and
optional per-frame decision debug JSONL, then writes a compact JSON/TXT report
focused on hidden-frame causes and safe coverage-recovery opportunities.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_DIR = "data/videos/ball_2d_map_fusion"
DEFAULT_FUSION_JSONL = f"{DEFAULT_DIR}/ball_range_ownership_fused.jsonl"
DEFAULT_FUSION_REPORT = f"{DEFAULT_DIR}/ball_range_ownership_fused_report.json"
DEFAULT_DEBUG_JSONL = f"{DEFAULT_DIR}/range_ownership_decision_debug.jsonl"
DEFAULT_OUTPUT_JSON = f"{DEFAULT_DIR}/range_ownership_logic_diagnosis_report.json"
DEFAULT_OUTPUT_TXT = f"{DEFAULT_DIR}/range_ownership_logic_diagnosis_summary.txt"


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


def step_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    steps: List[float] = []
    valid = 0
    for row in rows:
        if parse_point(row.get("ball_court_px")) is not None:
            valid += 1
    for prev, cur in zip(rows, rows[1:]):
        step = point_distance(parse_point(prev.get("ball_court_px")), parse_point(cur.get("ball_court_px")))
        if step is not None:
            steps.append(step)
    return {
        "valid_count": int(valid),
        "step_count": int(len(steps)),
        "median_step_px": percentile(steps, 50.0),
        "p90_step_px": percentile(steps, 90.0),
        "p95_step_px": percentile(steps, 95.0),
        "max_step_px": max(steps) if steps else None,
        "large_gt_50": int(sum(1 for step in steps if step > 50.0)),
        "large_gt_80": int(sum(1 for step in steps if step > 80.0)),
        "large_gt_120": int(sum(1 for step in steps if step > 120.0)),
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
            row = json.loads(line)
            try:
                row["frame_idx"] = int(row.get("frame_idx"))
            except (TypeError, ValueError):
                continue
            rows.append(row)
    rows.sort(key=lambda row: int(row["frame_idx"]))
    return rows


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def hidden_runs(rows: Sequence[Dict[str, Any]], limit: int = 12) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    start: Optional[int] = None
    end: Optional[int] = None
    reasons: Counter = Counter()
    regions: Counter = Counter()
    owners: Counter = Counter()
    for row in rows:
        hidden = not bool(row.get("trusted_for_display"))
        frame_idx = int(row.get("frame_idx", 0))
        if hidden:
            if start is None:
                start = frame_idx
                reasons = Counter()
                regions = Counter()
                owners = Counter()
            end = frame_idx
            reasons[str(row.get("selection_reason", "unknown"))] += 1
            regions[str(row.get("ownership_region", "unknown"))] += 1
            owners[str(row.get("owner_camera", "unknown"))] += 1
            continue
        if start is not None and end is not None:
            runs.append(
                {
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "length": int(end - start + 1),
                    "top_reason": reasons.most_common(1)[0][0] if reasons else "unknown",
                    "reason_counts": dict(reasons),
                    "region_counts": dict(regions),
                    "owner_counts": dict(owners),
                }
            )
            start = end = None
    if start is not None and end is not None:
        runs.append(
            {
                "start_frame": int(start),
                "end_frame": int(end),
                "length": int(end - start + 1),
                "top_reason": reasons.most_common(1)[0][0] if reasons else "unknown",
                "reason_counts": dict(reasons),
                "region_counts": dict(regions),
                "owner_counts": dict(owners),
            }
        )
    runs.sort(key=lambda item: int(item["length"]), reverse=True)
    return runs[:limit]


def source_is_real(source: str) -> bool:
    return str(source) in {"raw_detected", "track_detected", "court_detected"}


def source_is_short_gap(source: str) -> bool:
    return str(source) in {"track_short_gap_predicted", "court_short_gap"}


def step_ok(payload: Dict[str, Any], gate_px: float) -> bool:
    step = payload.get("candidate_step_from_prev_px")
    if step is None:
        return True
    try:
        return float(step) <= float(gate_px)
    except (TypeError, ValueError):
        return False


def candidate_exists(payload: Dict[str, Any]) -> bool:
    return parse_point(payload.get("candidate_court_px")) is not None


def debug_candidate_analysis(debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    availability: Counter = Counter()
    recover_nonowner: set[int] = set()
    recover_short_gap: set[int] = set()
    recover_overlap: set[int] = set()

    for debug in debug_rows:
        frame_idx = int(debug.get("frame_idx", 0))
        cam1 = debug.get("cam1", {})
        cam2 = debug.get("cam2", {})
        ownership = debug.get("ownership", {})
        selection = debug.get("selection", {})
        agreement = debug.get("agreement", {})
        gate = float(selection.get("step_gate_px") or 90.0)
        hidden = bool(selection.get("hidden"))
        cam1_source = str(cam1.get("selected_candidate_source", "missing"))
        cam2_source = str(cam2.get("selected_candidate_source", "missing"))
        cam1_has = candidate_exists(cam1)
        cam2_has = candidate_exists(cam2)

        availability[f"cam1:{cam1_source}"] += 1
        availability[f"cam2:{cam2_source}"] += 1
        availability[f"pair:{cam1_source}|{cam2_source}"] += 1
        if source_is_real(cam1_source) and source_is_real(cam2_source):
            availability["both_real_candidates"] += 1
        if cam1_has and not cam2_has:
            availability["only_cam1_candidate"] += 1
        elif cam2_has and not cam1_has:
            availability["only_cam2_candidate"] += 1
        elif not cam1_has and not cam2_has:
            availability["no_candidate"] += 1

        if not hidden:
            continue

        owner = str(ownership.get("owner_after_hysteresis", "unknown"))
        owner_payload = cam1 if owner == "cam1" else cam2 if owner == "cam2" else {}
        nonowner_payload = cam2 if owner == "cam1" else cam1 if owner == "cam2" else {}
        nonowner_source = str(nonowner_payload.get("selected_candidate_source", "missing"))
        if (
            owner in {"cam1", "cam2"}
            and not candidate_exists(owner_payload)
            and candidate_exists(nonowner_payload)
            and source_is_real(nonowner_source)
            and step_ok(nonowner_payload, gate)
        ):
            recover_nonowner.add(frame_idx)

        if (
            (source_is_short_gap(cam1_source) and step_ok(cam1, gate))
            or (source_is_short_gap(cam2_source) and step_ok(cam2, gate))
        ):
            recover_short_gap.add(frame_idx)

        agreement_m = agreement.get("agreement_m")
        threshold = float(agreement.get("agreement_threshold_m") or 2.0)
        if (
            bool(agreement.get("both_candidates_exist"))
            and source_is_real(cam1_source)
            and source_is_real(cam2_source)
            and agreement_m is not None
            and float(agreement_m) <= threshold + 1.5
            and (step_ok(cam1, gate) or step_ok(cam2, gate))
        ):
            recover_overlap.add(frame_idx)

    recoverable = recover_nonowner | recover_short_gap | recover_overlap
    return {
        "availability_counts": dict(availability),
        "recoverable_hidden_frames": int(len(recoverable)),
        "recoverable_by_nonowner_temporal": int(len(recover_nonowner)),
        "recoverable_by_short_gap_if_enabled": int(len(recover_short_gap)),
        "recoverable_by_overlap_relaxation": int(len(recover_overlap)),
        "recoverable_frame_samples": sorted(recoverable)[:50],
    }


def owner_switch_analysis(debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    frames = [
        int(row.get("frame_idx", 0))
        for row in debug_rows
        if bool(row.get("ownership", {}).get("owner_switched"))
    ]
    clusters: List[Dict[str, Any]] = []
    current: List[int] = []
    for frame in frames:
        if not current or frame - current[-1] <= 10:
            current.append(frame)
        else:
            if len(current) >= 2:
                clusters.append({"start_frame": current[0], "end_frame": current[-1], "switch_count": len(current), "frames": current})
            current = [frame]
    if len(current) >= 2:
        clusters.append({"start_frame": current[0], "end_frame": current[-1], "switch_count": len(current), "frames": current})
    return {"switch_count": int(len(frames)), "switch_frames": frames[:100], "rapid_switch_clusters": clusters[:20]}


def agreement_analysis(debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    values: List[float] = []
    both = ok = bad = 0
    for row in debug_rows:
        agreement = row.get("agreement", {})
        if bool(agreement.get("both_candidates_exist")):
            both += 1
            value = agreement.get("agreement_m")
            if value is not None:
                values.append(float(value))
            if bool(agreement.get("agreement_ok")):
                ok += 1
            else:
                bad += 1
    return {
        "both_candidates": int(both),
        "agreement_ok": int(ok),
        "agreement_bad": int(bad),
        "median_agreement_m": percentile(values, 50.0),
        "p90_agreement_m": percentile(values, 90.0),
    }


def step_gate_analysis(debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rejected: List[Dict[str, Any]] = []
    values: List[float] = []
    for row in debug_rows:
        selection = row.get("selection", {})
        reason = str(selection.get("selection_reason", ""))
        if "step_rejected" not in reason:
            continue
        candidates = [row.get("cam1", {}), row.get("cam2", {})]
        max_step = None
        for candidate in candidates:
            step = candidate.get("candidate_step_from_prev_px")
            if step is None:
                continue
            max_step = float(step) if max_step is None else max(max_step, float(step))
        if max_step is not None:
            values.append(float(max_step))
        rejected.append(
            {
                "frame_idx": int(row.get("frame_idx", 0)),
                "selection_reason": reason,
                "owner": row.get("ownership", {}).get("owner_after_hysteresis"),
                "region": row.get("ownership", {}).get("ownership_region"),
                "step_px": selection.get("step_px"),
                "max_candidate_step_px": max_step,
                "cam1_source": row.get("cam1", {}).get("selected_candidate_source"),
                "cam2_source": row.get("cam2", {}).get("selected_candidate_source"),
            }
        )
    rejected.sort(key=lambda item: float(item.get("max_candidate_step_px") or -1.0), reverse=True)
    return {
        "rejected_count": int(len(rejected)),
        "median_rejected_step_px": percentile(values, 50.0),
        "top_rejected_frames": rejected[:20],
    }


def homography_disagreement_analysis(
    fusion_rows: Sequence[Dict[str, Any]],
    fusion_report: Dict[str, Any],
) -> Dict[str, Any]:
    report_section = fusion_report.get("homography_disagreement", {}) if isinstance(fusion_report, dict) else {}
    values: List[float] = []
    bad_frames: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    for row in fusion_rows:
        state = str(row.get("homography_state", "unknown"))
        if state in {"ground", "air", "uncertain", "unknown"}:
            counts[state] += 1
        else:
            counts["unknown"] += 1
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
        bad_frames.append(
            {
                "frame_idx": int(row.get("frame_idx", 0)),
                "agreement_m": float(numeric),
                "homography_state": state,
                "homography_state_raw": row.get("homography_state_raw"),
                "source": row.get("source"),
                "selection_reason": row.get("selection_reason"),
            }
        )
    bad_frames.sort(key=lambda item: float(item["agreement_m"]), reverse=True)
    return {
        "mean_agreement_m": report_section.get("mean_agreement_m", float(sum(values) / len(values)) if values else None),
        "median_agreement_m": report_section.get("median_agreement_m", percentile(values, 50.0)),
        "p75_agreement_m": report_section.get("p75_agreement_m", percentile(values, 75.0)),
        "p90_agreement_m": report_section.get("p90_agreement_m", percentile(values, 90.0)),
        "p95_agreement_m": report_section.get("p95_agreement_m", percentile(values, 95.0)),
        "max_agreement_m": report_section.get("max_agreement_m", percentile(values, 100.0)),
        "air_frames": int(counts.get("air", 0)),
        "ground_frames": int(counts.get("ground", 0)),
        "uncertain_frames": int(counts.get("uncertain", 0)),
        "unknown_frames": int(counts.get("unknown", 0)),
        "top_bad_agreement_frames": report_section.get("top_30_worst_agreement_frames", bad_frames[:30]),
    }


def court_track_usage_analysis(fusion_rows: Sequence[Dict[str, Any]], debug_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cam1_sources: Counter = Counter()
    cam2_sources: Counter = Counter()
    for row in fusion_rows:
        cam1_sources[str(row.get("cam1_measurement_source", "missing"))] += 1
        cam2_sources[str(row.get("cam2_measurement_source", "missing"))] += 1
    final_sources: Counter = Counter()
    for row in fusion_rows:
        for source in list(row.get("final_measurement_sources") or []):
            final_sources[str(source)] += 1
    debug_court_sources: Counter = Counter()
    for debug in debug_rows:
        for camera in ("cam1", "cam2"):
            payload = debug.get(camera, {})
            source = str(payload.get("court_track_source", ""))
            if source:
                debug_court_sources[f"{camera}:{source}"] += 1
    return {
        "cam1_track_sources": dict(cam1_sources),
        "cam2_track_sources": dict(cam2_sources),
        "court_detected_used": int(final_sources.get("court_detected", 0)),
        "court_interpolated_used": int(final_sources.get("court_interpolated", 0)),
        "court_short_gap_used": int(final_sources.get("court_short_gap", 0)),
        "court_hidden_count": int(
            cam1_sources.get("court_hidden", 0)
            + cam2_sources.get("court_hidden", 0)
            + cam1_sources.get("missing", 0)
            + cam2_sources.get("missing", 0)
        ),
        "debug_court_track_source_counts": dict(debug_court_sources),
    }


def air_policy_analysis(fusion_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    misuse_frames: List[Dict[str, Any]] = []
    air_hidden = 0
    air_stereo = 0
    air_interpolated = 0
    air_hold = 0
    rejected: Counter = Counter()
    heights: List[float] = []
    reproj: List[float] = []
    for row in fusion_rows:
        if str(row.get("homography_state")) != "air":
            continue
        source = str(row.get("source", "missing"))
        final_uses_homography = source in {"range_owner_cam1", "range_owner_cam2", "range_overlap_blend", "range_nonowner_fallback"}
        if not bool(row.get("trusted_for_display")):
            air_hidden += 1
            rejected[str(row.get("air_recovery_reason") or row.get("selection_reason") or "hidden")] += 1
        height = row.get("height_m")
        if height is not None:
            try:
                heights.append(float(height))
            except (TypeError, ValueError):
                pass
        for key in ("air_reproj_error_cam1_px", "air_reproj_error_cam2_px", "reproj_error_cam1_px", "reproj_error_cam2_px"):
            value = row.get(key)
            if value is None:
                continue
            try:
                reproj.append(float(value))
            except (TypeError, ValueError):
                pass
        if source in {"stereo_3d", "air_stereo_3d"}:
            air_stereo += 1
        if source == "air_video_trail_interpolate":
            air_interpolated += 1
        if source in {"range_air_hold", "air_mono_video_hold"}:
            air_hold += 1
        if final_uses_homography and bool(row.get("trusted_for_display")):
            misuse_frames.append(
                {
                    "frame_idx": int(row.get("frame_idx", 0)),
                    "source": source,
                    "selection_reason": row.get("selection_reason"),
                    "agreement_m": row.get("homography_agreement_m"),
                }
            )
    return {
        "air_frames_hidden": int(air_hidden),
        "air_frames_using_stereo": int(air_stereo),
        "air_interpolated": int(air_interpolated),
        "air_frames_using_hold": int(air_hold),
        "air_frames_wrongly_using_homography": int(len(misuse_frames)),
        "air_homography_misuse_frames": misuse_frames[:50],
        "air_rejected_reasons": dict(rejected),
        "air_height_stats": {
            "count": int(len(heights)),
            "median": percentile(heights, 50.0),
            "p90": percentile(heights, 90.0),
            "max": percentile(heights, 100.0),
        },
        "air_reprojection_stats": {
            "count": int(len(reproj)),
            "median_px": percentile(reproj, 50.0),
            "p90_px": percentile(reproj, 90.0),
            "max_px": percentile(reproj, 100.0),
        },
        "warnings": [
            "Air/parallax frames are still using range-owner homography."
        ]
        if misuse_frames
        else [],
    }


def video_trail_analysis(fusion_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(fusion_rows)
    air_rows = [row for row in fusion_rows if str(row.get("homography_state")) == "air"]

    def has_cam(row: Dict[str, Any], camera: str) -> bool:
        return parse_point(row.get(f"{camera}_air_video_track_px")) is not None

    cam1 = sum(1 for row in fusion_rows if has_cam(row, "cam1"))
    cam2 = sum(1 for row in fusion_rows if has_cam(row, "cam2"))
    both = sum(1 for row in fusion_rows if has_cam(row, "cam1") and has_cam(row, "cam2"))
    air_both = sum(1 for row in air_rows if has_cam(row, "cam1") and has_cam(row, "cam2"))
    return {
        "cam1_video_track_coverage": int(cam1),
        "cam2_video_track_coverage": int(cam2),
        "both_video_track_coverage": int(both),
        "air_both_video_track_coverage": int(air_both),
        "cam1_video_track_pct": float(100.0 * cam1 / total) if total else 0.0,
        "cam2_video_track_pct": float(100.0 * cam2 / total) if total else 0.0,
        "both_video_track_pct": float(100.0 * both / total) if total else 0.0,
        "air_both_video_track_pct": float(100.0 * air_both / len(air_rows)) if air_rows else 0.0,
    }


def ground_policy_comparison(fusion_report: Dict[str, Any]) -> Dict[str, Any]:
    policy = str(fusion_report.get("ground_policy") or fusion_report.get("config", {}).get("ground_policy", "unknown"))
    payload = {
        "ground_policy": policy,
        "trusted_display_count": int(fusion_report.get("trusted_display_count", 0)),
        "hidden_count": int(fusion_report.get("hidden_count", 0)),
        "owner_policy_used_count": int(fusion_report.get("owner_policy_used_count", 0)),
        "closest_previous_used_count": int(fusion_report.get("closest_previous_used_count", 0)),
        "best_candidate_used_count": int(fusion_report.get("best_candidate_used_count", 0)),
        "ownership_disagreed_with_closest_previous_count": int(
            fusion_report.get("ownership_disagreed_with_closest_previous_count", 0)
        ),
        "ownership_likely_wrong_frames": fusion_report.get("ownership_likely_wrong_frames", [])[:80],
    }
    return {
        "ownership": payload if policy == "ownership" else {},
        "closest_to_previous": payload if policy == "closest_to_previous" else {},
        "best_candidate": payload if policy == "best_candidate" else {},
        "hybrid": payload if policy == "hybrid" else {},
        "current": payload,
    }


def recommendations(
    hidden_reason_counts: Counter,
    by_region: Dict[str, Dict[str, Any]],
    candidate: Dict[str, Any],
    switches: Dict[str, Any],
    agreement: Dict[str, Any],
    step_gate: Dict[str, Any],
    fusion_report: Dict[str, Any],
) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    top_reason = hidden_reason_counts.most_common(1)[0] if hidden_reason_counts else ("unknown", 0)
    if top_reason[0] == "owner_missing":
        recs.append(
            {
                "rank": 1,
                "change": "Inspect owner ranges and non-owner fallback eligibility before changing prediction policy.",
                "reason": f"owner_missing is the top hidden reason ({top_reason[1]} frames).",
                "expected_effect": "May recover frames where the owner camera is absent but the other camera is plausible.",
                "risk": "Using non-owner points too freely can reintroduce camera-switch jumps.",
            }
        )
    if candidate.get("recoverable_by_short_gap_if_enabled", 0) > 0:
        recs.append(
            {
                "rank": len(recs) + 1,
                "change": "Keep short-gap finals disabled for production, but review the sampled short-gap-only hidden frames.",
                "reason": f"{candidate.get('recoverable_by_short_gap_if_enabled')} hidden frames have short-gap candidates.",
                "expected_effect": "Could raise coverage if selectively promoted after temporal checks.",
                "risk": "Predicted points were the original source of visible fake jumps.",
            }
        )
    if agreement.get("both_candidates", 0) and agreement.get("agreement_bad", 0) > agreement.get("agreement_ok", 0):
        recs.append(
            {
                "rank": len(recs) + 1,
                "change": "Sweep agreement_threshold_m upward and inspect overlap frames.",
                "reason": "Most frames with both candidates fail agreement.",
                "expected_effect": "May allow more overlap blends or previous-owner selections.",
                "risk": "Averaging disagreeing homographies can make visible points drift.",
            }
        )
    if step_gate.get("rejected_count", 0) > 0:
        recs.append(
            {
                "rank": len(recs) + 1,
                "change": "Use the sweep results to test max_step_px increases instead of raising it manually.",
                "reason": f"{step_gate.get('rejected_count')} frames hit step rejection.",
                "expected_effect": "Can recover fast but plausible motion if >80px remains zero after smoothing.",
                "risk": "A loose step gate accepts bad cross-camera transitions.",
            }
        )
    if int(fusion_report.get("overlap_blend_used", 0)) == 0:
        recs.append(
            {
                "rank": len(recs) + 1,
                "change": "Try wider ownership_overlap_m in the sweep.",
                "reason": "The current output used zero overlap blends.",
                "expected_effect": "May let agreement-gated overlap logic contribute more coverage near midfield.",
                "risk": "Too much overlap can defer to disagreement handling too often.",
            }
        )
    if not recs:
        recs.append(
            {
                "rank": 1,
                "change": "Keep current policy and inspect longest hidden runs manually.",
                "reason": "No single tunable dominates the diagnostic counters.",
                "expected_effect": "Avoids changing a stable path without evidence.",
                "risk": "Coverage remains sparse.",
            }
        )
    for idx, rec in enumerate(recs, start=1):
        rec["rank"] = idx
    return recs[:8]


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    fusion_rows = load_jsonl(Path(args.fusion_jsonl))
    fusion_report = load_json(Path(args.fusion_report))
    debug_rows = load_jsonl(Path(args.decision_debug_jsonl))
    stats = step_stats(fusion_rows)
    visible = int(sum(1 for row in fusion_rows if row.get("trusted_for_display") and parse_point(row.get("ball_court_px")) is not None))
    hidden = int(len(fusion_rows) - visible)
    hidden_row_list = [row for row in fusion_rows if not row.get("trusted_for_display")]
    hidden_reason_counts = Counter(str(row.get("selection_reason", "unknown")) for row in hidden_row_list)

    by_region: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"visible": 0, "hidden": 0, "hidden_reason_counts": Counter()})
    by_owner: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"visible": 0, "hidden": 0, "hidden_reason_counts": Counter()})
    for row in fusion_rows:
        visible_row = bool(row.get("trusted_for_display") and parse_point(row.get("ball_court_px")) is not None)
        region = str(row.get("ownership_region", "unknown"))
        owner = str(row.get("owner_camera", "unknown"))
        for bucket in (by_region[region], by_owner[owner]):
            bucket["visible" if visible_row else "hidden"] += 1
            if not visible_row:
                bucket["hidden_reason_counts"][str(row.get("selection_reason", "unknown"))] += 1
    for mapping in (by_region, by_owner):
        for payload in mapping.values():
            payload["hidden_reason_counts"] = dict(payload["hidden_reason_counts"])

    candidate = debug_candidate_analysis(debug_rows)
    switches = owner_switch_analysis(debug_rows)
    agreement = agreement_analysis(debug_rows)
    gate = step_gate_analysis(debug_rows)
    homography = homography_disagreement_analysis(fusion_rows, fusion_report)
    court_usage = court_track_usage_analysis(fusion_rows, debug_rows)
    air_policy = air_policy_analysis(fusion_rows)
    video_trail = video_trail_analysis(fusion_rows)
    ground_policy = ground_policy_comparison(fusion_report)
    warnings: List[str] = []
    if air_policy.get("air_frames_wrongly_using_homography", 0):
        warnings.append("Air/parallax frames are using range-owner homography as final truth.")
    if air_policy.get("air_frames_hidden", 0) and video_trail.get("air_both_video_track_coverage", 0):
        warnings.append("Some air frames are hidden even though both camera video tracks exist; inspect stereo recovery gates.")
    if ground_policy.get("current", {}).get("ownership_disagreed_with_closest_previous_count", 0) > 50:
        warnings.append("Ownership often disagrees with closest-to-previous candidate; treat ownership as a hypothesis, not truth.")
    recs = recommendations(hidden_reason_counts, by_region, candidate, switches, agreement, gate, fusion_report)
    manual_frames = set()
    for run in hidden_runs(fusion_rows, 8):
        manual_frames.add(int(run["start_frame"]))
        manual_frames.add(int(run["end_frame"]))
    for item in gate.get("top_rejected_frames", [])[:12]:
        manual_frames.add(int(item["frame_idx"]))
    for frame in switches.get("switch_frames", [])[:12]:
        manual_frames.add(int(frame))

    return {
        "inputs": {
            "fusion_jsonl": str(args.fusion_jsonl),
            "fusion_report": str(args.fusion_report),
            "decision_debug_jsonl": str(args.decision_debug_jsonl),
            "debug_rows_loaded": int(len(debug_rows)),
        },
        "summary": {
            "frames": int(len(fusion_rows)),
            "visible": int(visible),
            "hidden": int(hidden),
            "coverage_pct": float(100.0 * visible / len(fusion_rows)) if fusion_rows else 0.0,
            "max_step_px": stats["max_step_px"],
            "large_gt_50": stats["large_gt_50"],
            "large_gt_80": stats["large_gt_80"],
            "large_gt_120": stats["large_gt_120"],
        },
        "hidden_analysis": {
            "reason_counts": dict(hidden_reason_counts),
            "by_region": dict(by_region),
            "by_owner": dict(by_owner),
            "top_hidden_runs": hidden_runs(fusion_rows),
        },
        "candidate_analysis": candidate,
        "owner_switch_analysis": switches,
        "agreement_analysis": agreement,
        "step_gate_analysis": gate,
        "homography_disagreement_analysis": homography,
        "court_track_usage_analysis": court_usage,
        "air_policy_analysis": air_policy,
        "air_recovery_analysis": air_policy,
        "video_trail_analysis": video_trail,
        "ground_policy_comparison": ground_policy,
        "warnings": warnings,
        "recommendations": recs,
        "manual_review_frames": sorted(manual_frames)[:80],
    }


def write_summary(path: Path, report: Dict[str, Any]) -> None:
    summary = report.get("summary", {})
    hidden = report.get("hidden_analysis", {})
    candidate = report.get("candidate_analysis", {})
    switches = report.get("owner_switch_analysis", {})
    agreement = report.get("agreement_analysis", {})
    gate = report.get("step_gate_analysis", {})
    homography = report.get("homography_disagreement_analysis", {})
    court_usage = report.get("court_track_usage_analysis", {})
    air_policy = report.get("air_policy_analysis", {})
    video_trail = report.get("video_trail_analysis", {})
    ground_policy = report.get("ground_policy_comparison", {}).get("current", {})
    lines = [
        "Range Ownership Logic Diagnosis",
        "",
        f"Frames: {summary.get('frames')} visible={summary.get('visible')} hidden={summary.get('hidden')} coverage={summary.get('coverage_pct'):.2f}%",
        f"Final steps: max={summary.get('max_step_px')} >50={summary.get('large_gt_50')} >80={summary.get('large_gt_80')} >120={summary.get('large_gt_120')}",
        "",
        "Top hidden reasons:",
    ]
    for reason, count in Counter(hidden.get("reason_counts", {})).most_common(8):
        lines.append(f"  {reason}: {count}")
    lines.extend(
        [
            "",
            f"Recoverable estimate: total={candidate.get('recoverable_hidden_frames')} nonowner={candidate.get('recoverable_by_nonowner_temporal')} short_gap={candidate.get('recoverable_by_short_gap_if_enabled')} overlap={candidate.get('recoverable_by_overlap_relaxation')}",
            f"Owner switches: {switches.get('switch_count')} rapid clusters={len(switches.get('rapid_switch_clusters', []))}",
            f"Agreement: both={agreement.get('both_candidates')} ok={agreement.get('agreement_ok')} bad={agreement.get('agreement_bad')} median={agreement.get('median_agreement_m')} p90={agreement.get('p90_agreement_m')}",
            f"Homography mismatch: mean={homography.get('mean_agreement_m')} median={homography.get('median_agreement_m')} p90={homography.get('p90_agreement_m')} p95={homography.get('p95_agreement_m')} max={homography.get('max_agreement_m')}",
            f"Homography states: ground={homography.get('ground_frames')} air={homography.get('air_frames')} uncertain={homography.get('uncertain_frames')} unknown={homography.get('unknown_frames')}",
            f"Court-track final use: detected={court_usage.get('court_detected_used')} interpolated={court_usage.get('court_interpolated_used')} short_gap={court_usage.get('court_short_gap_used')}",
            f"Air policy: hidden={air_policy.get('air_frames_hidden')} stereo={air_policy.get('air_frames_using_stereo')} video_interp={air_policy.get('air_interpolated')} hold={air_policy.get('air_frames_using_hold')} homography_misuse={air_policy.get('air_frames_wrongly_using_homography')}",
            f"Video trail: cam1={video_trail.get('cam1_video_track_coverage')} cam2={video_trail.get('cam2_video_track_coverage')} both={video_trail.get('both_video_track_coverage')} air_both={video_trail.get('air_both_video_track_coverage')}",
            f"Ground policy: {ground_policy.get('ground_policy')} owner_used={ground_policy.get('owner_policy_used_count')} closest_used={ground_policy.get('closest_previous_used_count')} best_used={ground_policy.get('best_candidate_used_count')} owner_vs_closest_disagree={ground_policy.get('ownership_disagreed_with_closest_previous_count')}",
            f"Step rejects: {gate.get('rejected_count')} median rejected step={gate.get('median_rejected_step_px')}",
            "",
            "Recommendations:",
        ]
    )
    for warning in report.get("warnings", []):
        lines.append(f"  WARNING: {warning}")
    for rec in report.get("recommendations", []):
        lines.append(f"  {rec.get('rank')}. {rec.get('change')} ({rec.get('reason')})")
    lines.extend(["", "Manual review frames:", "  " + ", ".join(str(frame) for frame in report.get("manual_review_frames", [])[:60])])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose range ownership fusion logic.")
    parser.add_argument("--fusion-jsonl", default=DEFAULT_FUSION_JSONL)
    parser.add_argument("--fusion-report", default=DEFAULT_FUSION_REPORT)
    parser.add_argument("--decision-debug-jsonl", default=DEFAULT_DEBUG_JSONL)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-txt", default=DEFAULT_OUTPUT_TXT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    write_json(Path(args.output_json), report)
    write_summary(Path(args.output_txt), report)
    print(f"[RANGE-OWNERSHIP-DIAG] wrote {args.output_json}")
    print(f"[RANGE-OWNERSHIP-DIAG] wrote {args.output_txt}")


if __name__ == "__main__":
    main()
