"""
Read-only diagnostics for hybrid ball motion fusion court-map jitter.

This script parses ball_motion_fused_hybrid.jsonl, computes court-point step
statistics by source/mode/transition, and writes JSON/TXT reports. It does not
modify fusion output or render video.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


COURT_POINT_FIELDS = [
    "ball_court_px",
    "motion_court_px",
    "homography_court_px",
    "cam1_homography_court_px",
    "cam2_homography_court_px",
]

REJECTED_ASSIST_REASONS = {
    "homography_disagreement",
    "single_homography_step_rejected",
    "single_homography_no_previous_trusted_point",
    "single_homography_source_not_allowed",
    "motion_court_unavailable",
}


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


def stats_from_values(values: Sequence[float], thresholds: Sequence[float] = (50.0, 80.0, 120.0)) -> Dict[str, Any]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    out = {
        "step_count": int(len(clean)),
        "median_step_px": percentile(clean, 50.0),
        "p75_step_px": percentile(clean, 75.0),
        "p90_step_px": percentile(clean, 90.0),
        "p95_step_px": percentile(clean, 95.0),
        "max_step_px": max(clean) if clean else None,
    }
    for threshold in thresholds:
        out[f"large_steps_count_gt_{int(threshold)}px"] = int(sum(1 for v in clean if v > float(threshold)))
    return out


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
    rows.sort(key=lambda r: int(r["frame_idx"]))
    return rows


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def latest_hybrid_jsonl(default_path: Path) -> Path:
    if default_path.exists():
        return default_path
    candidates = sorted(
        default_path.parent.glob("ball_motion_fused_hybrid*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No hybrid JSONL found at {default_path} or sibling hybrid files.")
    return candidates[0]


def matching_report(jsonl_path: Path, default_report: Path) -> Path:
    if default_report.exists():
        return default_report
    candidate = jsonl_path.with_name(jsonl_path.stem + "_report.json")
    if candidate.exists():
        return candidate
    candidates = sorted(
        jsonl_path.parent.glob("ball_motion_fused_hybrid*_report.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else default_report


def step_stats(
    rows: Sequence[Dict[str, Any]],
    field: str,
    row_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    row_filter = row_filter or (lambda _row: True)
    valid_count = sum(1 for row in rows if row_filter(row) and parse_point(row.get(field)) is not None)
    steps: List[float] = []
    for prev, cur in zip(rows, rows[1:]):
        if not row_filter(prev) or not row_filter(cur):
            continue
        step = point_distance(parse_point(prev.get(field)), parse_point(cur.get(field)))
        if step is not None:
            steps.append(step)
    out = {"valid_count": int(valid_count)}
    out.update(stats_from_values(steps))
    return out


def transition_label(prev: Dict[str, Any], cur: Dict[str, Any], key: str) -> str:
    return f"{prev.get(key, 'missing')} -> {cur.get(key, 'missing')}"


def final_point_transition_label(prev: Dict[str, Any], cur: Dict[str, Any], key: str) -> str:
    prev_pt = parse_point(prev.get("ball_court_px"))
    cur_pt = parse_point(cur.get("ball_court_px"))
    if prev_pt is None and cur_pt is not None:
        return "missing/null -> valid"
    if prev_pt is not None and cur_pt is None:
        return "valid -> missing/null"
    if prev_pt is None and cur_pt is None:
        return "missing/null -> missing/null"
    return transition_label(prev, cur, key)


def large_final_steps(rows: Sequence[Dict[str, Any]], large_step_px: float) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for prev, cur in zip(rows, rows[1:]):
        prev_pt = parse_point(prev.get("ball_court_px"))
        cur_pt = parse_point(cur.get("ball_court_px"))
        step = point_distance(prev_pt, cur_pt)
        if step is None or step <= float(large_step_px):
            continue
        records.append(
            {
                "frame_idx": int(cur["frame_idx"]),
                "prev_frame": int(prev["frame_idx"]),
                "step_px": float(step),
                "prev_court_source": prev.get("court_source"),
                "court_source": cur.get("court_source"),
                "prev_source": prev.get("source"),
                "source": cur.get("source"),
                "prev_mode": prev.get("mode"),
                "mode": cur.get("mode"),
                "prev_reason": prev.get("reason"),
                "reason": cur.get("reason"),
                "prev_homography_assist_reason": prev.get("homography_assist_reason"),
                "homography_assist_reason": cur.get("homography_assist_reason"),
                "height_m": cur.get("height_m"),
                "speed_mps": cur.get("speed_mps"),
                "homography_agreement_m": cur.get("homography_agreement_m"),
                "ball_court_px": cur.get("ball_court_px"),
                "prev_ball_court_px": prev.get("ball_court_px"),
                "motion_court_px": cur.get("motion_court_px"),
                "prev_motion_court_px": prev.get("motion_court_px"),
                "homography_court_px": cur.get("homography_court_px"),
                "prev_homography_court_px": prev.get("homography_court_px"),
            }
        )
    return sorted(records, key=lambda r: float(r["step_px"]), reverse=True)


def grouped_large_steps(records: Sequence[Dict[str, Any]], prev_key: str, cur_key: str) -> Dict[str, Any]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for record in records:
        grouped[f"{record.get(prev_key)} -> {record.get(cur_key)}"].append(float(record["step_px"]))
    return {key: stats_from_values(values) for key, values in sorted(grouped.items())}


def transition_step_stats(rows: Sequence[Dict[str, Any]], key: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    records: List[Dict[str, Any]] = []
    for prev, cur in zip(rows, rows[1:]):
        step = point_distance(parse_point(prev.get("ball_court_px")), parse_point(cur.get("ball_court_px")))
        if step is None:
            continue
        label = transition_label(prev, cur, key)
        grouped[label].append(step)
        records.append(
            {
                "prev_frame": int(prev["frame_idx"]),
                "frame_idx": int(cur["frame_idx"]),
                "transition": label,
                "step_px": float(step),
                "prev_court_source": prev.get("court_source"),
                "court_source": cur.get("court_source"),
                "prev_source": prev.get("source"),
                "source": cur.get("source"),
                "prev_mode": prev.get("mode"),
                "mode": cur.get("mode"),
                "prev_reason": prev.get("reason"),
                "reason": cur.get("reason"),
                "homography_assist_reason": cur.get("homography_assist_reason"),
                "height_m": cur.get("height_m"),
                "speed_mps": cur.get("speed_mps"),
            }
        )
    stats = {label: stats_from_values(values) for label, values in sorted(grouped.items())}
    return stats, sorted(records, key=lambda r: float(r["step_px"]), reverse=True)


def null_transition_counts(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Counter = Counter()
    for prev, cur in zip(rows, rows[1:]):
        label = final_point_transition_label(prev, cur, key)
        if label.startswith("missing/null") or "missing/null" in label:
            counts[label] += 1
    return dict(counts)


def assist_kind(row: Dict[str, Any]) -> str:
    reason = str(row.get("homography_assist_reason", ""))
    if reason == "both_homography_agree":
        return "both_camera"
    if reason == "single_homography_temporal":
        return "single_camera"
    return reason or "none"


def homography_assist_diagnostics(rows: Sequence[Dict[str, Any]], large_step_px: float) -> Dict[str, Any]:
    assist_filter = lambda row: row.get("court_source") == "ground_homography_assist"
    diag = {
        "row_count": int(sum(1 for row in rows if assist_filter(row))),
        "assist_reason_counts": dict(Counter(str(row.get("homography_assist_reason", "")) for row in rows if assist_filter(row))),
        "step_stats": {field: step_stats(rows, field, assist_filter) for field in COURT_POINT_FIELDS},
    }
    kind_grouped: Dict[str, List[float]] = defaultdict(list)
    reason_grouped: Dict[str, List[float]] = defaultdict(list)
    for prev, cur in zip(rows, rows[1:]):
        if not assist_filter(prev) or not assist_filter(cur):
            continue
        step = point_distance(parse_point(prev.get("ball_court_px")), parse_point(cur.get("ball_court_px")))
        if step is None:
            continue
        kind_grouped[f"{assist_kind(prev)} -> {assist_kind(cur)}"].append(step)
        reason_grouped[f"{prev.get('homography_assist_reason')} -> {cur.get('homography_assist_reason')}"].append(step)
    diag["assist_kind_transition_step_stats"] = {key: stats_from_values(vals) for key, vals in sorted(kind_grouped.items())}
    diag["assist_reason_transition_step_stats"] = {key: stats_from_values(vals) for key, vals in sorted(reason_grouped.items())}

    final_large = diag["step_stats"]["ball_court_px"][f"large_steps_count_gt_{int(large_step_px)}px"]
    hom_large = diag["step_stats"]["homography_court_px"][f"large_steps_count_gt_{int(large_step_px)}px"]
    cam1_p90 = diag["step_stats"]["cam1_homography_court_px"]["p90_step_px"]
    cam2_p90 = diag["step_stats"]["cam2_homography_court_px"]["p90_step_px"]
    diag["answers"] = {
        "homography_smooth_but_final_jumps": bool(hom_large == 0 and final_large > 0),
        "homography_court_px_itself_jittery": bool(hom_large > 0),
        "jitterier_camera_candidate": (
            "cam1"
            if (cam1_p90 or 0.0) > (cam2_p90 or 0.0) * 1.25
            else "cam2"
            if (cam2_p90 or 0.0) > (cam1_p90 or 0.0) * 1.25
            else "similar_or_insufficient_data"
        ),
        "switching_both_single_causes_large_steps": any(
            ("both_camera" in key and "single_camera" in key and stats[f"large_steps_count_gt_{int(large_step_px)}px"] > 0)
            for key, stats in diag["assist_kind_transition_step_stats"].items()
        ),
    }
    return diag


def ground_motion_fallback_diagnostics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    fallback_filter = lambda row: row.get("mode") == "ground" and row.get("court_source") == "motion_3d_fallback"
    source_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if fallback_filter(row):
            source_groups[str(row.get("source"))].append(row)
    return {
        "row_count": int(sum(1 for row in rows if fallback_filter(row))),
        "reason_counts": dict(Counter(str(row.get("homography_assist_reason", "")) for row in rows if fallback_filter(row))),
        "source_counts": dict(Counter(str(row.get("source")) for row in rows if fallback_filter(row))),
        "step_stats": {field: step_stats(rows, field, fallback_filter) for field in ["ball_court_px", "motion_court_px"]},
        "step_stats_by_source": {
            source: step_stats(rows, "ball_court_px", lambda row, s=source: fallback_filter(row) and str(row.get("source")) == s)
            for source in sorted(source_groups)
        },
    }


def rejected_assist_diagnostics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    distances: List[float] = []
    by_reason: Dict[str, List[float]] = defaultdict(list)
    samples: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("mode") != "ground" or row.get("homography_assist_used"):
            continue
        reason = str(row.get("homography_assist_reason", ""))
        if reason not in REJECTED_ASSIST_REASONS:
            continue
        motion = parse_point(row.get("motion_court_px"))
        candidates = [
            parse_point(row.get("homography_court_px")),
            parse_point(row.get("cam1_homography_court_px")),
            parse_point(row.get("cam2_homography_court_px")),
        ]
        valid = [candidate for candidate in candidates if candidate is not None]
        if motion is None or not valid:
            continue
        nearest = min(valid, key=lambda p: point_distance(motion, p) or float("inf"))
        dist = point_distance(motion, nearest)
        if dist is None:
            continue
        distances.append(dist)
        by_reason[reason].append(dist)
        if len(samples) < 20:
            samples.append(
                {
                    "frame_idx": row.get("frame_idx"),
                    "reason": reason,
                    "motion_to_nearest_homography_px": dist,
                    "motion_court_px": row.get("motion_court_px"),
                    "homography_court_px": row.get("homography_court_px"),
                    "cam1_homography_court_px": row.get("cam1_homography_court_px"),
                    "cam2_homography_court_px": row.get("cam2_homography_court_px"),
                }
            )
    return {
        "row_count_with_distance": int(len(distances)),
        "distance_stats_px": stats_from_values(distances),
        "distance_stats_by_reason_px": {reason: stats_from_values(vals) for reason, vals in sorted(by_reason.items())},
        "sample_rows": samples,
    }


def mode_flip_diagnostics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    interesting = {"ground -> air", "air -> ground", "ground -> unknown", "unknown -> ground"}
    grouped: Dict[str, List[float]] = defaultdict(list)
    records: List[Dict[str, Any]] = []
    for prev, cur in zip(rows, rows[1:]):
        label = transition_label(prev, cur, "mode")
        if label not in interesting:
            continue
        step = point_distance(parse_point(prev.get("ball_court_px")), parse_point(cur.get("ball_court_px")))
        if step is None:
            continue
        grouped[label].append(step)
        records.append({"prev_frame": prev["frame_idx"], "frame_idx": cur["frame_idx"], "transition": label, "step_px": step})
    return {
        "transition_step_stats": {label: stats_from_values(vals) for label, vals in sorted(grouped.items())},
        "top_transitions": sorted(records, key=lambda r: float(r["step_px"]), reverse=True)[:20],
    }


def viewer_consumption_check() -> Dict[str, Any]:
    viewer_path = Path("3_3dBallTracking/viewBall2D3DVideo.py")
    text = viewer_path.read_text(encoding="utf-8") if viewer_path.exists() else ""
    ball_get = 'fusion_row.get("ball_court_px")' in text
    motion_get = 'fusion_row.get("motion_court_px")' in text
    direct_assign = re.search(r"court_point_raw\s*=\s*fusion_ball", text) is not None
    smooth_call = "smooth_court_point(" in text
    return {
        "viewer_path": str(viewer_path),
        "uses_ball_court_px": bool(ball_get),
        "uses_motion_court_px": bool(motion_get),
        "assigns_fusion_ball_directly_to_court_point_raw": bool(direct_assign),
        "applies_extra_coordinate_conversion_to_fusion_ball": False if ball_get and direct_assign else None,
        "has_court_smoothing_or_step_clamp": bool(smooth_call),
        "relevant_line_numbers": {
            "ball_court_px": find_line_numbers(text, 'ball_court_px'),
            "motion_court_px": find_line_numbers(text, 'motion_court_px'),
            "court_point_raw_fusion": find_line_numbers(text, 'court_point_raw = fusion_ball'),
            "smooth_court_point": find_line_numbers(text, 'smooth_court_point'),
        },
    }


def find_line_numbers(text: str, pattern: str) -> List[int]:
    return [idx for idx, line in enumerate(text.splitlines(), start=1) if pattern in line]


def make_ranked_root_causes(
    overall: Dict[str, Any],
    large_steps: Sequence[Dict[str, Any]],
    court_transition_large: Dict[str, Any],
    source_transition_large: Dict[str, Any],
    mode_diag: Dict[str, Any],
    homography_diag: Dict[str, Any],
    fallback_diag: Dict[str, Any],
    viewer_check: Dict[str, Any],
    large_step_px: float,
) -> List[Dict[str, Any]]:
    final_large = overall["ball_court_px"][f"large_steps_count_gt_{int(large_step_px)}px"]
    assist_fallback_large = sum(
        stats[f"large_steps_count_gt_{int(large_step_px)}px"]
        for key, stats in court_transition_large.items()
        if "ground_homography_assist" in key and "motion_3d_fallback" in key
    )
    single_large = 0
    for key, stats in homography_diag.get("assist_reason_transition_step_stats", {}).items():
        if "single_homography_temporal" in key:
            single_large += int(stats.get(f"large_steps_count_gt_{int(large_step_px)}px", 0))
    both_large = 0
    for key, stats in homography_diag.get("assist_reason_transition_step_stats", {}).items():
        if "both_homography_agree -> both_homography_agree" == key:
            both_large += int(stats.get(f"large_steps_count_gt_{int(large_step_px)}px", 0))
    fallback_large = fallback_diag["step_stats"]["ball_court_px"][f"large_steps_count_gt_{int(large_step_px)}px"]
    mode_large = sum(
        int(stats.get(f"large_steps_count_gt_{int(large_step_px)}px", 0))
        for stats in mode_diag.get("transition_step_stats", {}).values()
    )
    source_large = sum(
        int(stats.get(f"large_steps_count_gt_{int(large_step_px)}px", 0))
        for stats in source_transition_large.values()
        if "stereo_3d" in stats.__repr__()  # placeholder avoided below by evidence text
    )
    source_large = len([r for r in large_steps if r.get("prev_source") != r.get("source")])
    viewer_wrong = not viewer_check.get("uses_ball_court_px") or viewer_check.get("uses_motion_court_px")

    hypotheses = [
        (
            "A. final JSONL itself has large jumps, so viewer is not root cause",
            final_large,
            f"final ball_court_px has {final_large} steps > {large_step_px:.0f}px",
            "Viewer still may smooth/clamp display, but the jumps exist before rendering.",
            "High" if final_large > 0 else "Low",
        ),
        (
            "B. jumps happen when court_source switches ground_homography_assist <-> motion_3d_fallback",
            assist_fallback_large,
            f"{assist_fallback_large} large final jumps involve assist/fallback court-source switches",
            "Not all large jumps need be court-source switches.",
            "High" if assist_fallback_large >= max(1, final_large * 0.4) else "Medium" if assist_fallback_large else "Low",
        ),
        (
            "C. single-camera homography assist is unstable",
            single_large,
            f"{single_large} large assist-row jumps involve single_homography_temporal transitions",
            "Single-camera assist may still be stable if jumps cluster elsewhere.",
            "High" if single_large >= max(1, final_large * 0.3) else "Medium" if single_large else "Low",
        ),
        (
            "D. both-camera homography assist is unstable",
            both_large,
            f"{both_large} large jumps occur inside both_homography_agree -> both_homography_agree transitions",
            "Both-camera agreement is gated by metric disagreement.",
            "High" if both_large >= max(1, final_large * 0.3) else "Medium" if both_large else "Low",
        ),
        (
            "E. motion_3d_fallback is unstable for ground rows",
            fallback_large,
            f"ground motion_3d_fallback final steps have {fallback_large} large jumps",
            "Fallback rows are not the only court source.",
            "High" if fallback_large >= max(1, final_large * 0.3) else "Medium" if fallback_large else "Low",
        ),
        (
            "F. mode flips ground/air cause court-source jumps",
            mode_large,
            f"mode flip transitions have {mode_large} large jumps",
            "Large jumps may occur without mode flips.",
            "High" if mode_large >= max(1, final_large * 0.3) else "Medium" if mode_large else "Low",
        ),
        (
            "G. source transitions stereo_3d/mono_ray_prior/predicted_only cause jumps",
            source_large,
            f"{source_large} large jumps also change detection/tracking source",
            "Source transitions can be correlated with court-source transitions rather than primary.",
            "High" if source_large >= max(1, final_large * 0.5) else "Medium" if source_large else "Low",
        ),
        (
            "H. viewer is using the wrong field or causing jitter",
            1 if viewer_wrong else 0,
            "Viewer uses ball_court_px directly" if not viewer_wrong else "Viewer field consumption check found a mismatch",
            "JSONL step statistics are independent of viewer.",
            "Low" if not viewer_wrong and final_large > 0 else "Medium" if viewer_wrong else "Low",
        ),
    ]
    hypotheses.sort(key=lambda item: item[1], reverse=True)
    ranked = []
    for idx, (hypothesis, _score, evidence, counter, confidence) in enumerate(hypotheses, start=1):
        ranked.append(
            {
                "rank": idx,
                "hypothesis": hypothesis,
                "evidence": evidence,
                "counter_evidence": counter,
                "confidence": confidence,
                "what_confirms_it": "Large-step records continue clustering in this group on sampled still-frame review.",
                "what_falsifies_it": "Large-step records move to another transition group after isolating this mechanism.",
            }
        )
    return ranked


def build_text_summary(report: Dict[str, Any]) -> str:
    overall = report["overall_step_stats"]["ball_court_px"]
    lines = [
        "Hybrid Ball Motion Fusion Jitter Diagnosis",
        "",
        f"Input JSONL: {report['inputs'].get('jsonl')}",
        f"Rows: {report['inputs'].get('rows')}",
        "",
        "Overall final ball_court_px step stats:",
        json.dumps(overall, indent=2),
        "",
        "Largest court-source transition groups for large final steps:",
        json.dumps(report["large_steps_by_court_source_transition"], indent=2),
        "",
        "Homography assist diagnosis:",
        json.dumps(report["homography_assist_diagnostics"].get("answers", {}), indent=2),
        "",
        "Ground motion fallback diagnosis:",
        json.dumps(report["ground_motion_fallback_diagnostics"].get("step_stats", {}), indent=2),
        "",
        "Viewer consumption check:",
        json.dumps(report["viewer_consumption_check"], indent=2),
        "",
        "Ranked root causes:",
    ]
    for item in report["ranked_root_causes"]:
        lines.extend(
            [
                f"{item['rank']}. Hypothesis: {item['hypothesis']}",
                f"   Evidence: {item['evidence']}",
                f"   Counter-evidence: {item['counter_evidence']}",
                f"   Confidence: {item['confidence']}",
                f"   What confirms it: {item['what_confirms_it']}",
                f"   What falsifies it: {item['what_falsifies_it']}",
            ]
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose jitter in hybrid ball motion fusion JSONL.")
    parser.add_argument("--jsonl", default="data/videos/ball_2d_map_fusion/ball_motion_fused_hybrid.jsonl")
    parser.add_argument("--report", default="data/videos/ball_2d_map_fusion/ball_motion_fused_hybrid_report.json")
    parser.add_argument("--output-json", default="data/videos/ball_2d_map_fusion/hybrid_jitter_diagnosis_report.json")
    parser.add_argument("--output-txt", default="data/videos/ball_2d_map_fusion/hybrid_jitter_diagnosis_summary.txt")
    parser.add_argument("--large-step-px", type=float, default=80.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jsonl_path = latest_hybrid_jsonl(Path(args.jsonl))
    report_path = matching_report(jsonl_path, Path(args.report))
    rows = load_rows(jsonl_path)
    fusion_report = load_json_if_exists(report_path)

    overall = {field: step_stats(rows, field) for field in COURT_POINT_FIELDS}
    large_steps = large_final_steps(rows, args.large_step_px)
    court_transition_large = grouped_large_steps(large_steps, "prev_court_source", "court_source")
    source_transition_large = grouped_large_steps(large_steps, "prev_source", "source")
    mode_transition_large = grouped_large_steps(large_steps, "prev_mode", "mode")
    court_transition_stats, court_transition_top = transition_step_stats(rows, "court_source")
    source_transition_stats, source_transition_top = transition_step_stats(rows, "source")
    mode_transition_stats, mode_transition_top = transition_step_stats(rows, "mode")
    mode_diag = mode_flip_diagnostics(rows)
    homography_diag = homography_assist_diagnostics(rows, args.large_step_px)
    fallback_diag = ground_motion_fallback_diagnostics(rows)
    rejected_diag = rejected_assist_diagnostics(rows)
    viewer_check = viewer_consumption_check()

    diagnosis = {
        "inputs": {
            "jsonl": str(jsonl_path),
            "report": str(report_path),
            "rows": int(len(rows)),
            "large_step_px": float(args.large_step_px),
            "fusion_report_source_counts": fusion_report.get("source_counts"),
            "fusion_report_court_source_counts": fusion_report.get("court_source_counts"),
        },
        "overall_step_stats": overall,
        "large_final_steps": large_steps,
        "large_final_steps_top20": large_steps[:20],
        "large_steps_by_court_source_transition": court_transition_large,
        "large_steps_by_source_transition": source_transition_large,
        "large_steps_by_mode_transition": mode_transition_large,
        "all_step_stats_by_court_source_transition": court_transition_stats,
        "all_step_stats_by_source_transition": source_transition_stats,
        "all_step_stats_by_mode_transition": mode_transition_stats,
        "top20_court_source_transition_steps": court_transition_top[:20],
        "top20_source_transition_steps": source_transition_top[:20],
        "top20_mode_transition_steps": mode_transition_top[:20],
        "null_transition_counts_by_court_source": null_transition_counts(rows, "court_source"),
        "homography_assist_diagnostics": homography_diag,
        "ground_motion_fallback_diagnostics": fallback_diag,
        "rejected_assist_diagnostics": rejected_diag,
        "mode_flip_diagnostics": mode_diag,
        "viewer_consumption_check": viewer_check,
        "ranked_root_causes": [],
    }
    diagnosis["ranked_root_causes"] = make_ranked_root_causes(
        overall,
        large_steps,
        court_transition_large,
        source_transition_large,
        mode_diag,
        homography_diag,
        fallback_diag,
        viewer_check,
        args.large_step_px,
    )

    output_json = Path(args.output_json)
    output_txt = Path(args.output_txt)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(diagnosis, indent=2), encoding="utf-8")
    output_txt.write_text(build_text_summary(diagnosis), encoding="utf-8")

    print(f"[HYBRID-DIAG] rows={len(rows)} large_final_steps={len(large_steps)}")
    print(f"[HYBRID-DIAG] wrote {output_json}")
    print(f"[HYBRID-DIAG] wrote {output_txt}")
    print(f"[HYBRID-DIAG] final_stats={overall['ball_court_px']}")


if __name__ == "__main__":
    main()
