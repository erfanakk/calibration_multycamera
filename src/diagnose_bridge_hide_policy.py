#!/usr/bin/env python3
"""Diagnosis-only bridge/hide policy audit for fusion outputs.

This script reads existing fusion/debug CSV files and writes separate audit
artifacts. It does not import or modify production fusion behavior.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple


Point = Optional[Tuple[float, float]]
FPS = 25.003394
WINDOW_RE = re.compile(r"^(\d+):(\d+)-(\d+):(\d+)$")


def parse_point(value: Any) -> Point:
    if value in (None, ""):
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() == "nan":
            return None
        try:
            return parse_point(json.loads(text))
        except Exception:
            return None
    return None


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def parse_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except Exception:
        return None
    return result if math.isfinite(result) else None


def parse_int(value: Any) -> Optional[int]:
    f = parse_float(value)
    return None if f is None else int(f)


def distance(a: Point, b: Point) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def fmt_point(point: Point) -> str:
    if point is None:
        return ""
    return f"[{point[0]:.2f}, {point[1]:.2f}]"


def fmt_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_windows(text: str) -> List[Tuple[str, int, int]]:
    windows: List[Tuple[str, int, int]] = []
    for raw in [part.strip() for part in text.split(",") if part.strip()]:
        match = WINDOW_RE.match(raw)
        if not match:
            raise ValueError(f"Bad window label: {raw}")
        sm, ss, em, es = [int(part) for part in match.groups()]
        start = int(round((sm * 60 + ss) * FPS))
        end = int(round((em * 60 + es) * FPS))
        windows.append((raw, start, end))
    return windows


def in_source_family(source: str, family: str) -> bool:
    return family in (source or "").lower()


def is_visible(row: Dict[str, Any]) -> bool:
    return parse_point(row.get("final_field_px")) is not None and "hidden" not in str(row.get("fusion_source", ""))


def stability_run(rows_by_frame: Dict[int, Dict[str, Any]], frame: int, cam: str) -> int:
    prev_point: Point = None
    count = 0
    for idx in range(frame - 2, frame + 3):
        row = rows_by_frame.get(idx)
        if not row or not parse_bool(row.get(f"{cam}_observation_reliable")):
            prev_point = None
            continue
        point = parse_point(row.get(f"{cam}_field_px"))
        if point is None:
            prev_point = None
            continue
        if prev_point is None or (distance(prev_point, point) or 9999) <= 35.0:
            count += 1
        prev_point = point
    return count


def visible_neighbors(frames: List[int], visible_set: set[int], frame: int) -> Tuple[Optional[int], Optional[int], int]:
    prev_frame = next((idx for idx in range(frame - 1, min(frames) - 1, -1) if idx in visible_set), None)
    next_frame = next((idx for idx in range(frame + 1, max(frames) + 1) if idx in visible_set), None)
    if prev_frame is None or next_frame is None:
        return prev_frame, next_frame, 9999
    return prev_frame, next_frame, next_frame - prev_frame - 1


def nearby_text(rows_by_frame: Dict[int, Dict[str, Any]], frame: int, key: str, radius: int = 3) -> str:
    values = []
    for idx in range(frame - radius, frame + radius + 1):
        row = rows_by_frame.get(idx)
        if row:
            values.append(str(row.get(key, "")))
    return "|".join(values)


def nearby_steps(rows_by_frame: Dict[int, Dict[str, Any]], frame: int, radius: int = 3) -> str:
    values = []
    for idx in range(frame - radius, frame + radius + 1):
        value = parse_float(rows_by_frame.get(idx, {}).get("final_step_px"))
        values.append("" if value is None else f"{value:.1f}")
    return "|".join(values)


def classify_bridge(
    row: Dict[str, Any],
    diag: Dict[str, Any],
    cam1_run: int,
    cam2_run: int,
    gap_if_hidden: int,
) -> Tuple[str, str, str]:
    source = str(row.get("fusion_source", ""))
    final_step = parse_float(row.get("final_step_px")) or 0.0
    bridge = parse_point(row.get("bridge_field_px"))
    cam1 = parse_point(row.get("cam1_field_px"))
    cam2 = parse_point(row.get("cam2_field_px"))
    stereo = parse_point(row.get("stereo_field_px"))
    b_cam1 = distance(bridge, cam1)
    b_cam2 = distance(bridge, cam2)
    b_stereo = distance(bridge, stereo)
    cam1_stable = parse_bool(row.get("cam1_observation_reliable")) and cam1_run >= 3
    cam2_stable = parse_bool(row.get("cam2_observation_reliable")) and cam2_run >= 3
    stereo_valid = parse_bool(row.get("stereo_valid"))
    corrected_bridge = "corrected_bridge" in source or parse_bool(row.get("bridge_corrected_by_mono"))
    direct_distances = [d for d in [b_cam1 if cam1_stable else None, b_cam2 if cam2_stable else None, b_stereo if stereo_valid else None] if d is not None]
    far_from_direct = bool(direct_distances and min(direct_distances) > 75.0)
    no_stable_direct = not (cam1_stable or cam2_stable or stereo_valid)
    diag_issue = str(row.get("diagnosis_issue", "")) + "|" + str(diag.get("policy_diagnostics", ""))

    if no_stable_direct and corrected_bridge and bridge is not None:
        return (
            "bridge_good_keep",
            "Corrected bridge is already shaped by accepted mono/stereo anchors and preserves protected continuity.",
            "keep corrected bridge",
        )
    if no_stable_direct and bridge is not None:
        if gap_if_hidden <= 3 and final_step > 35.0:
            return (
                "bridge_bad_should_hide",
                "Bridge is selected with no stable direct evidence, a large final step, and hiding would create only a short gap.",
                "consider selective hide only after visual confirmation",
            )
        return (
            "bridge_only_valid_evidence",
            "Bridge is the only stable support in this local neighborhood; hiding would risk removing continuity.",
            "keep bridge unless visual review proves stale",
        )
    if far_from_direct and ("bridge_selected_over_stable_camera" in diag_issue or cam1_stable or cam2_stable):
        return (
            "bridge_bad_should_override",
            "Stable direct evidence exists and is far from the selected bridge point.",
            "prefer targeted override to the stable direct source",
        )
    if far_from_direct and stereo_valid:
        return (
            "bridge_bad_should_override",
            "Valid stereo is far from the selected bridge point.",
            "prefer targeted stereo override when transition is smooth",
        )
    if final_step <= 15.0 and "bridge" in source:
        return (
            "bridge_good_keep",
            "Bridge keeps a small-step visible trajectory and avoids a visibility break.",
            "keep bridge",
        )
    return (
        "bridge_delayed_but_acceptable",
        "Bridge may lag direct evidence but still provides continuity without a severe local jump.",
        "keep bridge while improving targeted override evidence",
    )


def classify_hide(
    row: Dict[str, Any],
    diag: Dict[str, Any],
    gap_if_hidden: int,
    segment_preserve: bool,
    cam1_run: int,
    cam2_run: int,
) -> Tuple[str, str, str]:
    source = str(row.get("fusion_source", ""))
    issue = str(row.get("diagnosis_issue", "")) + "|" + str(diag.get("policy_diagnostics", ""))
    step = parse_float(row.get("final_step_px")) or 0.0
    air_phase = str(row.get("air_phase", ""))
    during_landing_or_shot = row.get("physical_state") == "air" or air_phase not in {"", "ground"}
    stable_direct = (
        (parse_bool(row.get("cam1_observation_reliable")) and cam1_run >= 3)
        or (parse_bool(row.get("cam2_observation_reliable")) and cam2_run >= 3)
        or parse_bool(row.get("stereo_valid"))
    )

    if segment_preserve and step <= 20.0:
        return (
            "do_not_hide_good_duration",
            "Frame is part of a mostly continuous event and has a small local step.",
            "keep visible; address source choice instead",
        )
    if gap_if_hidden > 5:
        return (
            "hide_would_create_bad_gap",
            "Removing this frame would create a long visible gap.",
            "do not hide",
        )
    if during_landing_or_shot and segment_preserve and not ("bridge_bad_should_hide" in issue):
        return (
            "hide_would_break_landing_or_shot",
            "Frame overlaps a visible air/landing run whose duration should be preserved.",
            "do not hide unless a tighter wrong-frame rule is proven",
        )
    if "bridge" in source and "bridge_selected_over_stable_camera" in issue and stable_direct:
        return (
            "candidate_hide_wrong_fusion",
            "Bridge-selected point conflicts with stable direct evidence; hiding is secondary to override.",
            "prefer override; hide only if direct source transition is worse",
        )
    if step >= 35.0 and not stable_direct and gap_if_hidden <= 3:
        return (
            "candidate_hide_wrong_fusion",
            "Large isolated step with no stable direct evidence and only a short resulting gap.",
            "selective hide is plausible after manual visual check",
        )
    if "interpolation" in source and step >= 30.0:
        return (
            "hide_only_if_short_gap_interpolation_can_cover",
            "Interpolation/transition frame has a large step but may be recoverable by short-gap handling.",
            "manual review before hiding",
        )
    if step >= 30.0 or "wrong" in issue or "jump" in issue:
        return (
            "needs_manual_visual_review",
            "Frame has jump/wrong-source symptoms but evidence does not prove hiding is better than visibility.",
            "review visually before any hide policy",
        )
    return (
        "safe_to_keep_visible",
        "No quantitative evidence that the visible point is worse than no point.",
        "keep visible",
    )


def segment_key(row: Dict[str, Any]) -> str:
    event_id = str(row.get("event_id", "")).strip()
    if event_id and event_id.lower() != "nan":
        return event_id
    return "ground"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-csv", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--problem-csv", required=True)
    parser.add_argument("--frame-diagnosis-csv", required=True)
    parser.add_argument("--windows", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    fusion_rows = read_csv(Path(args.fusion_csv))
    diag_rows = read_csv(Path(args.frame_diagnosis_csv))
    events = read_csv(Path(args.events_csv))
    windows = parse_windows(args.windows)
    out_dir = Path(args.out_dir)

    rows_by_frame = {int(row["frame_idx"]): row for row in fusion_rows}
    diag_by_frame = {int(row["frame_idx"]): row for row in diag_rows}
    all_frames = sorted(rows_by_frame)
    visible_set = {idx for idx, row in rows_by_frame.items() if is_visible(row)}
    event_by_id = {str(parse_int(row.get("event_id"))): row for row in events if parse_int(row.get("event_id")) is not None}

    bridge_rows: List[Dict[str, Any]] = []
    hide_rows: List[Dict[str, Any]] = []
    duration_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for label, start, end in windows:
        frames = [idx for idx in all_frames if start <= idx <= end]
        context_frames = [idx for idx in all_frames if start - 50 <= idx <= end + 50]
        frame_set = set(frames)
        segment_ids = sorted({segment_key(rows_by_frame[idx]) for idx in frames})
        preserve_by_segment: Dict[str, bool] = {}

        for seg in segment_ids:
            seg_rows = [rows_by_frame[idx] for idx in context_frames if segment_key(rows_by_frame[idx]) == seg]
            if not seg_rows:
                continue
            visible = [row for row in seg_rows if is_visible(row)]
            hidden = len(seg_rows) - len(visible)
            steps = [parse_float(row.get("final_step_px")) for row in visible]
            steps = [step for step in steps if step is not None]
            sources = [str(row.get("fusion_source", "")) for row in seg_rows]
            owners = [str(row.get("camera_owner", "")) for row in seg_rows]
            source_switches = sum(1 for a, b in zip(sources, sources[1:]) if a != b)
            owner_switches = sum(1 for a, b in zip(owners, owners[1:]) if a != b)
            air_seg = seg != "ground"
            visible_ratio = len(visible) / max(1, len(seg_rows))
            preserve = air_seg and visible_ratio >= 0.9
            preserve_by_segment[seg] = preserve
            event_row = event_by_id.get(seg, {})
            reason = "air event currently has near-complete visible duration" if preserve else "not a protected mostly-visible air duration"
            if event_row:
                reason += f"; event_label={event_row.get('event_label', '')}"
            duration_rows.append(
                {
                    "window_label": label,
                    "event_id": seg,
                    "segment_start_frame": min(parse_int(row.get("frame_idx")) or 0 for row in seg_rows),
                    "segment_end_frame": max(parse_int(row.get("frame_idx")) or 0 for row in seg_rows),
                    "visible_frames": len(visible),
                    "hidden_frames": hidden,
                    "bridge_frames": sum(1 for source in sources if "physical_bridge" in source or "corrected_bridge" in source),
                    "cam1_frames": sum(1 for source in sources if "cam1" in source),
                    "cam2_frames": sum(1 for source in sources if "cam2" in source),
                    "stereo_frames": sum(1 for source in sources if "stereo3d" in source),
                    "interpolation_frames": sum(1 for source in sources if "interpolation" in source),
                    "max_final_step_px": fmt_float(max(steps) if steps else None),
                    "median_final_step_px": fmt_float(median(steps) if steps else None),
                    "source_switches": source_switches,
                    "owner_switches": owner_switches,
                    "should_preserve_duration": preserve,
                    "can_hide_local_bad_frames": (not preserve) or hidden > 0,
                    "do_not_hide_reason": reason,
                }
            )

        hide_candidates_this_window = 0
        safe_hide_this_window = 0
        unsafe_hide_this_window = 0
        duration_preserve_frames = 0

        for idx in frames:
            row = rows_by_frame[idx]
            diag = diag_by_frame.get(idx, {})
            source = str(row.get("fusion_source", ""))
            prev_idx, next_idx, gap = visible_neighbors(all_frames, visible_set - {idx}, idx)
            cam1_run = stability_run(rows_by_frame, idx, "cam1")
            cam2_run = stability_run(rows_by_frame, idx, "cam2")
            seg = segment_key(row)
            preserve = preserve_by_segment.get(seg, False)
            if preserve:
                duration_preserve_frames += 1
            is_bridge_selected = source in {"air_physical_bridge_primary", "air_corrected_bridge_primary"} or (
                source.endswith("bridge") and str(row.get("camera_owner")) == "bridge"
            )
            bridge_class = ""
            if is_bridge_selected:
                bridge_class, bridge_reason, bridge_rec = classify_bridge(row, diag, cam1_run, cam2_run, gap)
                bridge_rows.append(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": fmt_float(idx / FPS),
                        "window_label": label,
                        "event_id": row.get("event_id", ""),
                        "physical_state": row.get("physical_state", ""),
                        "air_phase": row.get("air_phase", ""),
                        "fusion_source": row.get("fusion_source", ""),
                        "camera_owner": row.get("camera_owner", ""),
                        "final_field_px": fmt_point(parse_point(row.get("final_field_px"))),
                        "bridge_field_px": fmt_point(parse_point(row.get("bridge_field_px"))),
                        "cam1_field_px": fmt_point(parse_point(row.get("cam1_field_px"))),
                        "cam2_field_px": fmt_point(parse_point(row.get("cam2_field_px"))),
                        "stereo_field_px": fmt_point(parse_point(row.get("stereo_field_px"))),
                        "cam1_reliable": parse_bool(row.get("cam1_observation_reliable")),
                        "cam2_reliable": parse_bool(row.get("cam2_observation_reliable")),
                        "stereo_valid": parse_bool(row.get("stereo_valid")),
                        "bridge_confidence": fmt_float(parse_float(row.get("bridge_confidence"))),
                        "final_step_px": fmt_float(parse_float(row.get("final_step_px"))),
                        "bridge_to_cam1_px": fmt_float(distance(parse_point(row.get("bridge_field_px")), parse_point(row.get("cam1_field_px")))),
                        "bridge_to_cam2_px": fmt_float(distance(parse_point(row.get("bridge_field_px")), parse_point(row.get("cam2_field_px")))),
                        "bridge_to_stereo_px": fmt_float(distance(parse_point(row.get("bridge_field_px")), parse_point(row.get("stereo_field_px")))),
                        "final_to_cam1_px": fmt_float(parse_float(diag.get("distance_final_to_cam1_observation_px")) or distance(parse_point(row.get("final_field_px")), parse_point(row.get("cam1_field_px")))),
                        "final_to_cam2_px": fmt_float(parse_float(diag.get("distance_final_to_cam2_observation_px")) or distance(parse_point(row.get("final_field_px")), parse_point(row.get("cam2_field_px")))),
                        "final_to_stereo_px": fmt_float(parse_float(diag.get("distance_final_to_stereo3d_px")) or distance(parse_point(row.get("final_field_px")), parse_point(row.get("stereo_field_px")))),
                        "local_cam1_stability_run": cam1_run,
                        "local_cam2_stability_run": cam2_run,
                        "previous_source": rows_by_frame.get(idx - 1, {}).get("fusion_source", ""),
                        "next_source": rows_by_frame.get(idx + 1, {}).get("fusion_source", ""),
                        "bridge_classification": bridge_class,
                        "reason": bridge_reason,
                        "recommendation": bridge_rec,
                    }
                )

            step = parse_float(row.get("final_step_px")) or 0.0
            issue = str(row.get("diagnosis_issue", "")) + "|" + str(diag.get("policy_diagnostics", ""))
            should_audit_hide = (
                idx in frame_set
                and is_visible(row)
                and (
                    step >= 30.0
                    or "bridge_selected_over_stable_camera" in issue
                    or "wrong" in issue
                    or "jump" in issue
                    or bridge_class in {"bridge_bad_should_hide", "bridge_bad_should_override"}
                )
            )
            if should_audit_hide:
                hide_class, hide_reason, hide_rec = classify_hide(row, diag, gap, preserve, cam1_run, cam2_run)
                hide_candidates_this_window += 1
                if hide_class == "candidate_hide_wrong_fusion" and "hide" in hide_rec:
                    safe_hide_this_window += 1
                if hide_class.startswith("hide_would") or hide_class == "do_not_hide_good_duration":
                    unsafe_hide_this_window += 1
                hide_rows.append(
                    {
                        "frame_idx": idx,
                        "timestamp_sec": fmt_float(idx / FPS),
                        "window_label": label,
                        "event_id": row.get("event_id", ""),
                        "physical_state": row.get("physical_state", ""),
                        "air_phase": row.get("air_phase", ""),
                        "fusion_source": row.get("fusion_source", ""),
                        "camera_owner": row.get("camera_owner", ""),
                        "final_field_px": fmt_point(parse_point(row.get("final_field_px"))),
                        "final_step_px": fmt_float(parse_float(row.get("final_step_px"))),
                        "diagnosis_issue": row.get("diagnosis_issue", "") or diag.get("policy_diagnostics", ""),
                        "previous_visible_frame": prev_idx or "",
                        "next_visible_frame": next_idx or "",
                        "gap_if_hidden_frames": gap,
                        "would_create_bad_gap": gap > 5,
                        "would_reduce_good_duration": preserve,
                        "during_landing_or_shot": row.get("physical_state") == "air" or str(row.get("air_phase", "")) not in {"", "ground"},
                        "nearby_sources": nearby_text(rows_by_frame, idx, "fusion_source"),
                        "nearby_steps": nearby_steps(rows_by_frame, idx),
                        "hide_classification": hide_class,
                        "reason": hide_reason,
                        "recommendation": hide_rec,
                    }
                )

        bridge_counts = Counter(row["bridge_classification"] for row in bridge_rows if row["window_label"] == label)
        if bridge_counts.get("bridge_bad_should_override", 0):
            next_action = "keep bridge but add better override"
            confidence = "medium"
        elif bridge_counts.get("bridge_bad_should_hide", 0):
            next_action = "selective hiding only for wrong bridge/no-evidence frames"
            confidence = "low"
        elif bridge_counts.get("bridge_only_valid_evidence", 0) or bridge_counts.get("bridge_good_keep", 0):
            next_action = "bridge retention"
            confidence = "medium"
        else:
            next_action = "no code change / manual review"
            confidence = "low"
        summary_rows.append(
            {
                "window_label": label,
                "frame_start": start,
                "frame_end": end,
                "bridge_frames_total": sum(bridge_counts.values()),
                "bridge_good_keep": bridge_counts.get("bridge_good_keep", 0) + bridge_counts.get("bridge_delayed_but_acceptable", 0),
                "bridge_bad_should_override": bridge_counts.get("bridge_bad_should_override", 0),
                "bridge_bad_should_hide": bridge_counts.get("bridge_bad_should_hide", 0),
                "bridge_only_valid_evidence": bridge_counts.get("bridge_only_valid_evidence", 0),
                "hide_candidate_frames": hide_candidates_this_window,
                "safe_hide_frames": safe_hide_this_window,
                "unsafe_hide_frames": unsafe_hide_this_window,
                "duration_preserve_frames": duration_preserve_frames,
                "recommended_next_action": next_action,
                "confidence": confidence,
            }
        )

    bridge_fields = [
        "frame_idx", "timestamp_sec", "window_label", "event_id", "physical_state", "air_phase",
        "fusion_source", "camera_owner", "final_field_px", "bridge_field_px", "cam1_field_px",
        "cam2_field_px", "stereo_field_px", "cam1_reliable", "cam2_reliable", "stereo_valid",
        "bridge_confidence", "final_step_px", "bridge_to_cam1_px", "bridge_to_cam2_px",
        "bridge_to_stereo_px", "final_to_cam1_px", "final_to_cam2_px", "final_to_stereo_px",
        "local_cam1_stability_run", "local_cam2_stability_run", "previous_source", "next_source",
        "bridge_classification", "reason", "recommendation",
    ]
    hide_fields = [
        "frame_idx", "timestamp_sec", "window_label", "event_id", "physical_state", "air_phase",
        "fusion_source", "camera_owner", "final_field_px", "final_step_px", "diagnosis_issue",
        "previous_visible_frame", "next_visible_frame", "gap_if_hidden_frames", "would_create_bad_gap",
        "would_reduce_good_duration", "during_landing_or_shot", "nearby_sources", "nearby_steps",
        "hide_classification", "reason", "recommendation",
    ]
    duration_fields = [
        "window_label", "event_id", "segment_start_frame", "segment_end_frame", "visible_frames",
        "hidden_frames", "bridge_frames", "cam1_frames", "cam2_frames", "stereo_frames",
        "interpolation_frames", "max_final_step_px", "median_final_step_px", "source_switches",
        "owner_switches", "should_preserve_duration", "can_hide_local_bad_frames", "do_not_hide_reason",
    ]
    summary_fields = [
        "window_label", "frame_start", "frame_end", "bridge_frames_total", "bridge_good_keep",
        "bridge_bad_should_override", "bridge_bad_should_hide", "bridge_only_valid_evidence",
        "hide_candidate_frames", "safe_hide_frames", "unsafe_hide_frames", "duration_preserve_frames",
        "recommended_next_action", "confidence",
    ]
    write_csv(out_dir / "bridge_frame_audit.csv", bridge_rows, bridge_fields)
    write_csv(out_dir / "hide_candidate_audit.csv", hide_rows, hide_fields)
    write_csv(out_dir / "duration_preservation_audit.csv", duration_rows, duration_fields)
    write_csv(out_dir / "window_bridge_hide_summary.csv", summary_rows, summary_fields)

    report = ["# Bridge/Hide Diagnosis Report", ""]
    report.append("Diagnosis-only audit. No production fusion behavior was changed.")
    report.append("")
    report.append("## Window summary")
    for row in summary_rows:
        report.append(
            f"- {row['window_label']}: bridge_total={row['bridge_frames_total']}, "
            f"keep={row['bridge_good_keep']}, override={row['bridge_bad_should_override']}, "
            f"hide={row['bridge_bad_should_hide']}, only_evidence={row['bridge_only_valid_evidence']}, "
            f"hide_candidates={row['hide_candidate_frames']}, action={row['recommended_next_action']} "
            f"({row['confidence']})"
        )
    report.append("")
    report.append("## Evidence limits")
    report.append("- The audit uses CSV diagnostics only; no video was rendered or visually inspected.")
    report.append("- Hide recommendations are candidates unless direct evidence shows no stable source and only a short visibility gap.")
    report.append("- One-frame windows use a +/-50-frame context for stability and gap checks.")
    (out_dir / "bridge_hide_diagnosis_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
