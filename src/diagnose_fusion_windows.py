#!/usr/bin/env python3
"""Window-level diagnosis for fusion_final outputs.

This script is diagnosis-only: it reads fusion/debug CSV files and writes
window reports. It does not import or modify production fusion behavior.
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


Point = Optional[Tuple[float, float]]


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
        if not text:
            return None
        try:
            parsed = json.loads(text)
            return parse_point(parsed)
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


def distance(a: Point, b: Point) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fps_from_summary(path: Path) -> float:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    # Prefer the first concrete FPS from the embedded inputs_used JSON.
    match = re.search(r'"fps"\s*:\s*([0-9.]+)', text)
    if match:
        return float(match.group(1))
    return 25.0


def parse_time_seconds(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    if len(parts) == 3:
        return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    raise ValueError(f"invalid time value: {value}")


def parse_windows(spec: str, fps: float) -> List[Dict[str, Any]]:
    windows = []
    for raw in spec.split(","):
        label = raw.strip()
        if not label:
            continue
        if "-" in label:
            start_text, end_text = [p.strip() for p in label.split("-", 1)]
        else:
            start_text = end_text = label
        start = int(round(parse_time_seconds(start_text) * fps))
        end = int(round(parse_time_seconds(end_text) * fps))
        if end < start:
            start, end = end, start
        windows.append({"label": label, "start_frame": start, "end_frame": end})
    return windows


def family(source: Any) -> str:
    s = str(source or "")
    if s.startswith("air_transition_") and "_to_" in s:
        return s.rsplit("_to_", 1)[-1]
    if "stereo3d" in s:
        return "stereo3d"
    if "cam2" in s:
        return "cam2"
    if "cam1" in s:
        return "cam1"
    if "bridge" in s:
        return "bridge"
    if "interpolation" in s:
        return "interpolation"
    if "hidden" in s:
        return "hidden"
    if "ground_both" in s:
        return "ground_both"
    return s or "missing"


def fmt_float(value: Optional[float]) -> str:
    return "" if value is None else f"{value:.3f}"


def frame_seconds(frame_idx: int, fps: float) -> str:
    return f"{frame_idx / fps:.3f}"


def exact_rows(rows_by_frame: Dict[int, Dict[str, Any]], start: int, end: int) -> List[Dict[str, Any]]:
    return [rows_by_frame[f] for f in range(start, end + 1) if f in rows_by_frame]


def source_switches(rows: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    switches = []
    prev = None
    for row in rows:
        if prev is not None and row.get("fusion_source") != prev.get("fusion_source"):
            switches.append((prev, row))
        prev = row
    return switches


def owner_switches(rows: Sequence[Dict[str, Any]]) -> int:
    count = 0
    prev = None
    for row in rows:
        owner = row.get("camera_owner")
        if prev is not None and owner != prev:
            count += 1
        prev = owner
    return count


def first_wrong_stage(rows: Sequence[Dict[str, Any]], diag_by_frame: Dict[int, Dict[str, Any]]) -> str:
    if not rows:
        return "unknown_needs_more_evidence"
    if any(r.get("physical_state") == "ground" and r.get("fusion_source", "").startswith("ground_hidden") for r in rows):
        return "camera reliability"
    if any(r.get("physical_state") == "ground" and r.get("fusion_source") in {"ground_cam1_only", "ground_cam2_only"} for r in rows):
        return "camera-owner/reference selection"
    for row in rows:
        d = diag_by_frame.get(int(row["frame_idx"]), {})
        selected = d.get("selected_source_family") or family(row.get("fusion_source"))
        best = d.get("best_evidence_source")
        if parse_bool(d.get("stereo3d_available")) and selected != "stereo3d":
            return "stereo/3D rejection"
        if selected == "bridge" and (parse_bool(d.get("cam1_reliable")) or parse_bool(d.get("cam2_reliable"))):
            return "physical bridge"
        if selected != best and best:
            return "camera-owner/reference selection"
    if any("transition" in str(r.get("fusion_source")) for r in rows):
        return "transition blending"
    if any(family(r.get("fusion_source")) == "bridge" for r in rows):
        return "physical bridge"
    return "final selection"


def failure_labels(rows: Sequence[Dict[str, Any]], diag_by_frame: Dict[int, Dict[str, Any]]) -> List[str]:
    labels = set()
    switches = source_switches(rows)
    if len(switches) >= 3:
        labels.add("source_switch_jitter")
    if any("transition" in str(r.get("fusion_source")) for r in rows):
        labels.add("transition_jump")
    if any(family(r.get("fusion_source")) == "bridge" for r in rows):
        labels.add("bridge_delay")
    if any(family(r.get("fusion_source")) == "bridge" and (parse_bool(diag_by_frame.get(int(r["frame_idx"]), {}).get("cam1_reliable")) or parse_bool(diag_by_frame.get(int(r["frame_idx"]), {}).get("cam2_reliable"))) for r in rows):
        labels.add("bridge_used_despite_better_observation")
    if any(r.get("fusion_source") in {"ground_cam1_only", "ground_cam2_only"} for r in rows):
        labels.add("wrong_camera_reference")
    if any(str(r.get("fusion_source", "")).startswith("ground_hidden") for r in rows):
        labels.add("ground_hidden_no_evidence")
    if len(rows) <= 3 and any(parse_float(r.get("final_step_px")) and parse_float(r.get("final_step_px")) > 25 for r in rows):
        labels.add("single_frame_spike")
    if not labels:
        labels.add("unknown_needs_more_evidence")
    return sorted(labels)


def selected_disagrees(row: Dict[str, Any], d: Dict[str, Any]) -> bool:
    selected = d.get("selected_source_family") or family(row.get("fusion_source"))
    best = d.get("best_evidence_source")
    if best and selected != best:
        return True
    if selected == "bridge" and (parse_bool(d.get("cam1_reliable")) or parse_bool(d.get("cam2_reliable"))):
        direct_dist = max(
            parse_float(d.get("distance_final_to_cam1_observation_px")) or 0.0,
            parse_float(d.get("distance_final_to_cam2_observation_px")) or 0.0,
        )
        return direct_dist > 70.0
    return False


def summarize_window(
    window: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    diag_by_frame: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    steps = [parse_float(r.get("final_step_px")) for r in rows]
    steps = [s for s in steps if s is not None]
    disagreements = [parse_float(diag_by_frame.get(int(r["frame_idx"]), {}).get("field_disagreement_px")) for r in rows]
    disagreements = [d for d in disagreements if d is not None]
    switch_rows = source_switches(rows)
    bridge_frames = sum(1 for r in rows if family(r.get("fusion_source")) == "bridge")
    stereo_frames = sum(1 for r in rows if parse_bool(r.get("stereo_valid")))
    cam1_rel = sum(1 for r in rows if parse_bool(r.get("cam1_observation_reliable")))
    cam2_rel = sum(1 for r in rows if parse_bool(r.get("cam2_observation_reliable")))
    conflicts = [r for r in rows if selected_disagrees(r, diag_by_frame.get(int(r["frame_idx"]), {}))]
    top = sorted(rows, key=lambda r: parse_float(r.get("final_step_px")) or -1.0, reverse=True)[:5]
    source_counts = Counter(str(r.get("fusion_source")) for r in rows)
    main_pattern = "; ".join(f"{k}:{v}" for k, v in source_counts.most_common(4))
    return {
        "time_window": window["label"],
        "frame_start": window["start_frame"],
        "frame_end": window["end_frame"],
        "frame_count": len(rows),
        "earliest_wrong_stage": first_wrong_stage(rows, diag_by_frame),
        "failure_type": "|".join(failure_labels(rows, diag_by_frame)),
        "main_selected_source_pattern": main_pattern,
        "source_switch_count": len(switch_rows),
        "owner_switch_count": owner_switches(rows),
        "max_final_step_px": fmt_float(max(steps) if steps else None),
        "median_final_step_px": fmt_float(median(steps) if steps else None),
        "max_cam1_cam2_disagreement_px": fmt_float(max(disagreements) if disagreements else None),
        "median_cam1_cam2_disagreement_px": fmt_float(median(disagreements) if disagreements else None),
        "bridge_dominated_frames": bridge_frames,
        "valid_stereo_frames": stereo_frames,
        "cam1_reliable_frames": cam1_rel,
        "cam2_reliable_frames": cam2_rel,
        "selected_disagrees_with_best_available_frames": len(conflicts),
        "top_bad_frames": ",".join(str(r["frame_idx"]) for r in top),
        "confidence": "high" if rows else "insufficient",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create diagnosis-only fusion window reports.")
    parser.add_argument("--fusion-csv", required=True)
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--problem-csv", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--frame-diagnosis-csv", default="")
    parser.add_argument("--windows", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    fusion_rows = read_csv(Path(args.fusion_csv))
    diag_path = Path(args.frame_diagnosis_csv) if args.frame_diagnosis_csv else Path(args.fusion_csv).parent.parent / "debug_outputs" / "fusion_diagnosis" / "frame_diagnosis.csv"
    diag_rows = read_csv(diag_path)
    rows_by_frame = {int(r["frame_idx"]): r for r in fusion_rows}
    diag_by_frame = {int(r["frame_idx"]): r for r in diag_rows}
    fps = fps_from_summary(Path(args.summary))
    windows = parse_windows(args.windows, fps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_details: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    switch_out: List[Dict[str, Any]] = []
    jumps_out: List[Dict[str, Any]] = []
    conflicts_out: List[Dict[str, Any]] = []

    for window in windows:
        start = int(window["start_frame"])
        end = int(window["end_frame"])
        context_start, context_end = (max(0, start - 50), end + 50) if start == end else (start, end)
        exact = exact_rows(rows_by_frame, start, end)
        context = exact_rows(rows_by_frame, context_start, context_end)
        summaries.append(summarize_window(window, exact, diag_by_frame))

        prev_by_frame = {int(context[i]["frame_idx"]): context[i - 1] for i in range(1, len(context))}
        next_by_frame = {int(context[i]["frame_idx"]): context[i + 1] for i in range(0, max(0, len(context) - 1))}
        for row in context:
            f = int(row["frame_idx"])
            d = diag_by_frame.get(f, {})
            prev = prev_by_frame.get(f, {})
            nxt = next_by_frame.get(f, {})
            final = parse_point(row.get("final_field_px"))
            cam1 = parse_point(row.get("cam1_field_px"))
            cam2 = parse_point(row.get("cam2_field_px"))
            stereo = parse_point(row.get("stereo_field_px"))
            bridge = parse_point(row.get("bridge_field_px"))
            detail = {
                "time_window": window["label"],
                "is_exact_window": start <= f <= end,
                "frame_idx": f,
                "timestamp": frame_seconds(f, fps),
                "physical_state": row.get("physical_state"),
                "event_id": row.get("event_id"),
                "fusion_source": row.get("fusion_source"),
                "previous_fusion_source": prev.get("fusion_source", ""),
                "next_fusion_source": nxt.get("fusion_source", ""),
                "camera_owner": row.get("camera_owner"),
                "previous_camera_owner": prev.get("camera_owner", ""),
                "next_camera_owner": nxt.get("camera_owner", ""),
                "selected_source_reason": row.get("selected_source_reason"),
                "diagnosis_issue": row.get("diagnosis_issue"),
                "final_field_px": row.get("final_field_px"),
                "final_step_px": row.get("final_step_px"),
                "visible": final is not None,
                "cam1_projected_field_point": row.get("cam1_field_px"),
                "cam2_projected_field_point": row.get("cam2_field_px"),
                "stereo_field_point": row.get("stereo_field_px"),
                "bridge_interpolation_field_point": row.get("bridge_field_px"),
                "final_to_cam1_distance": fmt_float(distance(final, cam1)),
                "final_to_cam2_distance": fmt_float(distance(final, cam2)),
                "final_to_stereo_distance": fmt_float(distance(final, stereo)),
                "final_to_bridge_distance": fmt_float(distance(final, bridge)),
                "cam1_to_cam2_disagreement": fmt_float(distance(cam1, cam2)),
                "stereo_valid": row.get("stereo_valid"),
                "stereo_rejection_reason": row.get("stereo_reject_reason"),
                "best_evidence_source": d.get("best_evidence_source", ""),
                "selected_source_family": d.get("selected_source_family", family(row.get("fusion_source"))),
                "selected_disagrees_with_best_available": selected_disagrees(row, d),
                "transition_blend_applied": row.get("transition_blend_applied"),
                "transition_blend_frames_remaining": row.get("transition_blend_frames_remaining"),
                "cam1_reliable": row.get("cam1_observation_reliable"),
                "cam2_reliable": row.get("cam2_observation_reliable"),
            }
            frame_details.append(detail)
            if detail["selected_disagrees_with_best_available"]:
                conflicts_out.append(detail)

        for prev, row in source_switches(context):
            f = int(row["frame_idx"])
            if not (start <= f <= end or start == end):
                continue
            switch_out.append(
                {
                    "time_window": window["label"],
                    "is_exact_window": start <= f <= end,
                    "frame_idx": f,
                    "timestamp": frame_seconds(f, fps),
                    "from_source": prev.get("fusion_source"),
                    "to_source": row.get("fusion_source"),
                    "from_owner": prev.get("camera_owner"),
                    "to_owner": row.get("camera_owner"),
                    "jump_px": row.get("final_step_px"),
                    "selected_source_reason": row.get("selected_source_reason"),
                    "best_evidence_source": diag_by_frame.get(f, {}).get("best_evidence_source", ""),
                }
            )

        exact_or_context = context if start == end else exact
        for row in sorted(exact_or_context, key=lambda r: parse_float(r.get("final_step_px")) or -1.0, reverse=True)[:10]:
            f = int(row["frame_idx"])
            jumps_out.append(
                {
                    "time_window": window["label"],
                    "is_exact_window": start <= f <= end,
                    "frame_idx": f,
                    "timestamp": frame_seconds(f, fps),
                    "final_step_px": row.get("final_step_px"),
                    "fusion_source": row.get("fusion_source"),
                    "camera_owner": row.get("camera_owner"),
                    "selected_source_reason": row.get("selected_source_reason"),
                    "diagnosis_issue": row.get("diagnosis_issue"),
                }
            )

    write_csv(out_dir / "window_summary.csv", summaries)
    write_csv(out_dir / "window_frame_detail.csv", frame_details)
    write_csv(out_dir / "source_switches.csv", switch_out)
    write_csv(out_dir / "top_jumps.csv", jumps_out)
    write_csv(out_dir / "evidence_conflicts.csv", conflicts_out)

    report_lines = [
        "# Fusion Window Diagnosis",
        "",
        f"FPS used: {fps:.6f}",
        f"Fusion CSV: {Path(args.fusion_csv)}",
        f"Frame diagnosis CSV: {diag_path}",
        "",
        "## Window Summary",
        "",
    ]
    for row in summaries:
        report_lines.extend(
            [
                f"### {row['time_window']} ({row['frame_start']}-{row['frame_end']})",
                f"- earliest wrong stage: {row['earliest_wrong_stage']}",
                f"- failure type: {row['failure_type']}",
                f"- selected source pattern: {row['main_selected_source_pattern']}",
                f"- switches: {row['source_switch_count']} source, {row['owner_switch_count']} owner",
                f"- max/median final step px: {row['max_final_step_px']} / {row['median_final_step_px']}",
                f"- max/median cam1-cam2 disagreement px: {row['max_cam1_cam2_disagreement_px']} / {row['median_cam1_cam2_disagreement_px']}",
                f"- bridge/stereo/cam1/cam2 frames: {row['bridge_dominated_frames']} / {row['valid_stereo_frames']} / {row['cam1_reliable_frames']} / {row['cam2_reliable_frames']}",
                f"- selected disagrees with best/direct evidence frames: {row['selected_disagrees_with_best_available_frames']}",
                f"- top bad frames: {row['top_bad_frames']}",
                "",
            ]
        )
    (out_dir / "diagnosis_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    repair_plan = """# Repair Plan Draft

1. Add source hysteresis around ground single-camera owner changes and air owner takeovers.
2. Reclassify physical bridge primary as a candidate that can be overridden by strong same-frame observations when bridge-to-observation distance is large.
3. Add transition checks for bridge/cam2/interpolation changes that are under the current large-jump threshold but still visible in short windows.
4. Strengthen problem-frame diagnostics so intentional bridge policy frames can still be reported as visually suspect.

This file is diagnosis-only guidance; no production behavior was changed.
"""
    (out_dir / "repair_plan.md").write_text(repair_plan, encoding="utf-8")


if __name__ == "__main__":
    main()
