"""Read-only evidence report for air/parallax ball recovery.

This script answers whether currently hidden air/parallax frames still have
usable per-camera video-track evidence. It does not modify fusion output.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


DEFAULT_DIR = "data/videos/ball_2d_map_fusion"
DEFAULT_CAM1_TRACK_2D = f"{DEFAULT_DIR}/ball_tracks_2d_cam1.jsonl"
DEFAULT_CAM2_TRACK_2D = f"{DEFAULT_DIR}/ball_tracks_2d_cam2.jsonl"
DEFAULT_CAM1_COURT_TRACK = f"{DEFAULT_DIR}/ball_court_track_cam1.jsonl"
DEFAULT_CAM2_COURT_TRACK = f"{DEFAULT_DIR}/ball_court_track_cam2.jsonl"
DEFAULT_FUSION_JSONL = f"{DEFAULT_DIR}/ball_range_ownership_fused.jsonl"
DEFAULT_DEBUG_JSONL = f"{DEFAULT_DIR}/range_ownership_decision_debug.jsonl"
DEFAULT_OUTPUT_JSON = f"{DEFAULT_DIR}/air_ball_evidence_report.json"
DEFAULT_OUTPUT_TXT = f"{DEFAULT_DIR}/air_ball_evidence_summary.txt"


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


def point_exists(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None


def track_has_video(row: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(row, dict):
        return False
    return str(row.get("source", "missing")) in {"detected", "short_gap_predicted"} and point_exists(row.get("center_undist_newK"))


def track_is_real(row: Optional[Dict[str, Any]]) -> bool:
    return isinstance(row, dict) and str(row.get("source", "missing")) == "detected" and point_exists(row.get("center_undist_newK"))


def track_is_short_gap(row: Optional[Dict[str, Any]]) -> bool:
    return isinstance(row, dict) and str(row.get("source", "missing")) == "short_gap_predicted" and point_exists(row.get("center_undist_newK"))


def court_video_has_track(row: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(row, dict):
        return False
    return str(row.get("video_track_source", "missing")) in {"detected", "short_gap_predicted", "interpolated"} and point_exists(row.get("video_track_px"))


def hidden_runs(rows: Sequence[Dict[str, Any]], limit: int = 12) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    start: Optional[int] = None
    end: Optional[int] = None
    reasons: Counter = Counter()
    for row in rows:
        is_hidden_air = str(row.get("homography_state")) == "air" and not bool(row.get("trusted_for_display"))
        frame = int(row.get("frame_idx", 0))
        if is_hidden_air:
            if start is None:
                start = frame
                reasons = Counter()
            end = frame
            reasons[str(row.get("selection_reason", "unknown"))] += 1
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


def nearest_trusted_frames(rows: Sequence[Dict[str, Any]], idx: int) -> tuple[Optional[int], Optional[int]]:
    left = None
    right = None
    for pos in range(idx - 1, -1, -1):
        row = rows[pos]
        if row.get("trusted_for_display") and point_exists(row.get("ball_court_px")):
            left = int(row.get("frame_idx", 0))
            break
    for pos in range(idx + 1, len(rows)):
        row = rows[pos]
        if row.get("trusted_for_display") and point_exists(row.get("ball_court_px")):
            right = int(row.get("frame_idx", 0))
            break
    return left, right


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    fusion_rows = load_jsonl(Path(args.fusion_jsonl))
    cam1_2d = by_frame(load_jsonl(Path(args.cam1_track_2d)))
    cam2_2d = by_frame(load_jsonl(Path(args.cam2_track_2d)))
    cam1_court = by_frame(load_jsonl(Path(args.cam1_court_track)))
    cam2_court = by_frame(load_jsonl(Path(args.cam2_court_track)))
    debug_rows = load_jsonl(Path(args.decision_debug_jsonl))

    air_rows = [row for row in fusion_rows if str(row.get("homography_state")) == "air"]
    hidden_air = [row for row in air_rows if not bool(row.get("trusted_for_display"))]
    recoverable_stereo: List[int] = []
    recoverable_interp: List[int] = []
    recoverable_hold: List[int] = []
    not_recoverable: List[int] = []
    counts: Counter = Counter()

    frame_to_index = {int(row.get("frame_idx", 0)): idx for idx, row in enumerate(fusion_rows)}
    for row in air_rows:
        frame = int(row.get("frame_idx", 0))
        c1_2d = cam1_2d.get(frame)
        c2_2d = cam2_2d.get(frame)
        c1_court = cam1_court.get(frame)
        c2_court = cam2_court.get(frame)
        cam1_video = track_has_video(c1_2d) or court_video_has_track(c1_court)
        cam2_video = track_has_video(c2_2d) or court_video_has_track(c2_court)
        cam1_real = track_is_real(c1_2d) or str((c1_court or {}).get("video_track_source")) == "detected"
        cam2_real = track_is_real(c2_2d) or str((c2_court or {}).get("video_track_source")) == "detected"
        cam1_short = track_is_short_gap(c1_2d) or str((c1_court or {}).get("video_track_source")) == "short_gap_predicted"
        cam2_short = track_is_short_gap(c2_2d) or str((c2_court or {}).get("video_track_source")) == "short_gap_predicted"

        counts["air_frames_with_cam1_video_track"] += int(cam1_video)
        counts["air_frames_with_cam2_video_track"] += int(cam2_video)
        counts["air_frames_with_both_video_tracks"] += int(cam1_video and cam2_video)
        counts["air_frames_with_both_real_detections"] += int(cam1_real and cam2_real)
        counts["air_frames_with_one_real_detection"] += int((cam1_real or cam2_real) and not (cam1_real and cam2_real))
        counts["air_frames_with_only_short_gap"] += int((cam1_short or cam2_short) and not (cam1_real or cam2_real))
        if cam1_real and cam2_real:
            recoverable_stereo.append(frame)
            continue

        idx = frame_to_index.get(frame)
        left = right = None
        if idx is not None:
            left, right = nearest_trusted_frames(fusion_rows, idx)
        if cam1_video or cam2_video:
            if left is not None and right is not None and int(right) - int(left) - 1 <= int(args.max_interp_gap_frames):
                recoverable_interp.append(frame)
            elif left is not None and frame - int(left) <= int(args.max_mono_hold_frames):
                recoverable_hold.append(frame)
            else:
                not_recoverable.append(frame)
        else:
            not_recoverable.append(frame)

    recommendations: List[str] = []
    if recoverable_stereo:
        recommendations.append(f"Use stereo_3d/hybrid air recovery: {len(recoverable_stereo)} air frames have two real video detections.")
    if recoverable_interp:
        recommendations.append(f"Enable video_trail_interpolate/hybrid: {len(recoverable_interp)} air frames sit in short gaps with video evidence.")
    if counts["air_frames_with_both_video_tracks"] > counts["air_frames_with_both_real_detections"]:
        recommendations.append("Keep short-gap video tracks diagnostic unless gated; not every two-camera video trail frame is a real stereo anchor.")

    return {
        "inputs": {
            "cam1_track_2d": str(args.cam1_track_2d),
            "cam2_track_2d": str(args.cam2_track_2d),
            "cam1_court_track": str(args.cam1_court_track),
            "cam2_court_track": str(args.cam2_court_track),
            "fusion_jsonl": str(args.fusion_jsonl),
            "decision_debug_jsonl": str(args.decision_debug_jsonl),
            "debug_rows_loaded": int(len(debug_rows)),
        },
        "air_frames": int(len(air_rows)),
        "air_hidden_frames": int(len(hidden_air)),
        "air_frames_with_cam1_video_track": int(counts["air_frames_with_cam1_video_track"]),
        "air_frames_with_cam2_video_track": int(counts["air_frames_with_cam2_video_track"]),
        "air_frames_with_both_video_tracks": int(counts["air_frames_with_both_video_tracks"]),
        "air_frames_with_both_real_detections": int(counts["air_frames_with_both_real_detections"]),
        "air_frames_with_one_real_detection": int(counts["air_frames_with_one_real_detection"]),
        "air_frames_with_only_short_gap": int(counts["air_frames_with_only_short_gap"]),
        "air_recoverable_by_stereo_real": int(len(recoverable_stereo)),
        "air_recoverable_by_video_trail_interpolation": int(len(recoverable_interp)),
        "air_recoverable_by_mono_short_hold": int(len(recoverable_hold)),
        "air_not_recoverable": int(len(not_recoverable)),
        "sample_stereo_recoverable_frames": recoverable_stereo[:50],
        "sample_video_interp_recoverable_frames": recoverable_interp[:50],
        "sample_mono_hold_recoverable_frames": recoverable_hold[:50],
        "top_air_hidden_runs": hidden_runs(fusion_rows),
        "recommendations": recommendations,
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "Air Ball Evidence Diagnosis",
        "",
        f"Air frames: {report.get('air_frames')} hidden={report.get('air_hidden_frames')}",
        f"Video coverage: cam1={report.get('air_frames_with_cam1_video_track')} cam2={report.get('air_frames_with_cam2_video_track')} both={report.get('air_frames_with_both_video_tracks')}",
        f"Real detections: both={report.get('air_frames_with_both_real_detections')} one={report.get('air_frames_with_one_real_detection')} only_short_gap={report.get('air_frames_with_only_short_gap')}",
        f"Recoverable: stereo_real={report.get('air_recoverable_by_stereo_real')} video_interp={report.get('air_recoverable_by_video_trail_interpolation')} mono_hold={report.get('air_recoverable_by_mono_short_hold')} not_recoverable={report.get('air_not_recoverable')}",
        "",
        "Top hidden air runs:",
    ]
    for run in report.get("top_air_hidden_runs", [])[:8]:
        lines.append(f"  {run.get('start_frame')}-{run.get('end_frame')} len={run.get('length')} reasons={run.get('reason_counts')}")
    lines.append("")
    lines.append("Recommendations:")
    for rec in report.get("recommendations", []):
        lines.append(f"  - {rec}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose video evidence available for air-ball recovery.")
    parser.add_argument("--cam1-track-2d", default=DEFAULT_CAM1_TRACK_2D)
    parser.add_argument("--cam2-track-2d", default=DEFAULT_CAM2_TRACK_2D)
    parser.add_argument("--cam1-court-track", default=DEFAULT_CAM1_COURT_TRACK)
    parser.add_argument("--cam2-court-track", default=DEFAULT_CAM2_COURT_TRACK)
    parser.add_argument("--fusion-jsonl", default=DEFAULT_FUSION_JSONL)
    parser.add_argument("--decision-debug-jsonl", default=DEFAULT_DEBUG_JSONL)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-txt", default=DEFAULT_OUTPUT_TXT)
    parser.add_argument("--max-interp-gap-frames", type=int, default=8)
    parser.add_argument("--max-mono-hold-frames", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    write_json(Path(args.output_json), report)
    write_summary(Path(args.output_txt), report)
    print(f"[AIR-EVIDENCE] wrote {args.output_json}")
    print(f"[AIR-EVIDENCE] wrote {args.output_txt}")


if __name__ == "__main__":
    main()
