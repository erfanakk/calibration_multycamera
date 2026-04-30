from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
FUSION_DIR = ROOT / "data" / "videos" / "ball_2d_map_fusion"
DEFAULT_FUSION_JSONL = FUSION_DIR / "ball_2d_map_fused.jsonl"
DEFAULT_CAM1_DETECTIONS = ROOT / "data" / "detections" / "detections" / "detections_cam1_cam1_full.pkl"
DEFAULT_CAM2_DETECTIONS = ROOT / "data" / "detections" / "detections" / "detections_cam2_cam2_full.pkl"
DEFAULT_OUT = FUSION_DIR / "per_camera_projection_stability_audit.json"


def parse_frames(value: str) -> List[int]:
    frames: List[int] = []
    for part in str(value).split(","):
        text = part.strip()
        if text:
            frames.append(int(text))
    return sorted(set(frames))


def parse_point(value: Any) -> Optional[Tuple[float, float]]:
    if value is None or not isinstance(value, (list, tuple)):
        return None
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def point_to_json(value: Optional[Tuple[float, float]]) -> Optional[List[float]]:
    if value is None:
        return None
    return [float(value[0]), float(value[1])]


def distance_px(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def load_rows(path: Path) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            try:
                frame_idx = int(row["frame_idx"])
            except Exception:
                continue
            rows[frame_idx] = row
    return rows


def load_detection_exists(path: Path) -> Dict[int, bool]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    detections = payload.get("detections", {}) if isinstance(payload, dict) else {}
    out: Dict[int, bool] = {}
    if isinstance(detections, dict):
        for key, value in detections.items():
            try:
                frame_idx = int(key)
            except Exception:
                continue
            out[frame_idx] = parse_point(value) is not None
    return out


def nearest_valid_step(
    rows: Dict[int, Dict[str, Any]],
    frame_idx: int,
    field_name: str,
    direction: int,
    max_offset: int,
) -> Optional[float]:
    current = parse_point(rows.get(frame_idx, {}).get(field_name))
    if current is None:
        return None
    for offset in range(1, int(max_offset) + 1):
        candidate_frame = frame_idx + int(direction) * offset
        candidate = parse_point(rows.get(candidate_frame, {}).get(field_name))
        if candidate is not None:
            return distance_px(candidate, current)
    return None


def instability_score(prev_step: Optional[float], next_step: Optional[float]) -> Optional[float]:
    values = [v for v in (prev_step, next_step) if v is not None]
    if not values:
        return None
    return float(max(values))


def classify_less_stable(
    cam1_prev: Optional[float],
    cam1_next: Optional[float],
    cam2_prev: Optional[float],
    cam2_next: Optional[float],
) -> str:
    score1 = instability_score(cam1_prev, cam1_next)
    score2 = instability_score(cam2_prev, cam2_next)
    if score1 is None and score2 is None:
        return "uncertain"
    if score1 is None:
        return "cam2" if score2 is not None and score2 > 80.0 else "uncertain"
    if score2 is None:
        return "cam1" if score1 > 80.0 else "uncertain"
    if score1 > 80.0 and score2 > 80.0:
        return "both"
    if score1 > max(80.0, score2 * 1.5):
        return "cam1"
    if score2 > max(80.0, score1 * 1.5):
        return "cam2"
    return "uncertain"


def summarize_context(rows: Dict[int, Dict[str, Any]], frames: Iterable[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for frame_idx in sorted(set(int(f) for f in frames)):
        row = rows.get(frame_idx, {})
        out.append(
            {
                "frame_idx": frame_idx,
                "cam1_court_px": row.get("cam1_court_px"),
                "cam2_court_px": row.get("cam2_court_px"),
                "agreement_m": row.get("agreement_m"),
                "source": row.get("source"),
                "reason": row.get("reason"),
            }
        )
    return out


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    frames = parse_frames(args.frames)
    context = max(0, int(args.context))
    rows = load_rows(Path(args.fusion_jsonl))
    cam1_exists = load_detection_exists(Path(args.cam1_detections))
    cam2_exists = load_detection_exists(Path(args.cam2_detections))

    frame_reports: List[Dict[str, Any]] = []
    for frame_idx in frames:
        row = rows.get(frame_idx, {})
        cam1_prev = nearest_valid_step(rows, frame_idx, "cam1_court_px", -1, context)
        cam1_next = nearest_valid_step(rows, frame_idx, "cam1_court_px", 1, context)
        cam2_prev = nearest_valid_step(rows, frame_idx, "cam2_court_px", -1, context)
        cam2_next = nearest_valid_step(rows, frame_idx, "cam2_court_px", 1, context)
        frame_reports.append(
            {
                "frame_idx": int(frame_idx),
                "cam1_detection_exists": bool(cam1_exists.get(frame_idx, False)),
                "cam2_detection_exists": bool(cam2_exists.get(frame_idx, False)),
                "cam1_court_px": point_to_json(parse_point(row.get("cam1_court_px"))),
                "cam2_court_px": point_to_json(parse_point(row.get("cam2_court_px"))),
                "agreement_m": row.get("agreement_m"),
                "cam1_step_prev_px": cam1_prev,
                "cam1_step_next_px": cam1_next,
                "cam2_step_prev_px": cam2_prev,
                "cam2_step_next_px": cam2_next,
                "which_projection_less_stable": classify_less_stable(cam1_prev, cam1_next, cam2_prev, cam2_next),
                "source": row.get("source"),
                "reason": row.get("reason"),
            }
        )

    expanded_frames = set()
    for frame_idx in frames:
        expanded_frames.update(range(frame_idx - context, frame_idx + context + 1))

    return {
        "diagnosis_only": True,
        "runtime_safe": True,
        "inputs": {
            "fusion_jsonl": str(Path(args.fusion_jsonl)),
            "cam1_detections": str(Path(args.cam1_detections)),
            "cam2_detections": str(Path(args.cam2_detections)),
            "frames": frames,
            "context": context,
        },
        "frames": frame_reports,
        "context_rows": summarize_context(rows, expanded_frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit per-camera court projection stability for selected frames.")
    parser.add_argument("--frames", default="151,152,153,154,163,164")
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument("--fusion-jsonl", default=str(DEFAULT_FUSION_JSONL))
    parser.add_argument("--cam1-detections", default=str(DEFAULT_CAM1_DETECTIONS))
    parser.add_argument("--cam2-detections", default=str(DEFAULT_CAM2_DETECTIONS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    report = build_report(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["frames"], indent=2))
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
