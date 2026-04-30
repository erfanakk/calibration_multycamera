"""
Advanced 2D ball map fusion for the Roman-Simone-style multi-camera repo.

Goal
----
Use the existing intrinsics/extrinsics/homography repo as a calibration lab and
produce a clean fused 2D court-map ball trajectory before integrating into the
production stage-2 pipeline.

Inputs expected from the existing repo:
- calibration pickle at PATH_CALIBRATION_MATRIX
- homography pickle at PATH_HOMOGRAPHY_MATRIX, including cam1->court(0) and cam2->court(0)
- ball detection PKLs produced by saveDetections.py or convert_txt_to_pkl.py

Outputs:
- ball_2d_map_fused.jsonl: per-frame fused 2D map ball state
- ball_2d_map_fused_report.json: quality, source, and shift diagnostics

Run example:
    python ball_2d_fusion_map.py --auto-shift --max-shift 40 --agreement-gate-m 2.0

Notes:
- This script intentionally works in 2D court/metric space first.
- It does not replace 3D triangulation. It gives a reliable 2D fusion reference
  that can later be adapted into post_processing/stage2_pipeline.py.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)

# Compatibility shim for pickled CameraInfo objects stored as module "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

try:
    from utils.config import (  # type: ignore
        PATH_COURT,
        PATH_DETECTIONS_04,
        PATH_DETECTIONS_WINDOW_04,
        PATH_HOMOGRAPHY_MATRIX,
        PATH_VIDEOS,
        VALID_CAMERA_NUMBERS,
    )
except Exception as exc:  # pragma: no cover - repository-specific import
    raise RuntimeError(
        "Could not import utils.config. Put this file inside the Roman-Simone-style "
        "repo next to saveTriangulations.py/viewBall2D3DVideo.py."
    ) from exc


COURT_X_RANGE_M = (0.0, 45.0)
COURT_Y_RANGE_M = (0.0, 25.5)


@dataclass
class CameraMapObs:
    camera: str
    frame_idx: int
    raw_xy: Optional[Tuple[float, float]]
    court_px: Optional[Tuple[float, float]]
    field_m: Optional[Tuple[float, float]]
    valid: bool
    reason: str


@dataclass
class FusedMapRow:
    frame_idx: int
    ball_field_m: Optional[Tuple[float, float]]
    ball_court_px: Optional[Tuple[float, float]]
    source: str
    confidence: float
    reason: str
    cam2_shift: int
    agreement_m: Optional[float]
    cam1_field_m: Optional[Tuple[float, float]]
    cam2_field_m: Optional[Tuple[float, float]]
    cam1_court_px: Optional[Tuple[float, float]]
    cam2_court_px: Optional[Tuple[float, float]]


def log(msg: str) -> None:
    print(f"[MAP-FUSION] {msg}")


def to_legacy_data_path(path_value: str) -> str:
    normalized = path_value.replace("\\", "/").replace("/src/data/", "/data/")
    return os.path.normpath(normalized)


def candidate_detection_dirs() -> List[str]:
    return [
        PATH_DETECTIONS_04,
        PATH_DETECTIONS_WINDOW_04,
        to_legacy_data_path(PATH_DETECTIONS_04),
        to_legacy_data_path(PATH_DETECTIONS_WINDOW_04),
    ]


def parse_point_2d(value: Any) -> Optional[Tuple[float, float]]:
    if value is None or not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def normalize_frame_dict(frame_dict: Any) -> Dict[int, Optional[Tuple[float, float]]]:
    out: Dict[int, Optional[Tuple[float, float]]] = {}
    if not isinstance(frame_dict, dict):
        return out
    for k, v in frame_dict.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        out[idx] = parse_point_2d(v)
    return out


def detection_file_matches_camera(file_path: str, camera_number: int) -> bool:
    try:
        with open(file_path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return False
    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        cam_num = payload.get("camera_number")
        if cam_num is None:
            return True
        try:
            return int(cam_num) == int(camera_number)
        except (TypeError, ValueError):
            return False
    if isinstance(payload, dict) and str(camera_number) in payload:
        return True
    return False


def find_latest_detection_file(camera_number: int) -> Optional[str]:
    pattern = f"detections_cam{camera_number}_*_full.pkl"
    candidates: List[str] = []
    for directory in candidate_detection_dirs():
        if not os.path.isdir(directory):
            continue
        candidates.extend(glob.glob(os.path.join(directory, pattern)))
        legacy = os.path.join(directory, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)
    if not candidates:
        return None
    for candidate in sorted(candidates, key=os.path.getmtime, reverse=True):
        if detection_file_matches_camera(candidate, camera_number):
            return candidate
    return None


def load_detection_map(camera_number: int, explicit_path: Optional[str] = None) -> Tuple[Dict[int, Optional[Tuple[float, float]]], str]:
    path = explicit_path or find_latest_detection_file(camera_number)
    if path is None:
        raise FileNotFoundError(f"No detection PKL found for camera {camera_number}.")
    with open(path, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        detections = normalize_frame_dict(payload["detections"])
    elif isinstance(payload, dict):
        merged: Dict[Any, Any] = {}
        cam_blob = payload.get(str(camera_number), {})
        if isinstance(cam_blob, dict):
            for maybe_action_dict in cam_blob.values():
                if isinstance(maybe_action_dict, dict):
                    merged.update(maybe_action_dict)
        detections = normalize_frame_dict(merged)
    else:
        detections = {}

    if not detections:
        raise RuntimeError(f"Detection file has no usable rows for camera {camera_number}: {path}")
    return detections, path


def load_homography_infos() -> List[Any]:
    candidates = [PATH_HOMOGRAPHY_MATRIX, to_legacy_data_path(PATH_HOMOGRAPHY_MATRIX)]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, list):
            return payload
    raise FileNotFoundError("No homography list found. Run homography.py first.")


def get_homography_matrix(homography_infos: Iterable[Any], camera_src: int, camera_dst: int = 0) -> Optional[np.ndarray]:
    for info in homography_infos:
        src = getattr(info, "camera_number_1", None)
        dst = getattr(info, "camera_number_2", None)
        try:
            src_i = int(src)
            dst_i = int(dst)
        except Exception:
            continue
        if src_i == int(camera_src) and dst_i == int(camera_dst):
            h = getattr(info, "homography", None)
            if h is not None:
                arr = np.asarray(h, dtype=np.float64)
                if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
                    return arr
    return None


def find_court_reference_image() -> Optional[str]:
    candidates = [
        os.path.join(os.path.dirname(PATH_VIDEOS), "frames", "cam_0.png"),
        os.path.join(os.path.dirname(PATH_VIDEOS), "frames", "0.png"),
        PATH_COURT,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def court_shape_from_image() -> Optional[Tuple[int, int]]:
    path = find_court_reference_image()
    if path is None:
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if h <= 1 or w <= 1:
        return None
    return h, w


def project_point_to_court_px(point_xy: Optional[Tuple[float, float]], homography: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    if point_xy is None or homography is None:
        return None
    try:
        pt = np.array([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, homography).reshape(-1, 2)[0]
        if np.all(np.isfinite(projected)):
            return float(projected[0]), float(projected[1])
    except Exception:
        return None
    return None


def court_px_to_metric(court_px: Optional[Tuple[float, float]], court_shape: Optional[Tuple[int, int]]) -> Optional[Tuple[float, float]]:
    if court_px is None or court_shape is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    if h <= 1 or w <= 1:
        return None
    px = float(np.clip(float(court_px[0]), 0.0, float(w - 1)))
    py = float(np.clip(float(court_px[1]), 0.0, float(h - 1)))
    x_norm = px / float(w - 1)
    y_norm = py / float(h - 1)
    x_m = COURT_X_RANGE_M[0] + x_norm * (COURT_X_RANGE_M[1] - COURT_X_RANGE_M[0])
    y_m = COURT_Y_RANGE_M[0] + y_norm * (COURT_Y_RANGE_M[1] - COURT_Y_RANGE_M[0])
    if not np.isfinite(x_m) or not np.isfinite(y_m):
        return None
    return float(x_m), float(y_m)


def metric_to_court_px(metric_xy: Optional[Tuple[float, float]], court_shape: Optional[Tuple[int, int]]) -> Optional[Tuple[float, float]]:
    if metric_xy is None or court_shape is None:
        return None
    h, w = int(court_shape[0]), int(court_shape[1])
    x, y = float(metric_xy[0]), float(metric_xy[1])
    xn = (x - COURT_X_RANGE_M[0]) / max(1e-9, COURT_X_RANGE_M[1] - COURT_X_RANGE_M[0])
    yn = (y - COURT_Y_RANGE_M[0]) / max(1e-9, COURT_Y_RANGE_M[1] - COURT_Y_RANGE_M[0])
    return float(np.clip(xn, 0.0, 1.0) * (w - 1)), float(np.clip(yn, 0.0, 1.0) * (h - 1))


def in_metric_bounds(metric_xy: Optional[Tuple[float, float]], margin_m: float) -> bool:
    if metric_xy is None:
        return False
    x, y = float(metric_xy[0]), float(metric_xy[1])
    return (
        COURT_X_RANGE_M[0] - margin_m <= x <= COURT_X_RANGE_M[1] + margin_m
        and COURT_Y_RANGE_M[0] - margin_m <= y <= COURT_Y_RANGE_M[1] + margin_m
    )


def build_obs(camera: str, frame_idx: int, raw_xy: Optional[Tuple[float, float]], homography: Optional[np.ndarray], court_shape: Optional[Tuple[int, int]], margin_m: float) -> CameraMapObs:
    if raw_xy is None:
        return CameraMapObs(camera, frame_idx, None, None, None, False, "missing_detection")
    court_px = project_point_to_court_px(raw_xy, homography)
    if court_px is None:
        return CameraMapObs(camera, frame_idx, raw_xy, None, None, False, "homography_projection_failed")
    field_m = court_px_to_metric(court_px, court_shape)
    if field_m is None:
        return CameraMapObs(camera, frame_idx, raw_xy, court_px, None, False, "court_metric_conversion_failed")
    if not in_metric_bounds(field_m, margin_m):
        return CameraMapObs(camera, frame_idx, raw_xy, court_px, field_m, False, "outside_metric_bounds")
    return CameraMapObs(camera, frame_idx, raw_xy, court_px, field_m, True, "ok")


def distance_m(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def estimate_cam2_shift_by_map_agreement(
    cam1_map: Dict[int, Optional[Tuple[float, float]]],
    cam2_map: Dict[int, Optional[Tuple[float, float]]],
    h1: np.ndarray,
    h2: np.ndarray,
    court_shape: Tuple[int, int],
    *,
    max_shift: int,
    min_pairs: int,
    agreement_gate_m: float,
    bounds_margin_m: float,
) -> Tuple[int, List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    frames1 = [f for f, p in cam1_map.items() if p is not None]
    frames2 = {f for f, p in cam2_map.items() if p is not None}
    best_shift = 0
    best_score: Tuple[int, float, int, int] = (-1, float("-inf"), -1, 0)
    for shift in range(-int(max_shift), int(max_shift) + 1):
        common = [f for f in frames1 if (f - shift) in frames2]
        if len(common) < int(min_pairs):
            records.append({"shift": shift, "pairs": len(common), "inliers": 0, "median_agreement_m": None})
            continue
        distances: List[float] = []
        for f in common:
            o1 = build_obs("cam1", f, cam1_map.get(f), h1, court_shape, bounds_margin_m)
            o2 = build_obs("cam2", f - shift, cam2_map.get(f - shift), h2, court_shape, bounds_margin_m)
            if not o1.valid or not o2.valid:
                continue
            d = distance_m(o1.field_m, o2.field_m)
            if d is not None and np.isfinite(d):
                distances.append(float(d))
        if not distances:
            records.append({"shift": shift, "pairs": len(common), "inliers": 0, "median_agreement_m": None})
            continue
        inliers = sum(1 for d in distances if d <= float(agreement_gate_m))
        med = float(np.median(np.asarray(distances, dtype=np.float64)))
        # Maximize inliers, then minimize median distance, then prefer more overlap and smaller absolute shift.
        score = (int(inliers), -float(med), int(len(common)), -abs(int(shift)))
        records.append({"shift": shift, "pairs": len(common), "inliers": int(inliers), "median_agreement_m": med})
        if score > best_score:
            best_score = score
            best_shift = int(shift)
    return best_shift, records


def blend_points(a: Tuple[float, float], b: Tuple[float, float], wa: float = 0.5) -> Tuple[float, float]:
    w = float(np.clip(wa, 0.0, 1.0))
    return float(w * a[0] + (1.0 - w) * b[0]), float(w * a[1] + (1.0 - w) * b[1])


def clamp_step(prev: Optional[Tuple[float, float]], cur: Tuple[float, float], max_step_m: float) -> Tuple[Tuple[float, float], bool]:
    if prev is None or max_step_m <= 0.0:
        return cur, False
    dx = float(cur[0]) - float(prev[0])
    dy = float(cur[1]) - float(prev[1])
    d = float(math.hypot(dx, dy))
    if d <= float(max_step_m) or d <= 1e-9:
        return cur, False
    scale = float(max_step_m) / d
    return (float(prev[0]) + dx * scale, float(prev[1]) + dy * scale), True


def fuse_maps(
    cam1_map: Dict[int, Optional[Tuple[float, float]]],
    cam2_map: Dict[int, Optional[Tuple[float, float]]],
    h1: np.ndarray,
    h2: np.ndarray,
    court_shape: Tuple[int, int],
    *,
    cam2_shift: int,
    agreement_gate_m: float,
    bounds_margin_m: float,
    max_step_m: float,
    smooth_alpha: float,
    preferred_single_camera: str,
) -> Tuple[List[FusedMapRow], Dict[str, Any]]:
    frames = sorted(set(cam1_map.keys()) | {f + int(cam2_shift) for f in cam2_map.keys()})
    rows: List[FusedMapRow] = []
    stats: Counter[str] = Counter()
    prev: Optional[Tuple[float, float]] = None

    for frame in frames:
        o1 = build_obs("cam1", frame, cam1_map.get(frame), h1, court_shape, bounds_margin_m)
        cam2_native_frame = frame - int(cam2_shift)
        o2 = build_obs("cam2", cam2_native_frame, cam2_map.get(cam2_native_frame), h2, court_shape, bounds_margin_m)
        agreement = distance_m(o1.field_m if o1.valid else None, o2.field_m if o2.valid else None)

        fused: Optional[Tuple[float, float]] = None
        source = "missing"
        confidence = 0.0
        reason = "no_valid_observation"

        if o1.valid and o2.valid:
            if agreement is not None and agreement <= float(agreement_gate_m):
                fused = blend_points(o1.field_m, o2.field_m, 0.5)  # type: ignore[arg-type]
                source = "map_blend_cam1_cam2"
                confidence = float(max(0.0, 1.0 - agreement / max(1e-6, agreement_gate_m)))
                reason = "both_cameras_agree"
            else:
                # Disagreement: pick the observation that is temporally closest to previous fused state.
                if prev is not None:
                    d1 = distance_m(prev, o1.field_m)
                    d2 = distance_m(prev, o2.field_m)
                    if d1 is not None and d2 is not None and d1 <= d2:
                        fused = o1.field_m
                        source = "map_single_cam1_disagreement_temporal"
                    else:
                        fused = o2.field_m
                        source = "map_single_cam2_disagreement_temporal"
                    confidence = 0.35
                    reason = f"camera_disagreement_{agreement:.3f}m" if agreement is not None else "camera_disagreement"
                else:
                    use_cam1 = str(preferred_single_camera).lower() != "cam2"
                    fused = o1.field_m if use_cam1 else o2.field_m
                    source = "map_single_cam1_disagreement_preferred" if use_cam1 else "map_single_cam2_disagreement_preferred"
                    confidence = 0.30
                    reason = f"camera_disagreement_{agreement:.3f}m" if agreement is not None else "camera_disagreement"
        elif o1.valid:
            fused = o1.field_m
            source = "map_single_cam1"
            confidence = 0.55
            reason = "only_cam1_valid"
        elif o2.valid:
            fused = o2.field_m
            source = "map_single_cam2"
            confidence = 0.55
            reason = "only_cam2_valid"

        if fused is not None:
            stepped, clamped = clamp_step(prev, fused, max_step_m=max_step_m)
            if clamped:
                stats["step_clamped"] += 1
                reason = reason + "|step_clamped"
            if prev is not None and 0.0 < smooth_alpha < 1.0:
                a = float(np.clip(smooth_alpha, 0.0, 1.0))
                stepped = (float(prev[0] * (1.0 - a) + stepped[0] * a), float(prev[1] * (1.0 - a) + stepped[1] * a))
            fused = stepped
            prev = fused

        court_px = metric_to_court_px(fused, court_shape)
        stats[source] += 1
        rows.append(
            FusedMapRow(
                frame_idx=int(frame),
                ball_field_m=fused,
                ball_court_px=court_px,
                source=source,
                confidence=float(confidence),
                reason=reason,
                cam2_shift=int(cam2_shift),
                agreement_m=agreement,
                cam1_field_m=o1.field_m if o1.valid else None,
                cam2_field_m=o2.field_m if o2.valid else None,
                cam1_court_px=o1.court_px if o1.valid else None,
                cam2_court_px=o2.court_px if o2.valid else None,
            )
        )

    report = {
        "frames": int(len(rows)),
        "cam2_shift": int(cam2_shift),
        "source_counts": dict(stats),
        "valid_fused_frames": int(sum(1 for r in rows if r.ball_field_m is not None)),
        "agreement_gate_m": float(agreement_gate_m),
        "max_step_m": float(max_step_m),
        "smooth_alpha": float(smooth_alpha),
    }
    agreements = [float(r.agreement_m) for r in rows if r.agreement_m is not None and np.isfinite(r.agreement_m)]
    if agreements:
        arr = np.asarray(agreements, dtype=np.float64)
        report["agreement_median_m"] = float(np.median(arr))
        report["agreement_p90_m"] = float(np.percentile(arr, 90))
        report["agreement_mean_m"] = float(np.mean(arr))
    return rows, report


def write_jsonl(path: Path, rows: List[FusedMapRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            payload = asdict(row)
            f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Advanced 2D court-map fusion for two-camera ball detections.")
    parser.add_argument("--cam1-detections", default="", help="Optional explicit cam1 detection PKL path.")
    parser.add_argument("--cam2-detections", default="", help="Optional explicit cam2 detection PKL path.")
    parser.add_argument("--out-dir", default="", help="Output directory. Default: PATH_VIDEOS/ball_2d_map_fusion")
    parser.add_argument("--auto-shift", action="store_true",default=True, help="Estimate cam2 frame shift using 2D court-map agreement.")
    parser.add_argument("--manual-shift-cam2", type=int, default=0, help="cam2 frame shift if --auto-shift is not used.")
    parser.add_argument("--max-shift", type=int, default=40, help="Max absolute shift tested by --auto-shift.")
    parser.add_argument("--min-shift-pairs", type=int, default=12, help="Minimum matched pairs needed when estimating shift.")
    parser.add_argument("--agreement-gate-m", type=float, default=2.0, help="Max cam1/cam2 court-map disagreement for blend.")
    parser.add_argument("--bounds-margin-m", type=float, default=1.0, help="Allowed margin outside metric court bounds.")
    parser.add_argument("--max-step-m", type=float, default=4.0, help="Per-frame fused 2D step clamp in meters. Use <=0 to disable.")
    parser.add_argument("--smooth-alpha", type=float, default=0.65, help="EMA alpha for fused map output. Use 1.0 for no smoothing.")
    parser.add_argument("--preferred-single-camera", default="cam1", choices=["cam1", "cam2"], help="Tie-breaker when both cameras disagree and no prior exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir or os.path.join(PATH_VIDEOS, "ball_2d_map_fusion"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cam1_map, cam1_path = load_detection_map(1, args.cam1_detections or None)
    cam2_map, cam2_path = load_detection_map(2, args.cam2_detections or None)
    log(f"cam1 detections: {cam1_path} | frames={len(cam1_map)} | valid={sum(1 for p in cam1_map.values() if p is not None)}")
    log(f"cam2 detections: {cam2_path} | frames={len(cam2_map)} | valid={sum(1 for p in cam2_map.values() if p is not None)}")

    court_shape = court_shape_from_image()
    if court_shape is None:
        raise FileNotFoundError("Court image not found or unreadable. Check PATH_COURT.")
    log(f"court shape: {court_shape[1]}x{court_shape[0]}")

    homography_infos = load_homography_infos()
    h1 = get_homography_matrix(homography_infos, 1, 0)
    h2 = get_homography_matrix(homography_infos, 2, 0)
    if h1 is None or h2 is None:
        raise RuntimeError("Missing cam1->court or cam2->court homography. Run homography.py first.")

    if args.auto_shift:
        cam2_shift, shift_records = estimate_cam2_shift_by_map_agreement(
            cam1_map,
            cam2_map,
            h1,
            h2,
            court_shape,
            max_shift=args.max_shift,
            min_pairs=args.min_shift_pairs,
            agreement_gate_m=args.agreement_gate_m,
            bounds_margin_m=args.bounds_margin_m,
        )
    else:
        cam2_shift = int(args.manual_shift_cam2)
        shift_records = []
    log(f"selected cam2 shift: {cam2_shift}")

    rows, report = fuse_maps(
        cam1_map,
        cam2_map,
        h1,
        h2,
        court_shape,
        cam2_shift=cam2_shift,
        agreement_gate_m=args.agreement_gate_m,
        bounds_margin_m=args.bounds_margin_m,
        max_step_m=args.max_step_m,
        smooth_alpha=args.smooth_alpha,
        preferred_single_camera=args.preferred_single_camera,
    )
    report.update(
        {
            "cam1_detection_file": cam1_path,
            "cam2_detection_file": cam2_path,
            "shift_candidates": shift_records,
            "court_shape_hw": [int(court_shape[0]), int(court_shape[1])],
        }
    )

    out_jsonl = out_dir / "ball_2d_map_fused.jsonl"
    out_report = out_dir / "ball_2d_map_fused_report.json"
    write_jsonl(out_jsonl, rows)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote fused map rows: {out_jsonl}")
    log(f"wrote report: {out_report}")
    log(f"source counts: {report.get('source_counts')}")


if __name__ == "__main__":
    main()
