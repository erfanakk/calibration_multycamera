from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_FRAMES = [72, 136, 139, 150, 151, 152, 153, 154, 163, 164, 173, 799, 889, 901]
DEFAULT_FUSION_JSONL = ROOT / "data" / "videos" / "ball_2d_map_fusion" / "ball_2d_map_fused.jsonl"
DEFAULT_FUSION_REPORT = ROOT / "data" / "videos" / "ball_2d_map_fusion" / "ball_2d_map_fused_report.json"
DEFAULT_DIAGNOSIS_REPORT = ROOT / "data" / "videos" / "ball_2d_map_fusion" / "fusion_diagnosis_report.json"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "videos" / "ball_2d_map_fusion" / "bad_frame_review"
FUSION_FILE = SCRIPT_DIR / "ball_2d_fusion_map.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fusion = load_module(FUSION_FILE, "review_fusion_helpers")

from utils.config import PATH_CALIBRATION_MATRIX, PATH_VIDEOS  # noqa: E402
from utils.utils import load_pickle, take_info_camera  # noqa: E402


def log(msg: str) -> None:
    print(f"[BAD-FRAME-REVIEW] {msg}")


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def load_fusion_rows(path: Path) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                rows[int(row.get("frame_idx"))] = row
            except Exception:
                continue
    return rows


def parse_frames(raw: str) -> List[int]:
    if not raw.strip():
        return list(DEFAULT_FRAMES)
    out: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    return sorted(set(out))


def point(value: Any) -> Optional[Tuple[float, float]]:
    p = fusion.parse_point_2d(value)
    if p is None:
        return None
    arr = np.asarray(p, dtype=float)
    if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
        return None
    return float(arr[0]), float(arr[1])


def json_point(row: Optional[Dict[str, Any]], key: str) -> Optional[Tuple[float, float]]:
    if not isinstance(row, dict):
        return None
    return point(row.get(key))


def dist(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def serial_point(p: Optional[Tuple[float, float]]) -> Optional[List[float]]:
    if p is None:
        return None
    return [float(p[0]), float(p[1])]


def camera_from_source(source: Optional[str]) -> str:
    s = str(source or "")
    has1 = "cam1" in s
    has2 = "cam2" in s
    if has1 and not has2:
        return "cam1"
    if has2 and not has1:
        return "cam2"
    if has1 and has2:
        return "both"
    return "none"


def source_switch(a: Optional[str], b: Optional[str]) -> bool:
    ca = camera_from_source(a)
    cb = camera_from_source(b)
    return ca in {"cam1", "cam2"} and cb in {"cam1", "cam2"} and ca != cb


def find_prev_next_valid(rows: Dict[int, Dict[str, Any]], frame_idx: int) -> Tuple[Optional[int], Optional[int]]:
    frames = sorted(rows)
    prev = None
    nxt = None
    for f in frames:
        if f < frame_idx and json_point(rows.get(f), "ball_court_px") is not None:
            prev = f
        if f > frame_idx and json_point(rows.get(f), "ball_court_px") is not None:
            nxt = f
            break
    return prev, nxt


def temporal_info(rows: Dict[int, Dict[str, Any]], frame_idx: int) -> Dict[str, Any]:
    row = rows.get(frame_idx, {})
    cur = json_point(row, "ball_court_px")
    prev_f, next_f = find_prev_next_valid(rows, frame_idx)
    prev_row = rows.get(prev_f, {}) if prev_f is not None else {}
    next_row = rows.get(next_f, {}) if next_f is not None else {}
    prev_pt = json_point(prev_row, "ball_court_px")
    next_pt = json_point(next_row, "ball_court_px")
    prev_src = str(prev_row.get("source", "")) if prev_row else ""
    next_src = str(next_row.get("source", "")) if next_row else ""
    cur_src = str(row.get("source", "")) if row else ""
    return {
        "prev_valid_frame": prev_f,
        "next_valid_frame": next_f,
        "prev_source": prev_src,
        "next_source": next_src,
        "step_from_prev_px": dist(prev_pt, cur) if cur is not None else None,
        "step_to_next_px": dist(cur, next_pt) if cur is not None else None,
        "source_transition_from_prev": f"{prev_src}->{cur_src}" if prev_src or cur_src else "",
        "source_transition_to_next": f"{cur_src}->{next_src}" if cur_src or next_src else "",
    }


def classify(row: Optional[Dict[str, Any]], det1: Optional[Tuple[float, float]], det2: Optional[Tuple[float, float]], temp: Dict[str, Any]) -> Dict[str, Any]:
    source = str(row.get("source", "missing")) if isinstance(row, dict) else "missing"
    reason = str(row.get("reason", "no_row")) if isinstance(row, dict) else "no_row"
    ball = json_point(row, "ball_court_px")
    c1 = json_point(row, "cam1_court_px")
    c2 = json_point(row, "cam2_court_px")
    agreement = row.get("agreement_m") if isinstance(row, dict) else None
    step_prev = temp.get("step_from_prev_px")
    step_next = temp.get("step_to_next_px")
    evidence: List[str] = []
    label = "uncertain"
    needs_manual = True

    if det1 is None and det2 is None:
        evidence.append("cam1 and cam2 detections are both missing")
        label = "actual_missing_detection"
        needs_manual = False
    if source == "missing" or (ball is None and c1 is None and c2 is None):
        evidence.append("fusion source is missing or no court candidate exists")
        label = "actual_missing_detection"
        needs_manual = False
    if ball is None and (c1 is not None or c2 is not None or det1 is not None or det2 is not None):
        evidence.append("ball_court_px is null while nearby/viewer path would require fallback")
        label = "fallback-mixing discontinuity"
        needs_manual = True
    if ball is None and source == "missing" and (temp.get("prev_valid_frame") is not None or temp.get("next_valid_frame") is not None):
        evidence.append("missing fusion row is adjacent to valid fused frames")
        label = "fallback-mixing discontinuity"
        needs_manual = True
    if (source_switch(temp.get("prev_source"), source) or source_switch(source, temp.get("next_source"))) and ((step_prev or 0.0) > 80.0 or (step_next or 0.0) > 80.0):
        evidence.append("large step coincides with cam1/cam2 source transition")
        label = "source-switch discontinuity"
        needs_manual = True
    if det1 is not None and det2 is not None and c1 is not None and c2 is not None and isinstance(agreement, (int, float)) and float(agreement) > 5.0 and ("disagreement" in source or "disagreement" in reason):
        evidence.append(f"both detections/projected candidates exist but agreement_m={float(agreement):.3f} > 5m")
        label = "wrong homography/calibration projection"
        needs_manual = True
    if det1 is not None and det2 is not None and c1 is not None and c2 is not None and isinstance(agreement, (int, float)) and float(agreement) > 5.0:
        evidence.append("could also be airborne/parallax because ground-plane projection is being applied to the ball centroid")
        if label == "uncertain":
            label = "uncertain_airborne_or_homography"
        needs_manual = True
    if not evidence:
        evidence.append("mixed or insufficient evidence from available metadata")
    return {"auto_label": label, "evidence": evidence, "needs_manual_review": bool(needs_manual)}


def resolve_video(camera_number: int, det_path: Optional[str] = None) -> Optional[str]:
    payload: Dict[str, Any] = {}
    if det_path and os.path.exists(det_path):
        try:
            import pickle
            with open(det_path, "rb") as f:
                p = pickle.load(f)
            if isinstance(p, dict):
                payload = p
        except Exception:
            payload = {}
    video_path = payload.get("video_path", "")
    if isinstance(video_path, str) and os.path.exists(video_path):
        return video_path
    names = [f"cam_{camera_number}.mp4", f"cam{camera_number}.mp4", f"out{camera_number}.mp4", f"{camera_number}.mp4"]
    dirs = [
        PATH_VIDEOS,
        os.path.dirname(PATH_VIDEOS),
        str(ROOT / "data" / "videos"),
        str(ROOT / "data" / "videos" / "video"),
        str(ROOT / "data" / "videos" / "calibration"),
    ]
    for directory in dirs:
        for name in names:
            p = os.path.join(directory, name)
            if os.path.exists(p):
                return p
    return None


def load_camera_calibration_info(camera_number: int) -> Any:
    try:
        infos = load_pickle(PATH_CALIBRATION_MATRIX)
        info, _ = take_info_camera(camera_number, infos)
        return info
    except Exception:
        return None


def triangulation_point_to_video_pixel(point_xy: Optional[Tuple[float, float]], camera_info: Any) -> Optional[Tuple[float, float]]:
    if point_xy is None:
        return None
    if camera_info is None:
        return float(point_xy[0]), float(point_xy[1])
    try:
        u, v = float(point_xy[0]), float(point_xy[1])
        k_new = np.asarray(camera_info.newcameramtx, dtype=np.float64)
        k = np.asarray(camera_info.mtx, dtype=np.float64)
        dist_coeff = np.asarray(camera_info.dist, dtype=np.float64)
        if k_new.shape != (3, 3) or k.shape != (3, 3):
            return u, v
        x_n = (u - k_new[0, 2]) / k_new[0, 0]
        y_n = (v - k_new[1, 2]) / k_new[1, 1]
        point_camera = np.array([[x_n, y_n, 1.0]], dtype=np.float32)
        projected, _ = cv2.projectPoints(
            point_camera,
            np.zeros((3, 1), dtype=np.float32),
            np.zeros((3, 1), dtype=np.float32),
            k,
            dist_coeff,
        )
        px, py = projected.reshape(-1, 2)[0]
        if np.isfinite(px) and np.isfinite(py):
            return float(px), float(py)
    except Exception:
        pass
    return float(point_xy[0]), float(point_xy[1])


def read_frame(cap: Optional[cv2.VideoCapture], frame_idx: int, fallback_shape=(720, 1280, 3)) -> np.ndarray:
    if cap is None or not cap.isOpened():
        return np.zeros(fallback_shape, dtype=np.uint8)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    return frame


def load_video_frame_cache(video_path: Optional[str], frame_indices: List[int]) -> Dict[int, np.ndarray]:
    if not video_path or not os.path.exists(video_path) or not frame_indices:
        return {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return {}
    wanted = sorted(set(int(f) for f in frame_indices if int(f) >= 0))
    out: Dict[int, np.ndarray] = {}
    try:
        for f in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(f))
            ok, frame = cap.read()
            if ok and frame is not None:
                out[int(f)] = frame
    finally:
        cap.release()
    return out


def cached_frame(cache: Dict[int, np.ndarray], frame_idx: int, fallback_shape=(720, 1280, 3)) -> np.ndarray:
    frame = cache.get(int(frame_idx))
    if frame is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    return frame.copy()


def resize_fit(img: np.ndarray, size: Tuple[int, int], bg=(18, 18, 18)) -> np.ndarray:
    tw, th = int(size[0]), int(size[1])
    canvas = np.full((th, tw, 3), bg, dtype=np.uint8)
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(tw / float(w), th / float(h))
    rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    ox, oy = (tw - rw) // 2, (th - rh) // 2
    canvas[oy:oy + rh, ox:ox + rw] = resized
    return canvas


def draw_text(img: np.ndarray, lines: List[str], x: int, y: int, scale=0.52, color=(240, 240, 240), line_h=20) -> None:
    for i, line in enumerate(lines):
        cv2.putText(img, str(line), (x, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_marker(img: np.ndarray, pt: Optional[Tuple[float, float]], label: str, color: Tuple[int, int, int]) -> None:
    if pt is None:
        return
    h, w = img.shape[:2]
    x, y = int(round(pt[0])), int(round(pt[1]))
    if 0 <= x < w and 0 <= y < h:
        cv2.circle(img, (x, y), 7, color, -1)
        cv2.circle(img, (x, y), 10, (0, 0, 0), 1)
        cv2.putText(img, label, (x + 9, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def draw_panel_title(img: np.ndarray, title: str) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, 30), (20, 20, 20), -1)
    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)


def draw_court(court_base: np.ndarray, rows: Dict[int, Dict[str, Any]], frame_idx: int, window_start: int, window_end: int) -> np.ndarray:
    court = court_base.copy()
    h, w = court.shape[:2]
    fused_pts = []
    c1_pts = []
    c2_pts = []
    for f in range(window_start, window_end + 1):
        row = rows.get(f)
        for target, key in ((fused_pts, "ball_court_px"), (c1_pts, "cam1_court_px"), (c2_pts, "cam2_court_px")):
            p = json_point(row, key)
            if p is not None:
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= x < w and 0 <= y < h:
                    target.append((x, y))
    for pts, color, thick in ((c1_pts, (60, 220, 60), 2), (c2_pts, (60, 130, 255), 2), (fused_pts, (0, 255, 255), 3)):
        if len(pts) >= 2:
            cv2.polylines(court, [np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
    row = rows.get(frame_idx)
    draw_marker(court, json_point(row, "cam1_court_px"), "c1", (60, 220, 60))
    draw_marker(court, json_point(row, "cam2_court_px"), "c2", (60, 130, 255))
    draw_marker(court, json_point(row, "ball_court_px"), "fused", (0, 255, 255))
    draw_panel_title(court, f"Court map frame {frame_idx} | window {window_start}-{window_end}")
    return court


def compose_sheet(frame_idx: int, row: Dict[str, Any], temp: Dict[str, Any], cls: Dict[str, Any], det1: Optional[Tuple[float, float]], det2: Optional[Tuple[float, float]], frame1: np.ndarray, frame2: np.ndarray, court: np.ndarray) -> np.ndarray:
    panel_w, panel_h = 640, 360
    court_panel = resize_fit(court, (640, 360), bg=(24, 24, 24))
    p1 = resize_fit(frame1, (panel_w, panel_h))
    p2 = resize_fit(frame2, (panel_w, panel_h))
    draw_panel_title(p1, "Camera 1")
    draw_panel_title(p2, "Camera 2")
    draw_marker(p1, det1, "ball", (0, 255, 255))
    draw_marker(p2, det2, "ball", (0, 255, 255))
    text = np.full((360, 640, 3), (28, 28, 28), dtype=np.uint8)
    agreement = row.get("agreement_m")
    agreement_txt = f"{float(agreement):.3f}" if isinstance(agreement, (int, float)) else "None"
    lines = [
        f"frame_idx: {frame_idx}",
        f"auto_label: {cls['auto_label']}",
        f"source: {row.get('source', 'missing')}",
        f"reason: {row.get('reason', 'no_row')}",
        f"confidence: {float(row.get('confidence', 0.0) or 0.0):.2f}",
        f"agreement_m: {agreement_txt}",
        f"cam2_shift: {row.get('cam2_shift', 0)}",
        f"ball_court_px: {json_point(row, 'ball_court_px')}",
        f"cam1_court_px: {json_point(row, 'cam1_court_px')}",
        f"cam2_court_px: {json_point(row, 'cam2_court_px')}",
        f"prev source: {temp.get('prev_source', '')}",
        f"next source: {temp.get('next_source', '')}",
        f"prev step_px: {temp.get('step_from_prev_px')}",
        f"next step_px: {temp.get('step_to_next_px')}",
    ]
    draw_text(text, lines, 12, 24, scale=0.48, line_h=21)
    y = 320
    for ev in cls.get("evidence", [])[:2]:
        cv2.putText(text, str(ev)[:90], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)
        y += 18
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[0:360, 0:640] = p1
    canvas[0:360, 640:1280] = p2
    canvas[360:720, 0:640] = court_panel
    canvas[360:720, 640:1280] = text
    return canvas


def make_sheet(frame_idx: int, row: Dict[str, Any], temp: Dict[str, Any], cls: Dict[str, Any], det1: Optional[Tuple[float, float]], det2: Optional[Tuple[float, float]], frame1: np.ndarray, frame2: np.ndarray, court: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), compose_sheet(frame_idx, row, temp, cls, det1, det2, frame1, frame2, court))


def make_window_video(anchor: int, rows: Dict[int, Dict[str, Any]], det1_map: Dict[int, Any], det2_map: Dict[int, Any], cam1_info: Any, cam2_info: Any, frame_cache1: Dict[int, np.ndarray], frame_cache2: Dict[int, np.ndarray], court_base: np.ndarray, start: int, end: int, fps: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (1280, 720))
    if not writer.isOpened():
        log(f"warning: could not open writer for {out_path}")
        return
    try:
        for f in range(start, end + 1):
            row = rows.get(f, {"frame_idx": f, "source": "missing", "reason": "no_row", "confidence": 0.0})
            temp = temporal_info(rows, f)
            d1_raw = point(det1_map.get(f))
            d2_raw = point(det2_map.get(f))
            d1 = triangulation_point_to_video_pixel(d1_raw, cam1_info) if d1_raw is not None else None
            d2 = triangulation_point_to_video_pixel(d2_raw, cam2_info) if d2_raw is not None else None
            cls = classify(row, d1_raw, d2_raw, temp)
            frame1 = cached_frame(frame_cache1, f)
            frame2 = cached_frame(frame_cache2, f)
            court = draw_court(court_base, rows, f, max(start, f - 5), min(end, f + 5))
            img = compose_sheet(f, row, temp, cls, d1, d2, frame1, frame2, court)
            cv2.putText(img, f"ANCHOR {anchor}", (1050, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
            writer.write(img)
    finally:
        writer.release()


def review_record(frame_idx: int, window: int, rows: Dict[int, Dict[str, Any]], det1_map: Dict[int, Any], det2_map: Dict[int, Any], sheet: Path, video: Path) -> Dict[str, Any]:
    row = rows.get(frame_idx, {"frame_idx": frame_idx, "source": "missing", "reason": "no_row", "confidence": 0.0})
    temp = temporal_info(rows, frame_idx)
    d1 = point(det1_map.get(frame_idx))
    d2 = point(det2_map.get(frame_idx))
    cls = classify(row, d1, d2, temp)
    return {
        "frame_idx": int(frame_idx),
        "window": [int(frame_idx - window), int(frame_idx + window)],
        "fusion": {
            "source": str(row.get("source", "missing")),
            "reason": str(row.get("reason", "no_row")),
            "confidence": float(row.get("confidence", 0.0) or 0.0),
            "agreement_m": row.get("agreement_m"),
            "ball_court_px": serial_point(json_point(row, "ball_court_px")),
            "cam1_court_px": serial_point(json_point(row, "cam1_court_px")),
            "cam2_court_px": serial_point(json_point(row, "cam2_court_px")),
            "ball_field_m": row.get("ball_field_m"),
            "cam2_shift": int(row.get("cam2_shift", 0) or 0),
        },
        "detections": {
            "cam1_detection_exists": d1 is not None,
            "cam2_detection_exists": d2 is not None,
            "cam1_detection_xy": serial_point(d1),
            "cam2_detection_xy": serial_point(d2),
        },
        "temporal": temp,
        "visual_artifacts": {"sheet": str(sheet), "window_video": str(video)},
        "classification": cls,
    }


def priority_score(rec: Dict[str, Any]) -> float:
    score = 0.0
    f = rec["frame_idx"]
    fusion_part = rec["fusion"]
    temp = rec["temporal"]
    agreement = fusion_part.get("agreement_m")
    if isinstance(agreement, (int, float)) and float(agreement) > 5.0:
        score += 40.0 + min(30.0, float(agreement))
    for key in ("step_from_prev_px", "step_to_next_px"):
        v = temp.get(key)
        if isinstance(v, (int, float)) and float(v) > 80.0:
            score += 25.0
    source = str(fusion_part.get("source", ""))
    if "disagreement" in source:
        score += 20.0
    if source_switch(temp.get("prev_source"), source) or source_switch(source, temp.get("next_source")):
        score += 18.0
    if fusion_part.get("ball_court_px") is None and (rec["detections"].get("cam1_detection_exists") or rec["detections"].get("cam2_detection_exists")):
        score += 22.0
    if f in {151, 152, 153, 154}:
        score += 35.0
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="Create diagnosis-only visual review artifacts for bad 2D court-map fusion frames.")
    parser.add_argument("--fusion-jsonl", default=str(DEFAULT_FUSION_JSONL))
    parser.add_argument("--fusion-report", default=str(DEFAULT_FUSION_REPORT))
    parser.add_argument("--diagnosis-report", default=str(DEFAULT_DIAGNOSIS_REPORT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--frames", default=",".join(str(f) for f in DEFAULT_FRAMES))
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--fps", type=float, default=5.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fusion_jsonl = Path(args.fusion_jsonl)
    fusion_report_path = Path(args.fusion_report)
    diagnosis_report_path = Path(args.diagnosis_report)
    anchors = parse_frames(args.frames)
    window = max(0, int(args.window))

    rows = load_fusion_rows(fusion_jsonl)
    fusion_report = load_json(fusion_report_path)
    diagnosis_report = load_json(diagnosis_report_path)
    try:
        det1_map, det1_path = fusion.load_detection_map(1, None)
    except Exception:
        det1_map, det1_path = {}, ""
    try:
        det2_map, det2_path = fusion.load_detection_map(2, None)
    except Exception:
        det2_map, det2_path = {}, ""
    try:
        cam1_info = load_camera_calibration_info(1)
    except Exception:
        cam1_info = None
    try:
        cam2_info = load_camera_calibration_info(2)
    except Exception:
        cam2_info = None

    cam1_video = resolve_video(1, det1_path)
    cam2_video = resolve_video(2, det2_path)
    needed_frames = sorted(set(f for a in anchors for f in range(max(0, a - window), a + window + 1)))
    frame_cache1 = load_video_frame_cache(cam1_video, needed_frames)
    frame_cache2 = load_video_frame_cache(cam2_video, needed_frames)

    court_path = fusion.find_court_reference_image()
    court_base = cv2.imread(court_path) if court_path else None
    if court_base is None:
        court_base = np.full((1012, 1840, 3), 38, dtype=np.uint8)

    reviewed = []
    for anchor in anchors:
        start = max(0, anchor - window)
        end = anchor + window
        sheet = output_dir / f"frame_{anchor:06d}_sheet.jpg"
        video = output_dir / f"frame_{anchor:06d}_window.mp4"
        row = rows.get(anchor, {"frame_idx": anchor, "source": "missing", "reason": "no_row", "confidence": 0.0})
        temp = temporal_info(rows, anchor)
        d1_raw = point(det1_map.get(anchor))
        d2_raw = point(det2_map.get(anchor))
        d1 = triangulation_point_to_video_pixel(d1_raw, cam1_info) if d1_raw is not None else None
        d2 = triangulation_point_to_video_pixel(d2_raw, cam2_info) if d2_raw is not None else None
        cls = classify(row, d1_raw, d2_raw, temp)
        frame1 = cached_frame(frame_cache1, anchor)
        frame2 = cached_frame(frame_cache2, anchor)
        court = draw_court(court_base, rows, anchor, start, end)
        make_sheet(anchor, row, temp, cls, d1, d2, frame1, frame2, court, sheet)
        make_window_video(anchor, rows, det1_map, det2_map, cam1_info, cam2_info, frame_cache1, frame_cache2, court_base, start, end, args.fps, video)
        reviewed.append(review_record(anchor, window, rows, det1_map, det2_map, sheet, video))
        log(f"generated review artifacts for frame {anchor}")

    all_window_frames = sorted(set(f for a in anchors for f in range(max(0, a - window), a + window + 1)))
    source_counts = Counter(str(rows.get(f, {}).get("source", "no_row")) for f in all_window_frames)
    label_counts = Counter(rec["classification"]["auto_label"] for rec in reviewed)
    manual_priority = sorted(reviewed, key=priority_score, reverse=True)

    def simple_rec(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "frame_idx": rec["frame_idx"],
            "score": priority_score(rec),
            "auto_label": rec["classification"]["auto_label"],
            "source": rec["fusion"]["source"],
            "agreement_m": rec["fusion"].get("agreement_m"),
            "step_from_prev_px": rec["temporal"].get("step_from_prev_px"),
            "step_to_next_px": rec["temporal"].get("step_to_next_px"),
            "sheet": rec["visual_artifacts"]["sheet"],
        }

    report = {
        "inputs": {
            "fusion_jsonl": str(fusion_jsonl),
            "fusion_report": str(fusion_report_path),
            "diagnosis_report": str(diagnosis_report_path),
            "cam1_detection_file": det1_path,
            "cam2_detection_file": det2_path,
            "cam1_video": cam1_video or "",
            "cam2_video": cam2_video or "",
            "court_image": court_path or "",
            "cam1_video_found": bool(cam1_video),
            "cam2_video_found": bool(cam2_video),
            "cam1_cached_frames": len(frame_cache1),
            "cam2_cached_frames": len(frame_cache2),
        },
        "anchor_frames": anchors,
        "window": int(window),
        "reviewed_frames": reviewed,
        "auto_label_counts": dict(label_counts),
        "source_counts_in_review_windows": dict(source_counts),
        "worst_agreement_frames": diagnosis_report.get("agreement_diagnostics", {}).get("top_20_worst_frames", [])[:20],
        "largest_jump_frames": diagnosis_report.get("jump_diagnostics", {}).get("top_30_largest_jumps", [])[:30],
        "manual_review_priority": [simple_rec(r) for r in manual_priority],
        "diagnosis_notes": [
            "Auto labels are first-pass evidence tags, not final truth.",
            "Airborne/parallax cannot be confirmed from metadata alone; use sheets/window videos for manual classification.",
            "No fusion, calibration, detection, or viewer behavior was changed.",
            f"Fusion report source_counts={fusion_report.get('source_counts', {})}",
        ],
    }
    report_path = output_dir / "bad_frame_review_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    by_label: Dict[str, List[int]] = {}
    for rec in reviewed:
        by_label.setdefault(rec["classification"]["auto_label"], []).append(rec["frame_idx"])
    summary_lines = [
        "Bad-frame review summary",
        "",
        "1. Top frames to inspect first",
    ]
    for rec in manual_priority[:10]:
        summary_lines.append(f"   frame {rec['frame_idx']}: score={priority_score(rec):.1f}, label={rec['classification']['auto_label']}, source={rec['fusion']['source']}, agreement={rec['fusion'].get('agreement_m')}")
    summary_lines.extend(["", "2. Auto-label counts", json.dumps(dict(label_counts), indent=2)])
    summary_lines.append("\n3. Evidence by category")
    for label, frames in sorted(by_label.items()):
        summary_lines.append(f"   {label}: {frames}")
    summary_lines.append("\n4. Frames likely caused by homography disagreement")
    summary_lines.append(str(by_label.get("wrong homography/calibration projection", [])))
    summary_lines.append("\n5. Frames likely caused by source switching")
    summary_lines.append(str(by_label.get("source-switch discontinuity", [])))
    summary_lines.append("\n6. Frames likely caused by missing fusion rows/fallback")
    summary_lines.append(str(by_label.get("fallback-mixing discontinuity", []) + by_label.get("actual_missing_detection", [])))
    summary_lines.append("\n7. Frames requiring manual airborne/parallax review")
    airborne_review = [r["frame_idx"] for r in reviewed if r["classification"].get("needs_manual_review") and ("homography" in r["classification"].get("auto_label", "") or "uncertain" in r["classification"].get("auto_label", ""))]
    summary_lines.append(str(airborne_review))
    summary_path = output_dir / "bad_frame_review_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    log(f"wrote report: {report_path}")
    log(f"wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
