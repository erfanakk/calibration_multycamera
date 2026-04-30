import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
from collections import Counter

import cv2
import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)

# Compatibility shim for loading pickled CameraInfo objects that reference module name "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.config import PATH_COURT, PATH_DETECTIONS_04, PATH_DETECTIONS_WINDOW_04, PATH_VIDEOS
from utils.utils import load_pickle, take_info_camera


DEFAULT_FUSION_DIR = os.path.join(PATH_VIDEOS, "ball_2d_map_fusion")
DEFAULT_FUSION_JSONL = os.path.join(DEFAULT_FUSION_DIR, "ball_2d_map_fused.jsonl")
DEFAULT_FUSION_REPORT = os.path.join(DEFAULT_FUSION_DIR, "ball_2d_map_fused_report.json")
DEFAULT_OUTPUT_VIDEO = os.path.join(DEFAULT_FUSION_DIR, "ball_2d_map_fusion_annotated.mp4")
DEFAULT_OUTPUT_REPORT = os.path.join(DEFAULT_FUSION_DIR, "ball_2d_map_fusion_annotated_report.json")
DEFAULT_CODEC = "mp4v"

COURT_X_RANGE_M = (0.0, 45.0)
COURT_Y_RANGE_M = (0.0, 25.5)
DETECTIONS_STORED_AS_UNDISTORTED = True


def log(msg):
    print(f"[MAP-ANNO] {msg}")


def parse_point_2d(value):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)):
        return None
    if len(value) == 1 and isinstance(value[0], (tuple, list)) and len(value[0]) >= 2:
        return float(value[0][0]), float(value[0][1])
    if len(value) >= 2 and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
        return float(value[0]), float(value[1])
    return None


def normalize_frame_dict(frame_dict):
    out = {}
    if not isinstance(frame_dict, dict):
        return out
    for k, v in frame_dict.items():
        try:
            out[int(k)] = parse_point_2d(v)
        except (TypeError, ValueError):
            continue
    return out


def to_legacy_data_path(path_value):
    normalized = path_value.replace("\\", "/")
    normalized = normalized.replace("/src/data/", "/data/")
    return os.path.normpath(normalized)


def candidate_detection_dirs():
    return [
        PATH_DETECTIONS_04,
        PATH_DETECTIONS_WINDOW_04,
        to_legacy_data_path(PATH_DETECTIONS_04),
        to_legacy_data_path(PATH_DETECTIONS_WINDOW_04),
    ]


def detection_file_matches_camera(file_path, camera_number):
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


def find_latest_detection_file(camera_number):
    pattern = f"detections_cam{camera_number}_*_full.pkl"
    candidates = []
    for d in candidate_detection_dirs():
        if not os.path.isdir(d):
            continue
        candidates.extend(glob.glob(os.path.join(d, pattern)))
        legacy = os.path.join(d, "all_detections.pkl")
        if os.path.exists(legacy):
            candidates.append(legacy)
    candidates = sorted(candidates, key=os.path.getmtime, reverse=True)
    for c in candidates:
        if detection_file_matches_camera(c, camera_number):
            return c
    return None


def load_detection_points(camera_number, explicit_path=""):
    path = explicit_path if explicit_path else find_latest_detection_file(camera_number)
    if not path or not os.path.exists(path):
        return {}, None
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return {}, path

    if isinstance(payload, dict) and isinstance(payload.get("detections"), dict):
        return normalize_frame_dict(payload["detections"]), path

    merged = {}
    if isinstance(payload, dict):
        cam_blob = payload.get(str(camera_number), {})
        if isinstance(cam_blob, dict):
            for maybe_action_dict in cam_blob.values():
                if isinstance(maybe_action_dict, dict):
                    merged.update(maybe_action_dict)
    return normalize_frame_dict(merged), path


def load_fusion_rows(jsonl_path):
    rows = {}
    max_frame = -1
    bad_rows = 0
    if not jsonl_path or not os.path.exists(jsonl_path):
        return rows, max_frame, bad_rows
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                idx = int(row.get("frame_idx"))
            except Exception:
                bad_rows += 1
                continue
            rows[idx] = row
            if idx > max_frame:
                max_frame = idx
    return rows, max_frame, bad_rows


def load_json(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def resolve_video_path(explicit_path, camera_number):
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    names = [f"cam_{camera_number}.mp4", f"cam{camera_number}.mp4", f"out{camera_number}.mp4", f"{camera_number}.mp4"]
    dirs = [
        PATH_VIDEOS,
        os.path.dirname(PATH_VIDEOS),
        os.path.join(parent_path, "data", "videos"),
        os.path.join(parent_path, "data", "videos", "video"),
        os.path.join(parent_path, "data", "videos", "calibration"),
    ]
    for d in dirs:
        if not d:
            continue
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


def load_camera_calibration_info(camera_number):
    try:
        camera_infos = load_pickle(os.path.join(parent_path, "data", "calibrationMatrix", "calibration.pkl"))
    except Exception:
        return None
    info, _ = take_info_camera(camera_number, camera_infos)
    return info


def to_video_pixel(point_xy, camera_info):
    if point_xy is None:
        return None
    if not DETECTIONS_STORED_AS_UNDISTORTED or camera_info is None:
        return float(point_xy[0]), float(point_xy[1])
    try:
        u, v = float(point_xy[0]), float(point_xy[1])
        k_new = np.asarray(camera_info.newcameramtx, dtype=np.float64)
        k = np.asarray(camera_info.mtx, dtype=np.float64)
        dist = np.asarray(camera_info.dist, dtype=np.float64)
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
            dist,
        )
        px, py = projected.reshape(-1, 2)[0]
        if np.isfinite(px) and np.isfinite(py):
            return float(px), float(py)
    except Exception:
        pass
    return float(point_xy[0]), float(point_xy[1])


def point_inside_image(pt, width, height):
    if pt is None:
        return False
    x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
    return 0 <= x < int(width) and 0 <= y < int(height)


def draw_trail_points(panel, trail, color, thickness=2):
    if len(trail) < 2:
        return
    pts = np.asarray(trail, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(panel, [pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def resize_with_letterbox(image, target_w, target_h, bg=(20, 20, 20)):
    canvas = np.full((int(target_h), int(target_w), 3), bg, dtype=np.uint8)
    if image is None:
        return canvas
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(float(target_w) / float(w), float(target_h) / float(h))
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
    ox = max(0, (target_w - rw) // 2)
    oy = max(0, (target_h - rh) // 2)
    canvas[oy : oy + rh, ox : ox + rw] = resized
    return canvas


def draw_text_block(img, lines, x=10, y=24, line_h=22, color=(240, 240, 240)):
    for i, line in enumerate(lines):
        cv2.putText(img, str(line), (int(x), int(y + i * line_h)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def parse_json_point(row, key):
    if not isinstance(row, dict):
        return None
    return parse_point_2d(row.get(key))


def draw_video_panel(panel, title, frame_idx, det_pt, trail, contributed, source, confidence):
    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (210, 210, 210), 1)
    cv2.rectangle(panel, (0, 0), (w - 1, 30), (22, 22, 22), -1)
    cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)

    if det_pt is not None and point_inside_image(det_pt, w, h):
        u, v = int(round(float(det_pt[0]))), int(round(float(det_pt[1])))
        trail.append((u, v))
    trail[:] = trail[-120:]
    draw_trail_points(panel, trail, (0, 180, 255), thickness=2)

    if det_pt is not None and point_inside_image(det_pt, w, h):
        u, v = int(round(float(det_pt[0]))), int(round(float(det_pt[1])))
        cv2.circle(panel, (u, v), 6, (0, 255, 255), -1)
        cv2.putText(panel, "ball", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

    lines = [
        f"frame={frame_idx}",
        f"contrib={'yes' if contributed else 'no'}",
        f"source={source}",
        f"conf={confidence:.2f}",
    ]
    draw_text_block(panel, lines, x=10, y=h - 88, line_h=21, color=(235, 235, 235))
    return panel


def make_blank_court(width=1840):
    aspect = (COURT_X_RANGE_M[1] - COURT_X_RANGE_M[0]) / max(1e-6, (COURT_Y_RANGE_M[1] - COURT_Y_RANGE_M[0]))
    height = max(2, int(round(float(width) / float(aspect))))
    return np.full((height, width, 3), 38, dtype=np.uint8)


def draw_court_panel(court_base, row, trails, report_counts, warn_text):
    panel = court_base.copy()
    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (210, 210, 210), 1)
    cv2.rectangle(panel, (0, 0), (w - 1, 34), (18, 18, 18), -1)
    cv2.putText(panel, "Court Map Fusion Diagnostics", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 245), 2, cv2.LINE_AA)

    fused = parse_json_point(row, "ball_court_px")
    cam1p = parse_json_point(row, "cam1_court_px")
    cam2p = parse_json_point(row, "cam2_court_px")

    if fused is not None and point_inside_image(fused, w, h):
        trails["fused"].append((int(round(fused[0])), int(round(fused[1]))))
    if cam1p is not None and point_inside_image(cam1p, w, h):
        trails["cam1"].append((int(round(cam1p[0])), int(round(cam1p[1]))))
    if cam2p is not None and point_inside_image(cam2p, w, h):
        trails["cam2"].append((int(round(cam2p[0])), int(round(cam2p[1]))))

    trails["fused"][:] = trails["fused"][-300:]
    trails["cam1"][:] = trails["cam1"][-300:]
    trails["cam2"][:] = trails["cam2"][-300:]

    draw_trail_points(panel, trails["fused"], (0, 255, 255), thickness=3)
    draw_trail_points(panel, trails["cam1"], (60, 220, 60), thickness=2)
    draw_trail_points(panel, trails["cam2"], (60, 130, 255), thickness=2)

    if cam1p is not None and point_inside_image(cam1p, w, h):
        x, y = int(round(cam1p[0])), int(round(cam1p[1]))
        cv2.circle(panel, (x, y), 8, (60, 220, 60), 2)
        cv2.putText(panel, "c1", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 220, 60), 2, cv2.LINE_AA)
    if cam2p is not None and point_inside_image(cam2p, w, h):
        x, y = int(round(cam2p[0])), int(round(cam2p[1]))
        cv2.circle(panel, (x, y), 8, (60, 130, 255), 2)
        cv2.putText(panel, "c2", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 130, 255), 2, cv2.LINE_AA)
    if fused is not None and point_inside_image(fused, w, h):
        x, y = int(round(fused[0])), int(round(fused[1]))
        cv2.circle(panel, (x, y), 9, (0, 255, 255), -1)
        cv2.circle(panel, (x, y), 13, (0, 0, 0), 1)
        cv2.putText(panel, "fused", (x + 10, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)

    frame_idx = int(row.get("frame_idx", -1)) if isinstance(row, dict) else -1
    source = str(row.get("source", "missing")) if isinstance(row, dict) else "missing"
    reason = str(row.get("reason", "no_row")) if isinstance(row, dict) else "no_row"
    conf = float(row.get("confidence", 0.0)) if isinstance(row, dict) else 0.0
    agreement = row.get("agreement_m") if isinstance(row, dict) else None
    cam2_shift = int(row.get("cam2_shift", 0)) if isinstance(row, dict) and row.get("cam2_shift") is not None else 0
    field_m = row.get("ball_field_m", None) if isinstance(row, dict) else None
    agreement_txt = f"{float(agreement):.3f}" if isinstance(agreement, (int, float)) and np.isfinite(agreement) else "None"

    lines = [
        f"frame={frame_idx} source={source} conf={conf:.2f}",
        f"reason={reason}",
        f"agreement_m={agreement_txt} cam2_shift={cam2_shift}",
        f"ball_field_m={field_m}",
        f"counts={report_counts}",
    ]
    draw_text_block(panel, lines, x=12, y=max(48, h - 110), line_h=20, color=(240, 240, 240))

    if warn_text:
        cv2.rectangle(panel, (8, 36), (w - 8, 66), (0, 0, 180), -1)
        cv2.putText(panel, warn_text, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def make_warning(row, agreement_gate_m):
    if not isinstance(row, dict):
        return "WARNING: missing fusion row", ["missing_row"]
    source = str(row.get("source", "missing"))
    reason = str(row.get("reason", ""))
    conf = float(row.get("confidence", 0.0)) if row.get("confidence") is not None else 0.0
    agreement = row.get("agreement_m")
    warnings = []
    if source == "missing":
        warnings.append("missing")
    if source == "step_clamped" or "step_clamped" in reason:
        warnings.append("step_clamped")
    if "disagreement" in source or "disagreement" in reason:
        warnings.append("disagreement")
    if isinstance(agreement, (int, float)) and np.isfinite(agreement) and agreement_gate_m is not None and float(agreement) > float(agreement_gate_m):
        warnings.append("agreement_gt_gate")
    if conf < 0.4:
        warnings.append("low_confidence")
    if warnings:
        return "WARNING: " + " / ".join(warnings), warnings
    return "", warnings


def write_report(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Annotate fused 2D court-map ball output for debugging.")
    parser.add_argument("--fusion-jsonl", type=str, default=DEFAULT_FUSION_JSONL)
    parser.add_argument("--fusion-report", type=str, default=DEFAULT_FUSION_REPORT)
    parser.add_argument("--cam1-video", type=str, default="")
    parser.add_argument("--cam2-video", type=str, default="")
    parser.add_argument("--cam1-detections", type=str, default="")
    parser.add_argument("--cam2-detections", type=str, default="")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_VIDEO)
    parser.add_argument("--output-report", type=str, default=DEFAULT_OUTPUT_REPORT)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all available.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--trail-len", type=int, default=80)
    parser.add_argument("--draw-raw-detections", type=int, default=1)
    parser.add_argument("--draw-camera-projections", type=int, default=1)
    parser.add_argument("--codec", type=str, default=DEFAULT_CODEC)
    args = parser.parse_args()

    fusion_rows, max_fusion_frame, bad_rows = load_fusion_rows(args.fusion_jsonl)
    fusion_report = load_json(args.fusion_report)
    agreement_gate_m = fusion_report.get("agreement_gate_m", None)
    report_source_counts = fusion_report.get("source_counts", {}) if isinstance(fusion_report.get("source_counts"), dict) else {}
    report_counts_txt = ", ".join(f"{k}:{v}" for k, v in sorted(report_source_counts.items())) if report_source_counts else "n/a"

    cam1_video = resolve_video_path(args.cam1_video, 1)
    cam2_video = resolve_video_path(args.cam2_video, 2)
    cap1 = cv2.VideoCapture(cam1_video) if cam1_video else None
    cap2 = cv2.VideoCapture(cam2_video) if cam2_video else None
    ok1 = bool(cap1 is not None and cap1.isOpened())
    ok2 = bool(cap2 is not None and cap2.isOpened())
    if not ok1 and cap1 is not None:
        cap1.release()
        cap1 = None
    if not ok2 and cap2 is not None:
        cap2.release()
        cap2 = None

    det1, det1_path = load_detection_points(1, args.cam1_detections)
    det2, det2_path = load_detection_points(2, args.cam2_detections)
    cam1_info = load_camera_calibration_info(1)
    cam2_info = load_camera_calibration_info(2)

    court_base = cv2.imread(PATH_COURT)
    court_found = court_base is not None
    if court_base is None:
        court_base = make_blank_court(1840)

    probe_h = 720
    probe_w = 1280
    if cap1 is not None:
        probe_w = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH) or probe_w)
        probe_h = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT) or probe_h)
    elif cap2 is not None:
        probe_w = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH) or probe_w)
        probe_h = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT) or probe_h)

    top_panel_h = max(120, int(round(probe_h * 0.42)))
    top_panel_w = max(200, int(round(probe_w * 0.42)))
    gap = 16
    out_w = top_panel_w * 2 + gap
    court_h = max(220, int(round(top_panel_h * 1.15)))
    out_h = top_panel_h + gap + court_h

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*str(args.codec)),
        float(args.fps),
        (int(out_w), int(out_h)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {args.output}")

    start = max(0, int(args.start_frame))
    if cap1 is not None:
        cap1.set(cv2.CAP_PROP_POS_FRAMES, float(start))
    if cap2 is not None:
        cap2.set(cv2.CAP_PROP_POS_FRAMES, float(start))

    max_video_frame = -1
    if cap1 is not None:
        max_video_frame = max(max_video_frame, int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
    if cap2 is not None:
        max_video_frame = max(max_video_frame, int(cap2.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
    end_frame = max(max_fusion_frame, max_video_frame)
    if end_frame < start:
        end_frame = start
    if int(args.max_frames) > 0:
        end_frame = min(end_frame, start + int(args.max_frames) - 1)

    trail_len = max(1, int(args.trail_len))
    trail_cam1 = []
    trail_cam2 = []
    trails_court = {"fused": [], "cam1": [], "cam2": []}

    source_counts = Counter()
    warning_counts = Counter()
    frames_processed = 0
    frames_with_fused_point = 0
    frames_missing = 0

    try:
        for frame_idx in range(start, end_frame + 1):
            frame1 = np.zeros((probe_h, probe_w, 3), dtype=np.uint8)
            frame2 = np.zeros((probe_h, probe_w, 3), dtype=np.uint8)
            if cap1 is not None:
                ok, frm = cap1.read()
                if ok and frm is not None:
                    frame1 = frm
            if cap2 is not None:
                ok, frm = cap2.read()
                if ok and frm is not None:
                    frame2 = frm

            p1_raw = det1.get(frame_idx) if args.draw_raw_detections else None
            p2_raw = det2.get(frame_idx) if args.draw_raw_detections else None
            p1_draw = to_video_pixel(p1_raw, cam1_info) if p1_raw is not None else None
            p2_draw = to_video_pixel(p2_raw, cam2_info) if p2_raw is not None else None

            row = fusion_rows.get(frame_idx, {"frame_idx": frame_idx, "source": "missing", "confidence": 0.0, "reason": "no_row"})
            source = str(row.get("source", "missing"))
            confidence = float(row.get("confidence", 0.0)) if row.get("confidence") is not None else 0.0
            source_counts[source] += 1

            if parse_json_point(row, "ball_court_px") is not None:
                frames_with_fused_point += 1
            if source == "missing":
                frames_missing += 1

            c1_contrib = parse_json_point(row, "cam1_court_px") is not None
            c2_contrib = parse_json_point(row, "cam2_court_px") is not None

            panel1 = resize_with_letterbox(frame1, top_panel_w, top_panel_h, bg=(18, 18, 18))
            panel2 = resize_with_letterbox(frame2, top_panel_w, top_panel_h, bg=(18, 18, 18))
            panel1 = draw_video_panel(panel1, "Camera 1", frame_idx, p1_draw, trail_cam1, c1_contrib, source, confidence)
            panel2 = draw_video_panel(panel2, "Camera 2", frame_idx, p2_draw, trail_cam2, c2_contrib, source, confidence)
            trail_cam1[:] = trail_cam1[-trail_len:]
            trail_cam2[:] = trail_cam2[-trail_len:]

            warn_text, warn_keys = make_warning(row, agreement_gate_m)
            for k in warn_keys:
                warning_counts[k] += 1
            court_for_frame = resize_with_letterbox(court_base, out_w, court_h, bg=(24, 24, 24))
            if not args.draw_camera_projections:
                row = dict(row)
                row["cam1_court_px"] = None
                row["cam2_court_px"] = None
            court_panel = draw_court_panel(court_for_frame, row, trails_court, report_counts_txt, warn_text)
            trails_court["fused"][:] = trails_court["fused"][-trail_len:]
            trails_court["cam1"][:] = trails_court["cam1"][-trail_len:]
            trails_court["cam2"][:] = trails_court["cam2"][-trail_len:]

            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[0:top_panel_h, 0:top_panel_w] = panel1
            canvas[0:top_panel_h, top_panel_w + gap : top_panel_w + gap + top_panel_w] = panel2
            canvas[top_panel_h + gap : top_panel_h + gap + court_h, 0:out_w] = court_panel
            writer.write(canvas)

            frames_processed += 1
            if frames_processed % 200 == 0:
                log(f"progress: {frames_processed} frames")
    finally:
        writer.release()
        if cap1 is not None:
            cap1.release()
        if cap2 is not None:
            cap2.release()

    report_payload = {
        "frames_processed": int(frames_processed),
        "frames_with_fused_point": int(frames_with_fused_point),
        "frames_missing": int(frames_missing),
        "source_counts": dict(source_counts),
        "warning_counts": dict(warning_counts),
        "input_fusion_jsonl": args.fusion_jsonl,
        "input_report": args.fusion_report,
        "cam1_video": cam1_video or "",
        "cam2_video": cam2_video or "",
        "output_video": args.output,
        "fps": float(args.fps),
        "bad_jsonl_rows": int(bad_rows),
        "court_image_found": bool(court_found),
        "cam1_video_found": bool(ok1),
        "cam2_video_found": bool(ok2),
        "cam1_detection_file": det1_path or "",
        "cam2_detection_file": det2_path or "",
        "cam1_detection_found": bool(det1),
        "cam2_detection_found": bool(det2),
        "start_frame": int(start),
        "end_frame": int(end_frame),
    }
    write_report(args.output_report, report_payload)

    log(f"saved video: {args.output}")
    log(f"saved report: {args.output_report}")
    log(f"frames processed: {frames_processed}")
    log(f"source counts: {dict(source_counts)}")
    log(f"warning counts: {dict(warning_counts)}")
    log(f"cam1_video_found={ok1} cam2_video_found={ok2} court_image_found={court_found}")
    log(f"raw detections found: cam1={bool(det1)} cam2={bool(det2)}")


if __name__ == "__main__":
    main()
