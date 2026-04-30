# savedDetection.py
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
if parent_path not in sys.path:
    sys.path.append(parent_path)

from utils.config import (  # noqa: E402
    PATH_CALIBRATION_MATRIX,
    PATH_DETECTIONS_04,
    PATH_VIDEOS,
    PATH_WEIGHT,
    VALID_CAMERA_NUMBERS,
)

# PowerShell quick config (optional):
#   $env:DETECTION_LOG_EVERY_N_FRAMES="120"
#   $env:DETECTION_VERBOSE_FRAME_LOG="0"   # 1 = log every frame
#   $env:DETECTION_SAVE_REPORT="1"         # save *_report.json

os.environ["DETECTION_LOG_EVERY_N_FRAMES"] = os.environ.get("DETECTION_LOG_EVERY_N_FRAMES", "100")
os.environ["DETECTION_VERBOSE_FRAME_LOG"] = os.environ.get("DETECTION_VERBOSE_FRAME_LOG", "15")
os.environ["DETECTION_SAVE_REPORT"] = os.environ.get("DETECTION_SAVE_REPORT", "1")

# Compatibility shim for loading pickled CameraInfo objects that reference module name "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    if spec.loader is not None:
        spec.loader.exec_module(camera_info_module)
        sys.modules["cameraInfo"] = camera_info_module

BALL_CLASS_NAME = "ball"
BALL_CLASS_ID_OVERRIDE = os.environ.get("DETECTION_BALL_CLASS_ID", "").strip()
DETECT_ON_DISTORTED = True
LOG_EVERY_N_FRAMES = int(os.environ.get("DETECTION_LOG_EVERY_N_FRAMES", "120"))
VERBOSE_FRAME_LOG = os.environ.get("DETECTION_VERBOSE_FRAME_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
SAVE_RUN_REPORT = os.environ.get("DETECTION_SAVE_REPORT", "1").strip().lower() in {"1", "true", "yes", "on"}
DEFAULT_WEIGHT_PATH = os.path.join(PATH_WEIGHT, "best_det2.pt")


def log(message: str, level: str = "INFO") -> None:
    print(f"[{level}] {message}")


def get_output_file(camera_number: int) -> str:
    # Use a single detections folder for both cameras now that both share the same YOLO pipeline.
    return PATH_DETECTIONS_04


def find_video_file(camera_number: int) -> Optional[str]:
    candidates = [
        f"out{camera_number}.mp4",
        f"cam_{camera_number}.mp4",
        f"cam{camera_number}.mp4",
        f"{camera_number}.mp4",
    ]
    candidate_dirs = [
        PATH_VIDEOS,
        os.path.dirname(PATH_VIDEOS),
        os.path.join(parent_path, "data", "videos"),
        os.path.join(parent_path, "data", "videos", "video"),
        os.path.join(parent_path, "data", "videos", "calibration"),
    ]

    for d in candidate_dirs:
        if not d:
            continue
        for fn in candidates:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return p
    return None


def load_pickle(filename: str) -> Any:
    with open(filename, "rb") as file:
        return pickle.load(file)


def take_info_camera(camera_number: int, camera_infos: Sequence[Any]) -> Tuple[Optional[Any], Optional[int]]:
    for pos, camera_info in enumerate(camera_infos):
        if getattr(camera_info, "camera_number", None) == camera_number:
            return camera_info, pos
    return None, None


def undistorted(frame: np.ndarray, camera_info: Any, crop_to_roi: bool = True) -> np.ndarray:
    import cv2

    undistorted_frame = cv2.undistort(frame, camera_info.mtx, camera_info.dist, None, camera_info.newcameramtx)
    if not crop_to_roi:
        return undistorted_frame

    roi = getattr(camera_info, "roi", None)
    if roi is None or len(roi) != 4:
        return undistorted_frame

    x1, y1, w1, h1 = [int(v) for v in roi]
    if w1 <= 0 or h1 <= 0:
        return undistorted_frame

    h, w = undistorted_frame.shape[:2]
    x1 = max(0, min(x1, w))
    y1 = max(0, min(y1, h))
    x2 = max(x1, min(x1 + w1, w))
    y2 = max(y1, min(y1 + h1, h))
    if x2 <= x1 or y2 <= y1:
        return undistorted_frame
    return undistorted_frame[y1:y2, x1:x2]


def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_yolo_model(weight_path: str):
    from ultralytics import YOLO

    return YOLO(weight_path)


def add_sahi_search_paths() -> None:
    candidates = [
        current_path,
        parent_path,
        os.path.abspath(os.path.join(parent_path, os.pardir)),
    ]
    for candidate in candidates:
        if candidate and candidate not in sys.path:
            sys.path.insert(0, candidate)


def sahi_import_available() -> bool:
    if importlib.util.find_spec("sahi_detector") is not None:
        return True
    add_sahi_search_paths()
    return importlib.util.find_spec("sahi_detector") is not None


def import_sahi_detector():
    try:
        from sahi_detector import SAHIDetector

        return SAHIDetector
    except Exception as first_exc:
        add_sahi_search_paths()
    try:
        from sahi_detector import SAHIDetector

        return SAHIDetector
    except Exception as exc:
        raise ImportError(
            "Could not import SAHIDetector from sahi_detector.py. "
            "SAHI mode requires 3_3dBallTracking/sahi_detector.py to be importable."
        ) from (exc or first_exc)


def _model_class_names(model_obj: Any) -> Any:
    names = None
    if hasattr(model_obj, "names"):
        names = model_obj.names
    elif hasattr(model_obj, "model") and hasattr(model_obj.model, "names"):
        names = model_obj.model.names
    return names


def infer_ball_class_id(model_obj: Any) -> int:
    if BALL_CLASS_ID_OVERRIDE != "":
        try:
            return int(BALL_CLASS_ID_OVERRIDE)
        except ValueError as exc:
            raise ValueError(
                f"Invalid DETECTION_BALL_CLASS_ID={BALL_CLASS_ID_OVERRIDE!r}. "
                "Expected an integer class id."
            ) from exc

    names = _model_class_names(model_obj)
    if names is None:
        raise RuntimeError(
            "Model class names are unavailable; cannot safely infer ball class id. "
            "Set DETECTION_BALL_CLASS_ID explicitly."
        )

    if isinstance(names, dict):
        for cls_id, cls_name in names.items():
            if str(cls_name).lower() == BALL_CLASS_NAME:
                return int(cls_id)
    else:
        for cls_id, cls_name in enumerate(names):
            if str(cls_name).lower() == BALL_CLASS_NAME:
                return int(cls_id)

    raise RuntimeError(
        f"Class '{BALL_CLASS_NAME}' not found in model names={names}. "
        "Set DETECTION_BALL_CLASS_ID to the correct class id."
    )


def format_conf_suffix(conf: float) -> str:
    return f"conf{int(round(float(conf) * 100.0)):03d}"


def clean_suffix(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(value).strip())
    return safe.strip("_")


def build_output_path(camera_number: int, video_path: str, args: argparse.Namespace, create_dir: bool = True) -> str:
    if args.output_file:
        return str(args.output_file)

    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = get_output_file(camera_number)
    if create_dir:
        os.makedirs(output_dir, exist_ok=True)

    base = f"detections_cam{camera_number}_{video_stem}_full"
    suffix = clean_suffix(args.output_suffix or "")
    if not suffix:
        if args.detector_mode == "sahi":
            suffix = f"sahi_{clean_suffix(args.sahi_preset)}_{format_conf_suffix(args.sahi_conf)}"
        elif args.detector_mode == "compare":
            suffix = f"compare_yolo_sahi_{clean_suffix(args.sahi_preset)}_{format_conf_suffix(args.sahi_conf)}"
        else:
            suffix = f"yolo_{format_conf_suffix(args.yolo_conf)}"
    name = f"{base}_{suffix}.pkl" if suffix else f"{base}.pkl"
    return os.path.join(output_dir, name)


def to_triangulation_point(point_xy: Optional[Tuple[int, int]], camera_info: Any, detected_on_distorted: bool) -> Optional[Tuple[int, int]]:
    """
    Convert detection point to the coordinate system expected by triangulation:
    undistorted full-frame coordinates compatible with camera_info.newcameramtx.
    """
    if point_xy is None:
        return None

    x, y = point_xy
    if detected_on_distorted:
        import cv2

        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        und = cv2.undistortPoints(pt, camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx)
        ux, uy = und.reshape(-1, 2)[0]
        return int(round(float(ux))), int(round(float(uy)))

    return int(x + camera_info.roi[0]), int(y + camera_info.roi[1])


def empty_detection(detector_name: str = "none", all_candidates: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    candidates = all_candidates or []
    return {
        "detection_point": None,
        "bbox_xyxy": [-1, -1, -1, -1],
        "confidence": -1.0,
        "total_ball_candidates": len(candidates),
        "candidates_after_conf": 0,
        "detector_name": detector_name,
        "all_candidates": candidates,
    }


def candidate_from_bbox(bbox: Sequence[float], conf: float, cls_id: int, detector: str) -> Dict[str, Any]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return {
        "bbox_xyxy": [x1, y1, x2, y2],
        "confidence": float(conf),
        "cls": int(cls_id),
        "center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        "detector": detector,
    }


def detection_from_candidates(
    candidates: List[Dict[str, Any]],
    conf_threshold: float,
    detector_name: str,
) -> Dict[str, Any]:
    after_conf = [c for c in candidates if float(c.get("confidence", -1.0)) >= float(conf_threshold)]
    if not after_conf:
        out = empty_detection(detector_name, candidates)
        out["total_ball_candidates"] = len(candidates)
        return out
    best = max(after_conf, key=lambda item: float(item["confidence"]))
    center = best["center"]
    bbox = best["bbox_xyxy"]
    return {
        "detection_point": (int(center[0]), int(center[1])),
        "bbox_xyxy": [int(round(float(v))) for v in bbox],
        "confidence": float(best["confidence"]),
        "total_ball_candidates": len(candidates),
        "candidates_after_conf": len(after_conf),
        "detector_name": detector_name,
        "all_candidates": candidates,
    }


def apply_yolo_model(frame: np.ndarray, model: Any, ball_class_id: int, args: argparse.Namespace) -> Dict[str, Any]:
    predict_kwargs: Dict[str, Any] = {
        "verbose": False,
        "device": args.device,
        "classes": [ball_class_id],
        "conf": float(args.yolo_conf),
    }
    if args.yolo_imgsz and int(args.yolo_imgsz) > 0:
        predict_kwargs["imgsz"] = int(args.yolo_imgsz)
    results = model.predict(frame, **predict_kwargs)

    candidates: List[Dict[str, Any]] = []
    for box in results[0].boxes:
        if box.cls is None or len(box.cls) == 0:
            continue
        cls_id = int(box.cls[0])
        if cls_id != ball_class_id:
            continue
        bx1, by1, bx2, by2 = box.xyxy[0]
        candidates.append(
            candidate_from_bbox(
                [float(bx1), float(by1), float(bx2), float(by2)],
                float(box.conf[0]),
                cls_id,
                "yolo",
            )
        )
    return detection_from_candidates(candidates, float(args.yolo_conf), "yolo")


def apply_sahi_model(frame: np.ndarray, sahi_detector: Any, ball_class_id: int, args: argparse.Namespace) -> Dict[str, Any]:
    outputs = sahi_detector.detect_batch([frame])
    if not outputs:
        return empty_detection("sahi")
    output = outputs[0]
    boxes = output.get("xyxy", np.empty((0, 4), dtype=np.float32))
    confs = output.get("conf", np.empty((0,), dtype=np.float32))
    classes = output.get("cls", np.empty((0,), dtype=np.float32))

    candidates: List[Dict[str, Any]] = []
    for bbox, conf, cls_value in zip(boxes, confs, classes):
        cls_id = int(cls_value)
        if cls_id != ball_class_id:
            continue
        candidates.append(candidate_from_bbox(bbox, float(conf), cls_id, "sahi"))
    return detection_from_candidates(candidates, float(args.sahi_conf), "sahi")


def center_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    pa = a.get("detection_point")
    pb = b.get("detection_point")
    if pa is None or pb is None:
        return None
    return math.hypot(float(pa[0]) - float(pb[0]), float(pa[1]) - float(pb[1]))


def choose_compare_detection(yolo_result: Dict[str, Any], sahi_result: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    yolo_has = yolo_result.get("detection_point") is not None
    sahi_has = sahi_result.get("detection_point") is not None
    selection = str(args.compare_selection)

    if selection == "prefer_sahi" and sahi_has:
        selected = sahi_result
    elif selection == "prefer_yolo" and yolo_has:
        selected = yolo_result
    elif selection == "sahi_if_present" and sahi_has:
        selected = sahi_result
    elif yolo_has and sahi_has:
        selected = sahi_result if float(sahi_result["confidence"]) > float(yolo_result["confidence"]) else yolo_result
    elif sahi_has:
        selected = sahi_result
    elif yolo_has:
        selected = yolo_result
    else:
        selected = empty_detection("none")

    out = dict(selected)
    out["compare_yolo"] = yolo_result
    out["compare_sahi"] = sahi_result
    out["detector_name"] = selected.get("detector_name", "none")
    return out


def apply_compare_model(frame: np.ndarray, model: Any, sahi_detector: Any, ball_class_id: int, args: argparse.Namespace) -> Dict[str, Any]:
    yolo_result = apply_yolo_model(frame, model, ball_class_id, args)
    sahi_result = apply_sahi_model(frame, sahi_detector, ball_class_id, args)
    return choose_compare_detection(yolo_result, sahi_result, args)


def save_detections(detections: Dict[str, Any], file_path: str) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "wb") as f:
        pickle.dump(detections, f)


def detector_config(args: argparse.Namespace) -> Dict[str, Any]:
    full_frame = int(args.sahi_full_frame_imgsz) if args.sahi_full_frame_imgsz else 0
    return {
        "detector_mode": str(args.detector_mode),
        "yolo_conf": float(args.yolo_conf),
        "yolo_imgsz": None if not args.yolo_imgsz else int(args.yolo_imgsz),
        "sahi_preset": str(args.sahi_preset),
        "sahi_conf": float(args.sahi_conf),
        "sahi_nms_iou": float(args.sahi_nms_iou),
        "sahi_tile_size": int(args.sahi_tile_size),
        "sahi_overlap": float(args.sahi_overlap),
        "sahi_imgsz": int(args.sahi_imgsz),
        "sahi_full_frame_imgsz": None if full_frame <= 0 else full_frame,
        "sahi_max_batch_size": int(args.sahi_max_batch_size),
        "compare_selection": str(args.compare_selection),
    }


def init_false_positive_risk() -> Dict[str, Any]:
    return {
        "low_conf_candidates_rejected": 0,
        "frames_with_many_ball_candidates": [],
        "sahi_added_detection_frames": [],
        "sahi_yolo_disagreement_frames": [],
        "large_center_disagreement_gt_50px": 0,
        "candidate_confidence_histogram": {},
    }


def init_candidate_stats() -> Dict[str, int]:
    return {
        "frames_with_yolo_detection": 0,
        "frames_with_sahi_detection": 0,
        "frames_where_sahi_added_detection": 0,
        "frames_where_yolo_only_detected": 0,
        "frames_where_both_detected": 0,
        "frames_where_selected_sahi": 0,
        "frames_where_selected_yolo": 0,
    }


def update_conf_hist(hist: Dict[str, int], confidence: float) -> None:
    if confidence < 0:
        return
    lo = max(0, min(9, int(float(confidence) * 10.0)))
    label = f"{lo / 10.0:.1f}-{(lo + 1) / 10.0:.1f}"
    hist[label] = int(hist.get(label, 0)) + 1


def update_candidate_diagnostics(
    frame_idx: int,
    result: Dict[str, Any],
    candidate_stats: Dict[str, int],
    false_positive_risk: Dict[str, Any],
) -> None:
    detector_name = str(result.get("detector_name", "none"))
    has_selected = result.get("detection_point") is not None
    if detector_name == "yolo" and has_selected:
        candidate_stats["frames_where_selected_yolo"] += 1
    if detector_name == "sahi" and has_selected:
        candidate_stats["frames_where_selected_sahi"] += 1

    low_conf_rejected = int(result.get("total_ball_candidates", 0)) - int(result.get("candidates_after_conf", 0))
    false_positive_risk["low_conf_candidates_rejected"] += max(0, low_conf_rejected)
    if int(result.get("total_ball_candidates", 0)) >= 3:
        false_positive_risk["frames_with_many_ball_candidates"].append(
            {
                "frame_idx": int(frame_idx),
                "detector": detector_name,
                "candidate_count": int(result.get("total_ball_candidates", 0)),
            }
        )
    update_conf_hist(false_positive_risk["candidate_confidence_histogram"], float(result.get("confidence", -1.0)))

    yolo_result = result.get("compare_yolo")
    sahi_result = result.get("compare_sahi")
    if isinstance(yolo_result, dict) and isinstance(sahi_result, dict):
        yolo_has = yolo_result.get("detection_point") is not None
        sahi_has = sahi_result.get("detection_point") is not None
        candidate_stats["frames_with_yolo_detection"] += int(yolo_has)
        candidate_stats["frames_with_sahi_detection"] += int(sahi_has)
        candidate_stats["frames_where_both_detected"] += int(yolo_has and sahi_has)
        candidate_stats["frames_where_sahi_added_detection"] += int(sahi_has and not yolo_has)
        candidate_stats["frames_where_yolo_only_detected"] += int(yolo_has and not sahi_has)
        if sahi_has and not yolo_has:
            false_positive_risk["sahi_added_detection_frames"].append(int(frame_idx))
        distance = center_distance(yolo_result, sahi_result)
        if distance is not None and distance > 50.0:
            false_positive_risk["large_center_disagreement_gt_50px"] += 1
            false_positive_risk["sahi_yolo_disagreement_frames"].append(
                {
                    "frame_idx": int(frame_idx),
                    "center_distance_px": float(distance),
                    "yolo_point": list(yolo_result["detection_point"]),
                    "sahi_point": list(sahi_result["detection_point"]),
                    "yolo_conf": float(yolo_result.get("confidence", -1.0)),
                    "sahi_conf": float(sahi_result.get("confidence", -1.0)),
                }
            )
    else:
        if detector_name == "yolo" and has_selected:
            candidate_stats["frames_with_yolo_detection"] += 1
        if detector_name == "sahi" and has_selected:
            candidate_stats["frames_with_sahi_detection"] += 1


def detection_detail(
    frame_idx: int,
    result: Dict[str, Any],
    center_undist_newk: Optional[Tuple[int, int]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    raw_center = result.get("detection_point")
    return {
        "detector_mode": str(args.detector_mode),
        "selected_detector": str(result.get("detector_name", "none")) if raw_center is not None else "none",
        "raw_center_distorted": None if raw_center is None else [int(raw_center[0]), int(raw_center[1])],
        "center_undist_newK": None if center_undist_newk is None else [int(center_undist_newk[0]), int(center_undist_newk[1])],
        "bbox_xyxy_distorted": result.get("bbox_xyxy", [-1, -1, -1, -1]),
        "confidence": float(result.get("confidence", -1.0)),
        "candidate_count": int(result.get("total_ball_candidates", 0)),
        "candidates_after_conf": int(result.get("candidates_after_conf", 0)),
    }


def create_sahi_detector(model: Any, args: argparse.Namespace) -> Any:
    SAHIDetector = import_sahi_detector()
    full_frame = int(args.sahi_full_frame_imgsz) if args.sahi_full_frame_imgsz else 0
    return SAHIDetector(
        model,
        tile_size=int(args.sahi_tile_size),
        overlap_ratio=float(args.sahi_overlap),
        imgsz=int(args.sahi_imgsz),
        conf=float(args.sahi_conf),
        nms_iou=float(args.sahi_nms_iou),
        full_frame_imgsz=None if full_frame <= 0 else full_frame,
        preset=str(args.sahi_preset) if args.sahi_preset else None,
        max_batch_size=int(args.sahi_max_batch_size),
    )


def process_full_video(camera_number: int, model: Any, ball_class_id: int, args: argparse.Namespace) -> None:
    import cv2

    video_path = find_video_file(camera_number)
    if video_path is None:
        log(f"Video file not found for camera {camera_number}", level="ERROR")
        return
    log(f"Using video: {video_path}")
    output_file = build_output_path(camera_number, video_path, args)

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    cameraInfo, _ = take_info_camera(camera_number, camera_infos)
    if cameraInfo is None:
        log(f"Camera calibration not found for camera {camera_number}", level="ERROR")
        return
    if getattr(cameraInfo, "mtx", None) is None or getattr(cameraInfo, "newcameramtx", None) is None:
        log(f"Camera {camera_number} calibration matrices are missing (mtx/newcameramtx).", level="ERROR")
        return
    if getattr(cameraInfo, "dist", None) is None:
        log(f"Camera {camera_number} distortion vector is missing.", level="ERROR")
        return

    sahi_detector = None
    if args.detector_mode in {"sahi", "compare"}:
        sahi_detector = create_sahi_detector(model, args)

    videoCapture = cv2.VideoCapture(video_path)
    if not videoCapture.isOpened():
        log(f"Failed to open video for camera {camera_number}", level="ERROR")
        videoCapture.release()
        return

    total_frames = int(videoCapture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(videoCapture.get(cv2.CAP_PROP_FPS))
    frame_w = int(videoCapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(videoCapture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(args.start_frame))
    if start_frame > 0:
        videoCapture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    max_frames = None if args.max_frames is None else max(0, int(args.max_frames))

    detections_by_frame: Dict[int, Optional[Tuple[int, int]]] = {}
    detection_details: Dict[int, Dict[str, Any]] = {}
    candidate_stats = init_candidate_stats()
    false_positive_risk = init_false_positive_risk()
    stats = {
        "frames_read": 0,
        "frames_with_detection": 0,
        "frames_without_detection": 0,
        "frames_with_ball_candidates": 0,
        "ball_candidates_total": 0,
        "ball_candidates_after_conf": 0,
        "triangulation_points_outside_frame": 0,
        "detection_conf_sum": 0.0,
        "detection_conf_min": None,
        "detection_conf_max": None,
        "bbox_area_sum": 0.0,
    }

    detection_mode_text = (
        "distorted-frame detect + undistort-point for triangulation"
        if DETECT_ON_DISTORTED
        else "undistorted-cropped detect + ROI offset for triangulation"
    )
    log(f"Detection mode: {detection_mode_text}")
    log(
        f"Video metadata | fps={fps:.3f} | size=({frame_w}x{frame_h}) | "
        f"frame_range={start_frame}->{max(0, total_frames - 1)} | max_frames={max_frames} "
        f"| log_every={max(1, LOG_EVERY_N_FRAMES)} frames"
    )
    log("ROI ignore mode: disabled (no manual region selection).")
    log(
        f"Detector config | mode={args.detector_mode} | yolo_conf={float(args.yolo_conf):.2f} "
        f"| sahi_preset={args.sahi_preset} | sahi_conf={float(args.sahi_conf):.2f} "
        f"| class_id={ball_class_id} | device={args.device} | verbose_per_frame={VERBOSE_FRAME_LOG}"
    )

    while True:
        if max_frames is not None and stats["frames_read"] >= max_frames:
            break
        frame_idx = int(videoCapture.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = videoCapture.read()
        if not ret:
            break
        stats["frames_read"] += 1

        frame_for_detection = frame if DETECT_ON_DISTORTED else undistorted(frame, cameraInfo)

        if args.detector_mode == "yolo":
            result = apply_yolo_model(frame_for_detection, model, ball_class_id, args)
        elif args.detector_mode == "sahi":
            result = apply_sahi_model(frame_for_detection, sahi_detector, ball_class_id, args)
        else:
            result = apply_compare_model(frame_for_detection, model, sahi_detector, ball_class_id, args)

        stats["ball_candidates_total"] += int(result.get("total_ball_candidates", 0))
        stats["ball_candidates_after_conf"] += int(result.get("candidates_after_conf", 0))
        if int(result.get("total_ball_candidates", 0)) > 0:
            stats["frames_with_ball_candidates"] += 1
        update_candidate_diagnostics(frame_idx, result, candidate_stats, false_positive_risk)

        detection_point = result.get("detection_point")
        point_for_triangulation = to_triangulation_point(
            detection_point, cameraInfo, detected_on_distorted=DETECT_ON_DISTORTED
        )
        detections_by_frame[frame_idx] = point_for_triangulation
        detection_details[frame_idx] = detection_detail(frame_idx, result, point_for_triangulation, args)

        if detection_point is not None:
            x1, y1, x2, y2 = [int(v) for v in result.get("bbox_xyxy", [-1, -1, -1, -1])]
            best_conf = float(result.get("confidence", -1.0))
            stats["frames_with_detection"] += 1
            stats["detection_conf_sum"] += best_conf
            stats["detection_conf_min"] = (
                best_conf if stats["detection_conf_min"] is None else min(float(stats["detection_conf_min"]), best_conf)
            )
            stats["detection_conf_max"] = (
                best_conf if stats["detection_conf_max"] is None else max(float(stats["detection_conf_max"]), best_conf)
            )
            stats["bbox_area_sum"] += float(max(0, x2 - x1) * max(0, y2 - y1))

            if point_for_triangulation is not None:
                tx, ty = point_for_triangulation
                if tx < 0 or ty < 0 or tx >= frame_w or ty >= frame_h:
                    stats["triangulation_points_outside_frame"] += 1

            if VERBOSE_FRAME_LOG:
                log(
                    f"Frame {frame_idx}: detector={result.get('detector_name')} detection={detection_point} "
                    f"conf={best_conf:.3f} triangulation_point={point_for_triangulation} "
                    f"candidates={result.get('total_ball_candidates')}/{result.get('candidates_after_conf')}"
                )
        else:
            stats["frames_without_detection"] += 1
            if VERBOSE_FRAME_LOG:
                log(
                    f"Frame {frame_idx}: no detection "
                    f"(candidates={result.get('total_ball_candidates')}, after_conf={result.get('candidates_after_conf')})",
                    level="DEBUG",
                )

        if (not VERBOSE_FRAME_LOG) and stats["frames_read"] % max(1, LOG_EVERY_N_FRAMES) == 0:
            det_rate = stats["frames_with_detection"] / float(max(1, stats["frames_read"]))
            log(
                f"Progress frame={frame_idx} | processed={stats['frames_read']} "
                f"| detections={stats['frames_with_detection']} ({det_rate:.2%})"
            )

    videoCapture.release()
    cv2.destroyAllWindows()

    last_frame = max(detections_by_frame.keys()) if detections_by_frame else start_frame - 1
    detected_count = sum(1 for p in detections_by_frame.values() if p is not None)
    avg_conf = (
        stats["detection_conf_sum"] / float(max(1, stats["frames_with_detection"]))
        if stats["frames_with_detection"] > 0
        else 0.0
    )
    avg_bbox_area = (
        stats["bbox_area_sum"] / float(max(1, stats["frames_with_detection"]))
        if stats["frames_with_detection"] > 0
        else 0.0
    )
    detection_rate = detected_count / float(max(1, len(detections_by_frame)))

    summary = {
        "camera_number": int(camera_number),
        "video_path": str(video_path),
        "video_name": os.path.basename(video_path),
        "mode_detect_on_distorted": bool(DETECT_ON_DISTORTED),
        "detector_mode": str(args.detector_mode),
        "detector_config": detector_config(args),
        "frames_total_saved": int(len(detections_by_frame)),
        "frames_with_detection": int(detected_count),
        "detection_rate": float(detection_rate),
        "frames_without_detection": int(stats["frames_without_detection"]),
        "frames_with_ball_candidates": int(stats["frames_with_ball_candidates"]),
        "ball_candidates_total": int(stats["ball_candidates_total"]),
        "ball_candidates_after_conf": int(stats["ball_candidates_after_conf"]),
        "detection_conf_min": None if stats["detection_conf_min"] is None else float(stats["detection_conf_min"]),
        "detection_conf_max": None if stats["detection_conf_max"] is None else float(stats["detection_conf_max"]),
        "detection_conf_avg": float(avg_conf),
        "bbox_area_avg": float(avg_bbox_area),
        "triangulation_points_outside_frame": int(stats["triangulation_points_outside_frame"]),
        "frame_size": [int(frame_w), int(frame_h)],
        "fps": float(fps),
        "start_frame": int(start_frame),
        "max_frames": None if max_frames is None else int(max_frames),
        "candidate_stats": candidate_stats,
        "false_positive_risk": false_positive_risk,
        "sahi_runtime_stats": sahi_detector.get_stats() if sahi_detector is not None and hasattr(sahi_detector, "get_stats") else {},
    }

    payload = {
        "camera_number": camera_number,
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "frame_range": [start_frame, last_frame],
        "detections": detections_by_frame,
        "detection_details": detection_details,
        "meta": summary,
    }

    log(
        f"Process finished for camera {camera_number} | frames={len(detections_by_frame)} | "
        f"detections={detected_count} ({detection_rate:.2%})"
    )
    log(
        f"Detection summary | conf(min/avg/max)="
        f"{summary['detection_conf_min']}/{summary['detection_conf_avg']:.3f}/{summary['detection_conf_max']} "
        f"| avg_bbox_area={summary['bbox_area_avg']:.1f} "
        f"| out_of_frame_for_triangulation={summary['triangulation_points_outside_frame']}"
    )

    if args.save is None:
        confirm = input("Save detections to file? (y/n): ").strip().lower()
        should_save = confirm == "y"
    else:
        should_save = bool(int(args.save))

    if should_save:
        save_detections(payload, output_file)
        log(f"Detections saved to: {output_file}")
        if SAVE_RUN_REPORT:
            report_path = output_file.replace(".pkl", "_report.json")
            with open(report_path, "w", encoding="utf-8") as rf:
                json.dump(summary, rf, indent=2)
            log(f"Detection report saved to: {report_path}")
    else:
        log("Detections discarded.")


def resolve_camera(args: argparse.Namespace) -> int:
    if args.camera is not None:
        camera_number = int(args.camera)
    else:
        camera_number = int(input(f"Enter camera number {VALID_CAMERA_NUMBERS}: "))
    while camera_number not in VALID_CAMERA_NUMBERS:
        camera_number = int(input(f"[INVALID INPUT] Enter camera number {VALID_CAMERA_NUMBERS}: "))
    return camera_number


def dry_run_config(camera_number: int, args: argparse.Namespace) -> None:
    video_path = find_video_file(camera_number)
    output_path = build_output_path(camera_number, video_path or f"cam{camera_number}.mp4", args, create_dir=False)
    payload = {
        "camera_number": int(camera_number),
        "video_path": video_path,
        "intended_output_file": output_path,
        "weight_path": DEFAULT_WEIGHT_PATH,
        "detector_mode": str(args.detector_mode),
        "detector_config": detector_config(args),
        "sahi_detector_import_available": bool(sahi_import_available()),
        "will_load_yolo_weights": False,
        "will_open_video": False,
        "will_process_frames": False,
        "will_save_pkl": False,
    }
    print(json.dumps(payload, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save per-frame ball detections for one camera.")
    parser.add_argument("--camera", type=int, default=None, help="Camera number. If omitted, prompt interactively.")
    parser.add_argument("--save", type=int, choices=[0, 1], default=None, help="1: save PKL, 0: discard, omitted: prompt.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional maximum frames to process.")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame index to start processing.")
    parser.add_argument("--detector-mode", choices=["yolo", "sahi", "compare"], default="yolo")
    parser.add_argument("--dry-run-config", type=int, choices=[0, 1], default=0)

    parser.add_argument("--yolo-imgsz", type=int, default=0, help="YOLO imgsz. 0 keeps model default.")
    parser.add_argument("--yolo-conf", type=float, default=0.2)

    parser.add_argument("--sahi-preset", default="2x2")
    parser.add_argument("--sahi-conf", type=float, default=0.2)
    parser.add_argument("--sahi-nms-iou", type=float, default=0.50)
    parser.add_argument("--sahi-tile-size", type=int, default=1920)
    parser.add_argument("--sahi-overlap", type=float, default=0.05)
    parser.add_argument("--sahi-imgsz", type=int, default=720)
    parser.add_argument("--sahi-full-frame-imgsz", type=int, default=0)
    parser.add_argument("--sahi-max-batch-size", type=int, default=32)

    parser.add_argument(
        "--compare-selection",
        choices=["best_conf", "prefer_sahi", "prefer_yolo", "sahi_if_present"],
        default="best_conf",
    )
    parser.add_argument("--output-file", default="")
    parser.add_argument("--output-suffix", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_number = resolve_camera(args)

    if bool(int(args.dry_run_config)):
        dry_run_config(camera_number, args)
        return

    if args.detector_mode in {"sahi", "compare"} and not sahi_import_available():
        raise ImportError("SAHI detector requested, but sahi_detector.py is not importable.")

    args.device = get_device()
    model = load_yolo_model(DEFAULT_WEIGHT_PATH)
    ball_class_id = infer_ball_class_id(model)
    log(f"Using class ID {ball_class_id} for '{BALL_CLASS_NAME}'.")

    process_full_video(camera_number, model, ball_class_id, args)


if __name__ == "__main__":
    main()
