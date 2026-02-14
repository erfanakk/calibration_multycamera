#savedDetection.py
import os
import cv2
import sys
import torch
import pickle
import json
import importlib.util
import numpy as np
from ultralytics import YOLO

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *  # noqa: F403
from utils.config import *  # noqa: F403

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
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

CONFIDENCE = 0.25
BALL_CLASS_NAME = "ball"
BALL_CLASS_ID_FALLBACK = 0
DETECT_ON_DISTORTED = True
LOG_EVERY_N_FRAMES = int(os.environ.get("DETECTION_LOG_EVERY_N_FRAMES", "120"))
VERBOSE_FRAME_LOG = os.environ.get("DETECTION_VERBOSE_FRAME_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
SAVE_RUN_REPORT = os.environ.get("DETECTION_SAVE_REPORT", "1").strip().lower() in {"1", "true", "yes", "on"}

pathWeight = os.path.join(PATH_WEIGHT, "best_det2.pt")
cameraInfos = load_pickle(PATH_CALIBRATION_MATRIX)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def log(message, level="INFO"):
    print(f"[{level}] {message}")


def get_output_file(camera_number):
    # Use a single detections folder for both cameras now that both share the same YOLO pipeline.
    return PATH_DETECTIONS_04


def find_video_file(camera_number):
    candidates = [f"out{camera_number}.mp4", f"cam_{camera_number}.mp4", f"{camera_number}.mp4"]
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


def infer_ball_class_id(model_obj):
    names = None
    if hasattr(model_obj, "names"):
        names = model_obj.names
    elif hasattr(model_obj, "model") and hasattr(model_obj.model, "names"):
        names = model_obj.model.names

    if names is None:
        return BALL_CLASS_ID_FALLBACK

    if isinstance(names, dict):
        for cls_id, cls_name in names.items():
            if str(cls_name).lower() == BALL_CLASS_NAME:
                return int(cls_id)
    else:
        for cls_id, cls_name in enumerate(names):
            if str(cls_name).lower() == BALL_CLASS_NAME:
                return int(cls_id)

    return BALL_CLASS_ID_FALLBACK


def build_output_path(camera_number, video_path):
    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = get_output_file(camera_number)
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, f"detections_cam{camera_number}_{video_stem}_full.pkl")


def to_triangulation_point(point_xy, camera_info, detected_on_distorted):
    """
    Convert detection point to the coordinate system expected by triangulation:
    undistorted full-frame coordinates compatible with camera_info.newcameramtx.
    """
    if point_xy is None:
        return None

    x, y = point_xy
    if detected_on_distorted:
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        und = cv2.undistortPoints(pt, camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx)
        ux, uy = und.reshape(-1, 2)[0]
        return int(round(float(ux))), int(round(float(uy)))

    # If detection was done on undistorted-cropped frame, add ROI offset back.
    return int(x + camera_info.roi[0]), int(y + camera_info.roi[1])


def apply_model(frame, model, ball_class_id):
    """
    Runs YOLO on the original frame and returns the best ball detection
    (center + bbox) in native frame coordinates.
    """
    results = model.predict(frame, verbose=False, device=device, classes=[ball_class_id])

    detection_point = None
    x1, y1, x2, y2 = -1, -1, -1, -1
    best_conf = -1.0
    total_ball_candidates = 0
    candidates_after_conf = 0

    for box in results[0].boxes:
        cls_id = int(box.cls[0]) if box.cls is not None else BALL_CLASS_ID_FALLBACK
        if cls_id != ball_class_id:
            continue
        total_ball_candidates += 1

        conf = float(box.conf[0])
        if conf < CONFIDENCE:
            continue
        candidates_after_conf += 1

        bx1, by1, bx2, by2 = box.xyxy[0]
        bx1 = float(bx1)
        by1 = float(by1)
        bx2 = float(bx2)
        by2 = float(by2)

        x_center = (bx1 + bx2) / 2.0
        y_center = (by1 + by2) / 2.0
        if conf > best_conf:
            best_conf = conf
            detection_point = (int(x_center), int(y_center))
            x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)

    return (
        detection_point,
        x1,
        y1,
        x2,
        y2,
        best_conf,
        total_ball_candidates,
        candidates_after_conf,
    )


def save_detections(detections, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "wb") as f:
        pickle.dump(detections, f)


def process_full_video(camera_number, model, ball_class_id):
    video_path = find_video_file(camera_number)
    if video_path is None:
        log(f"Video file not found for camera {camera_number}", level="ERROR")
        return
    log(f"Using video: {video_path}")
    output_file = build_output_path(camera_number, video_path)

    cameraInfo, _ = take_info_camera(camera_number, cameraInfos)
    if cameraInfo is None:
        log(f"Camera calibration not found for camera {camera_number}", level="ERROR")
        return
    if getattr(cameraInfo, "mtx", None) is None or getattr(cameraInfo, "newcameramtx", None) is None:
        log(f"Camera {camera_number} calibration matrices are missing (mtx/newcameramtx).", level="ERROR")
        return
    if getattr(cameraInfo, "dist", None) is None:
        log(f"Camera {camera_number} distortion vector is missing.", level="ERROR")
        return

    videoCapture = cv2.VideoCapture(video_path)
    if not videoCapture.isOpened():
        log(f"Failed to open video for camera {camera_number}", level="ERROR")
        videoCapture.release()
        return

    total_frames = int(videoCapture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(videoCapture.get(cv2.CAP_PROP_FPS))
    frame_w = int(videoCapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(videoCapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detections_by_frame = {}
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
        f"frame_range=0->{max(0, total_frames - 1)} | log_every={max(1, LOG_EVERY_N_FRAMES)} frames"
    )
    log("ROI ignore mode: disabled (no manual region selection).")
    log(
        f"Detection config | conf_threshold={CONFIDENCE} | class_id={ball_class_id} "
        f"| device={device} | verbose_per_frame={VERBOSE_FRAME_LOG}"
    )

    while True:
        frame_idx = int(videoCapture.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = videoCapture.read()
        if not ret:
            break
        stats["frames_read"] += 1

        frame_for_detection = frame if DETECT_ON_DISTORTED else undistorted(frame, cameraInfo)

        (
            detection_point,
            x1,
            y1,
            x2,
            y2,
            best_conf,
            total_ball_candidates,
            candidates_after_conf,
        ) = apply_model(frame_for_detection, model, ball_class_id)
        stats["ball_candidates_total"] += int(total_ball_candidates)
        stats["ball_candidates_after_conf"] += int(candidates_after_conf)
        if total_ball_candidates > 0:
            stats["frames_with_ball_candidates"] += 1

        point_for_triangulation = to_triangulation_point(
            detection_point, cameraInfo, detected_on_distorted=DETECT_ON_DISTORTED
        )
        detections_by_frame[frame_idx] = point_for_triangulation

        if detection_point is not None:
            stats["frames_with_detection"] += 1
            stats["detection_conf_sum"] += float(best_conf)
            stats["detection_conf_min"] = (
                float(best_conf)
                if stats["detection_conf_min"] is None
                else min(float(stats["detection_conf_min"]), float(best_conf))
            )
            stats["detection_conf_max"] = (
                float(best_conf)
                if stats["detection_conf_max"] is None
                else max(float(stats["detection_conf_max"]), float(best_conf))
            )
            stats["bbox_area_sum"] += float(max(0, x2 - x1) * max(0, y2 - y1))

            cv2.rectangle(frame_for_detection, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame_for_detection, detection_point, 5, (0, 255, 0), -1)
            if point_for_triangulation is not None:
                tx, ty = point_for_triangulation
                if tx < 0 or ty < 0 or tx >= frame_w or ty >= frame_h:
                    stats["triangulation_points_outside_frame"] += 1

            if VERBOSE_FRAME_LOG:
                log(
                    f"Frame {frame_idx}: detection={detection_point} conf={best_conf:.3f} "
                    f"triangulation_point={point_for_triangulation} "
                    f"candidates={total_ball_candidates}/{candidates_after_conf}"
                )
        else:
            stats["frames_without_detection"] += 1
            if VERBOSE_FRAME_LOG:
                log(
                    f"Frame {frame_idx}: no detection "
                    f"(ball_candidates={total_ball_candidates}, after_conf={candidates_after_conf})",
                    level="DEBUG",
                )

        if (not VERBOSE_FRAME_LOG) and stats["frames_read"] % max(1, LOG_EVERY_N_FRAMES) == 0:
            det_rate = stats["frames_with_detection"] / float(max(1, stats["frames_read"]))
            log(
                f"Progress frame={frame_idx} | processed={stats['frames_read']}/{total_frames} "
                f"| detections={stats['frames_with_detection']} ({det_rate:.2%})"
            )
        # cv2.imshow("Frame", frame_for_detection)

        key = cv2.waitKey(10) & 0xFF
        if key == ord("s"):
            break

    videoCapture.release()
    cv2.destroyAllWindows()

    last_frame = max(detections_by_frame.keys()) if detections_by_frame else -1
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
        "frames_total_saved": int(len(detections_by_frame)),
        "frames_with_detection": int(detected_count),
        "detection_rate": float(detection_rate),
        "frames_without_detection": int(stats["frames_without_detection"]),
        "frames_with_ball_candidates": int(stats["frames_with_ball_candidates"]),
        "ball_candidates_total": int(stats["ball_candidates_total"]),
        "ball_candidates_after_conf": int(stats["ball_candidates_after_conf"]),
        "detection_conf_min": (
            None if stats["detection_conf_min"] is None else float(stats["detection_conf_min"])
        ),
        "detection_conf_max": (
            None if stats["detection_conf_max"] is None else float(stats["detection_conf_max"])
        ),
        "detection_conf_avg": float(avg_conf),
        "bbox_area_avg": float(avg_bbox_area),
        "triangulation_points_outside_frame": int(stats["triangulation_points_outside_frame"]),
        "frame_size": [int(frame_w), int(frame_h)],
        "fps": float(fps),
    }

    payload = {
        "camera_number": camera_number,
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "frame_range": [0, last_frame],
        "detections": detections_by_frame,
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
    confirm = input("Save detections to file? (y/n): ").strip().lower()
    if confirm == "y":
        save_detections(payload, output_file)
        log(f"Detections saved to: {output_file}")
        if SAVE_RUN_REPORT:
            report_path = output_file.replace(".pkl", "_report.json")
            with open(report_path, "w", encoding="utf-8") as rf:
                json.dump(summary, rf, indent=2)
            log(f"Detection report saved to: {report_path}")
    else:
        log("Detections discarded.")


if __name__ == "__main__":
    camera_number = int(input(f"Enter camera number {VALID_CAMERA_NUMBERS}: "))
    while camera_number not in VALID_CAMERA_NUMBERS:
        camera_number = int(input(f"[INVALID INPUT] Enter camera number {VALID_CAMERA_NUMBERS}: "))

    model = YOLO(pathWeight)

    ball_class_id = infer_ball_class_id(model)
    log(f"Using class ID {ball_class_id} for '{BALL_CLASS_NAME}'.")

    process_full_video(camera_number, model, ball_class_id)
