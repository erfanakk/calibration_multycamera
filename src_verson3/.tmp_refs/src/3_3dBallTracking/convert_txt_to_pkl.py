import argparse
import csv
import importlib.util
import os
import pickle
import sys

import cv2
import numpy as np

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

# Compatibility shim for pickles referencing module name "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.config import PATH_CALIBRATION_MATRIX, PATH_DETECTIONS_04
from utils.utils import load_pickle, take_info_camera


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TXT detections (bbox per frame) to repo detection PKL with undistorted center points."
    )
    parser.add_argument("--txt-path", default=r'data/txtfiles/cam_2_class0_predictions.txt', help="Path to TXT file (e.g., data/txtfiles/cam_1_class0_predictions.txt)")
    parser.add_argument("--camera-number", type=int, default=2, help="Camera number in calibration.pkl")
    parser.add_argument("--video-path", default=r"data\videos\cam_2.mp4", help="Video path saved in payload metadata")
    parser.add_argument("--out-name", default=None, help="Stem used in output file name. Default: video stem")
    parser.add_argument("--conf-th", type=float, default=0.1, help="Confidence threshold for keeping detection")
    parser.add_argument(
        "--dense-from-zero",
        action="store_true",
        help="If set, fills missing frames from 0..max_frame with None. Otherwise keeps only listed frame indices.",
    )
    return parser.parse_args()


def parse_nullable_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def undistort_point(u, v, cam_info):
    pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
    und = cv2.undistortPoints(
        pt,
        np.asarray(cam_info.mtx, dtype=np.float64),
        np.asarray(cam_info.dist, dtype=np.float64),
        P=np.asarray(cam_info.newcameramtx, dtype=np.float64),
    ).reshape(-1, 2)[0]
    if not np.all(np.isfinite(und)):
        return None
    return int(round(float(und[0]))), int(round(float(und[1])))


def load_camera_info(camera_number):
    cameras = load_pickle(PATH_CALIBRATION_MATRIX)
    cam_info, _ = take_info_camera(camera_number, cameras)
    if cam_info is None:
        raise RuntimeError(f"Camera {camera_number} not found in calibration: {PATH_CALIBRATION_MATRIX}")
    return cam_info


def convert_txt_to_detection_map(txt_path, cam_info, conf_th):
    detections = {}
    with open(txt_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            frame_val = parse_nullable_float(row.get("frame_index", row.get("frame", row_idx)))
            frame = int(round(frame_val)) if frame_val is not None else int(row_idx)

            cls_val = str(row.get("prediction_class_id", "")).strip().lower()
            if cls_val in {"none", "", "-1"}:
                detections[frame] = None
                continue

            conf = parse_nullable_float(row.get("confidence"))
            if conf is None or conf < conf_th:
                detections[frame] = None
                continue

            x1 = parse_nullable_float(row.get("bbox_x1"))
            y1 = parse_nullable_float(row.get("bbox_y1"))
            x2 = parse_nullable_float(row.get("bbox_x2"))
            y2 = parse_nullable_float(row.get("bbox_y2"))
            if None in (x1, y1, x2, y2):
                detections[frame] = None
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            detections[frame] = undistort_point(cx, cy, cam_info)

    if not detections:
        raise RuntimeError(f"No rows parsed from TXT: {txt_path}")
    return detections


def main():
    args = parse_args()
    txt_path = os.path.normpath(args.txt_path)
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"TXT file not found: {txt_path}")

    cam_info = load_camera_info(args.camera_number)
    detections = convert_txt_to_detection_map(txt_path, cam_info, args.conf_th)

    frame_keys = sorted(detections.keys())
    if args.dense_from_zero and frame_keys:
        max_frame = int(frame_keys[-1])
        detections = {f: detections.get(f, None) for f in range(0, max_frame + 1)}
        frame_keys = sorted(detections.keys())

    frame_range = [int(frame_keys[0]), int(frame_keys[-1])] if frame_keys else [0, 0]
    video_name = os.path.basename(args.video_path)
    out_name = args.out_name if args.out_name else os.path.splitext(video_name)[0]

    payload = {
        "camera_number": int(args.camera_number),
        "video_path": args.video_path,
        "video_name": video_name,
        "frame_range": frame_range,
        "detections": detections,
    }

    os.makedirs(PATH_DETECTIONS_04, exist_ok=True)
    out_path = os.path.join(PATH_DETECTIONS_04, f"detections_cam{args.camera_number}_{out_name}_full.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    n_frames = len(detections)
    n_det = sum(1 for v in detections.values() if v is not None)
    print(f"[INFO] Saved: {out_path}")
    print(f"[INFO] Frames: {n_frames} | Detections kept: {n_det} | conf_th={args.conf_th}")
    print(f"[INFO] Frame range: {frame_range[0]}..{frame_range[1]}")


if __name__ == "__main__":
    main()
