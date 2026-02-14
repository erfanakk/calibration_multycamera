from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

model_weight_yolo = Path(r"data\weights\best_det2.pt")
video_path = Path(r"data\videos\cam_2.mp4")
output_txt_path = Path(r"data\txtfiles\cam_2_class0_predictions.txt")

TARGET_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.1


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def frame_prediction_for_first_class(model, frame, device):
    """
    Returns (class_id, confidence, bbox_xyxy).
    If class 0 (first class) is not detected, returns (None, None, None).
    """

    results = model.predict(
        frame,
        verbose=False,
        device=device,
        conf=CONFIDENCE_THRESHOLD,
        classes=[TARGET_CLASS_ID],
    )

    if not results:
        return None, None, None

    result = results[0]
    if getattr(model, "task", None) == "classify":
        if result.probs is None:
            return None, None, None
        top1 = int(result.probs.top1)
        top1_conf = float(result.probs.top1conf)
        if top1 == TARGET_CLASS_ID:
            return TARGET_CLASS_ID, top1_conf, None
        return None, None, None

    if result.boxes is None or len(result.boxes) == 0:
        return None, None, None

    best_conf = None
    best_bbox = None
    for box in result.boxes:
        cls_id = int(box.cls[0]) if box.cls is not None else -1
        if cls_id != TARGET_CLASS_ID:
            continue

        conf = float(box.conf[0]) if box.conf is not None else 0.0
        if conf < CONFIDENCE_THRESHOLD:
            continue

        if best_conf is None or conf > best_conf:
            best_conf = conf
            x1, y1, x2, y2 = box.xyxy[0]
            best_bbox = (
                int(round(float(x1))),
                int(round(float(y1))),
                int(round(float(x2))),
                int(round(float(y2))),
            )

    if best_conf is None:
        return None, None, None

    return TARGET_CLASS_ID, best_conf, best_bbox


def run_video_inference(weights_path, input_video_path, txt_output_path):
    if not weights_path.exists():
        raise FileNotFoundError(f"Model file not found: {weights_path}")
    if not input_video_path.exists():
        raise FileNotFoundError(f"Video file not found: {input_video_path}")

    txt_output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    device = pick_device()
    print(f"Loaded YOLO task: {model.task}")

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Using device: {device}")
    print(f"Total frames: {total_frames}")
    print("No manual resize is applied. Frames are read and inferred at original resolution.")

    with open(txt_output_path, "w", encoding="utf-8") as f:
        f.write("frame_index,prediction_class_id,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2\n")

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            pred_class_id, confidence, bbox = frame_prediction_for_first_class(model, frame, device)
            if pred_class_id is None:
                f.write(f"{frame_idx},None,None,None,None,None,None\n")
            else:
                x1, y1, x2, y2 = bbox
                f.write(f"{frame_idx},{pred_class_id},{confidence:.6f},{x1},{y1},{x2},{y2}\n")

            if frame_idx % 50 == 0:
                print(f"Processed frame {frame_idx}/{max(0, total_frames - 1)}")

            frame_idx += 1

    cap.release()
    print(f"Saved predictions to: {txt_output_path}")
    print("Prediction value: 0 = first class (ball) detected, None = not detected.")


if __name__ == "__main__":
    run_video_inference(model_weight_yolo, video_path, output_txt_path)
