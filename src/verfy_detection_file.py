import pickle
from pathlib import Path
import cv2

# Path to the .pkl file to inspect
pkl_file_path = Path(r"data\detections\detections\3D_detections\points_3d_full_video.pkl")

video_file_path = None
output_frames_dir = Path("anotation_fram")

def print_detections_summary(detections, sample_count=5):
    if not isinstance(detections, dict):
        print(f"'detections' is not a dict. Found: {type(detections)}")
        return

    if not detections:
        print("detections: empty")
        return

    frame_keys = sorted(detections.keys())
    non_none_frames = [f for f in frame_keys if detections.get(f) is not None]

    print("\nDetections summary:")
    print(f"- total frames in dict: {len(frame_keys)}")
    print(f"- frame range in dict: {frame_keys[0]} -> {frame_keys[-1]}")
    print(f"- frames with detection: {len(non_none_frames)}")

    if non_none_frames:
        print(f"- first detected frame: {non_none_frames[0]} -> {detections[non_none_frames[0]]}")
        print(f"- last detected frame: {non_none_frames[-1]} -> {detections[non_none_frames[-1]]}")
        print(f"- sample detected frames (up to {sample_count}):")
        for frame in non_none_frames[:sample_count]:
            print(f"  frame {frame}: {detections[frame]}")


def extract_sample_frame_points(payload, sample_count=5):
    if not isinstance(payload, dict):
        return {}

    detections = payload.get("detections")
    if not isinstance(detections, dict):
        return {}

    frame_points = {}
    for frame_idx in sorted(detections.keys()):
        point = detections.get(frame_idx)
        if point is None:
            continue

        if not isinstance(point, (tuple, list)) or len(point) < 2:
            continue

        try:
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            frame_points[int(frame_idx)] = (x, y)
        except (TypeError, ValueError):
            continue

        if len(frame_points) >= sample_count:
            break

    return frame_points


def inspect_pickle_file(file_path):
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    with open(file_path, "rb") as file:
        data = pickle.load(file)

    print(f"File: {file_path}")
    print(f"Top-level type: {type(data)}")

    if isinstance(data, dict):
        print(f"Top-level keys: {list(data.keys())}")

        for key, value in data.items():
            if key == "detections":
                continue
            print(f"- {key}: {value}")

        if "detections" in data:
            print_detections_summary(data["detections"])
    else:
        print(f"Content preview: {repr(data)[:500]}")

    return data


def save_annotated_frames(video_path, frame_points, output_dir):
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return

    if not frame_points:
        print("No frame points provided.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    print(f"\nAnnotating frames from: {video_path}")
    print(f"Saving outputs to: {output_dir}")

    for frame_idx in sorted(frame_points.keys()):
        x, y = frame_points[frame_idx]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"[WARN] Could not read frame {frame_idx}")
            continue

        h, w = frame.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            print(f"[WARN] Point {(x, y)} for frame {frame_idx} is outside frame size ({w}, {h})")

        # Red dot for detection point
        cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
        cv2.circle(frame, (x, y), 14, (255, 255, 255), 2)

        label = f"frame {frame_idx}: ({x}, {y})"
        cv2.putText(frame, label, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

        out_file = output_dir / f"frame_{frame_idx:04d}.jpg"
        cv2.imwrite(str(out_file), frame)
        print(f"Saved: {out_file}")

    cap.release()


if __name__ == "__main__":
    payload = inspect_pickle_file(pkl_file_path)
    sample_points = extract_sample_frame_points(payload, sample_count=5)
    save_annotated_frames(video_file_path, sample_points, output_frames_dir)
