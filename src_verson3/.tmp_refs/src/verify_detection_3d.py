import argparse
import os
import pickle

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate a video with ball height (Z) from a 3D tracking file."
    )
    parser.add_argument(
        "--video-path",
        default=r"data\videos\cam_1.mp4",
        help="Input video path",
    )
    parser.add_argument(
        "--tracking3d-path",
        default=r"data\detections\detections\3D_detections\points_3d_full_video.pkl",
        help="3D tracking .pkl path",
    )
    parser.add_argument(
        "--output-path",
        default=r"data\detections\detections\3D_detections\cam_1_height_annotated.mp4",
        help="Output annotated video path",
    )
    parser.add_argument(
        "--frame-shift",
        type=int,
        default=0,
        help="Optional frame shift applied when reading 3D data: z_frame = video_frame + frame_shift",
    )
    parser.add_argument(
        "--clamp-negative-z",
        action="store_true",
        help="Clamp negative height to 0 before drawing text",
    )
    return parser.parse_args()


def first_valid_3d_point(value):
    if isinstance(value, np.ndarray):
        p = np.asarray(value, dtype=float).reshape(-1)
        if p.size >= 3 and np.all(np.isfinite(p[:3])):
            return p[:3]
        return None

    if isinstance(value, dict):
        if all(k in value for k in ("x", "y", "z")):
            try:
                p = np.array([float(value["x"]), float(value["y"]), float(value["z"])], dtype=float)
                if np.all(np.isfinite(p)):
                    return p
            except (TypeError, ValueError):
                return None
        return None

    if isinstance(value, (list, tuple)) and len(value) > 0:
        if isinstance(value[0], (list, tuple, np.ndarray)):
            for item in value:
                p = np.asarray(item, dtype=float).reshape(-1)
                if p.size >= 3 and np.all(np.isfinite(p[:3])):
                    return p[:3]
        p = np.asarray(value, dtype=float).reshape(-1)
        if p.size >= 3 and np.all(np.isfinite(p[:3])):
            return p[:3]
    return None


def load_3d_points_map(pkl_path):
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected dict in 3D file, got: {type(payload)}")

    points_by_frame = {}
    for k, v in payload.items():
        try:
            frame_idx = int(k)
        except (TypeError, ValueError):
            continue
        points_by_frame[frame_idx] = v
    return points_by_frame


def count_valid_3d_frames(points_by_frame):
    return sum(1 for v in points_by_frame.values() if first_valid_3d_point(v) is not None)


def ensure_parent_dir(path_value):
    parent = os.path.dirname(path_value)
    if parent:
        os.makedirs(parent, exist_ok=True)


def annotate_video_with_height(video_path, points3d_path, output_path, frame_shift=0, clamp_negative_z=False):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(points3d_path):
        raise FileNotFoundError(f"3D tracking file not found: {points3d_path}")

    points_by_frame = load_3d_points_map(points3d_path)
    valid_3d_frames = count_valid_3d_frames(points_by_frame)
    if valid_3d_frames == 0:
        print("[WARN] No valid 3D points found in the provided tracking file.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ensure_parent_dir(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    frame_idx = 0
    with_height = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        source_frame_idx = int(frame_idx + frame_shift)
        point3d = first_valid_3d_point(points_by_frame.get(source_frame_idx))

        if point3d is None:
            text = f"Frame {frame_idx} | Height (Z): N/A"
            text_color = (0, 0, 255)  # red
        else:
            z = float(point3d[2])
            if clamp_negative_z:
                z = max(0.0, z)
            text = f"Frame {frame_idx} | Height (Z): {z:.2f} m"
            text_color = (0, 255, 0)  # green
            with_height += 1

        cv2.putText(frame, text, (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2, cv2.LINE_AA)
        writer.write(frame)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"[INFO] Processed frame {frame_idx}/{max(0, total_frames - 1)}")

    cap.release()
    writer.release()

    print(f"[INFO] Input video: {video_path}")
    print(f"[INFO] 3D file: {points3d_path}")
    print(f"[INFO] Output video: {output_path}")
    print(f"[INFO] Frames written: {frame_idx}")
    print(f"[INFO] Frames with valid height: {with_height}")
    print(f"[INFO] Valid 3D frames in file: {valid_3d_frames}")
    print(f"[INFO] Frame shift used: {frame_shift}")
    print(f"[INFO] Clamp negative Z: {clamp_negative_z}")


def main():
    args = parse_args()
    annotate_video_with_height(
        video_path=args.video_path,
        points3d_path=args.tracking3d_path,
        output_path=args.output_path,
        frame_shift=args.frame_shift,
        clamp_negative_z=args.clamp_negative_z,
    )


if __name__ == "__main__":
    main()
