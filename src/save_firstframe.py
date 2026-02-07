import os
import argparse
import cv2


def default_output_path(video_path):
    base, _ = os.path.splitext(video_path)
    return f"{base}_firstframe.jpg"


def save_first_frame(video_path, output_path=None):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError("Could not read first frame from video.")

    if output_path is None:
        output_path = default_output_path(video_path)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if not cv2.imwrite(output_path, frame):
        raise RuntimeError(f"Failed to save frame to: {output_path}")

    return os.path.abspath(output_path)


def main():
    parser = argparse.ArgumentParser(description="Save the first frame of a video.")
    parser.add_argument("--video",default=r"data\videos\cam_2.mp4", help="Path to video file")
    parser.add_argument("--out", default=r"data\images\distorted\cam_2.jpg", help="Output image path (optional)")
    args = parser.parse_args()

    video_path = args.video
    if not video_path:
        video_path = input("Enter video path: ").strip().strip('"')

    saved_path = save_first_frame(video_path, args.out)
    print(f"Saved first frame to: {saved_path}")


if __name__ == "__main__":
    main()
