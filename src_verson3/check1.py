"""
Check a video's true resolution (W x H) and scale an intrinsic matrix K that was
defined for a reference resolution of 3840x2160.

Usage:
  python scale_k_from_video.py --video /path/to/video.mp4
  python scale_k_from_video.py --video /path/to/video.mp4 --K "1812.48,0,1920;0,2472.02,1080;0,0,1"
  python scale_k_from_video.py --video /path/to/video.mp4 --K-json /path/to/K.json

K.json format example:
{
  "K": [[1812.48, 0, 1920], [0, 2472.02, 1080], [0, 0, 1]]
}
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


REF_W, REF_H = 3840, 2160


def read_video_resolution(video_path: str) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) else 0.0

    # Some containers/codecs may return 0 for width/height via CAP_PROP.
    # Fallback: read first frame.
    if w <= 0 or h <= 0:
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Could not read frames from: {video_path}")
        h, w = frame.shape[:2]

    cap.release()
    return w, h, fps


def parse_k_string(k_str: str) -> np.ndarray:
    """
    Parse K from a string like:
      "1812.48,0,1920;0,2472.02,1080;0,0,1"
    """
    rows = k_str.strip().split(";")
    if len(rows) != 3:
        raise ValueError("K string must have 3 rows separated by ';'")
    mat = []
    for r in rows:
        vals = [float(x) for x in r.split(",")]
        if len(vals) != 3:
            raise ValueError("Each row must have 3 comma-separated values")
        mat.append(vals)
    K = np.array(mat, dtype=np.float64)
    return K


def load_k_from_json(json_path: str) -> np.ndarray:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if "K" not in data:
        raise ValueError('JSON must contain key "K"')
    K = np.array(data["K"], dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError("K must be a 3x3 matrix")
    return K


def scale_k(K_ref: np.ndarray, w: int, h: int, ref_w: int = REF_W, ref_h: int = REF_H) -> tuple[np.ndarray, float, float]:
    """
    Scale K from reference resolution (ref_w, ref_h) to actual video (w, h).
    """
    scale_x = w / ref_w
    scale_y = h / ref_h

    K_scaled = K_ref.copy().astype(np.float64)
    K_scaled[0, 0] *= scale_x  # fx
    K_scaled[1, 1] *= scale_y  # fy
    K_scaled[0, 2] *= scale_x  # cx
    K_scaled[1, 2] *= scale_y  # cy

    return K_scaled, scale_x, scale_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"data\videos\cam_1.mp4", help="Path to input video")
    ap.add_argument(
        "--K",
        default=None,
        help='Optional K as string: "fx,0,cx;0,fy,cy;0,0,1" (reference 3840x2160)',
    )
    ap.add_argument("--K-json", default=None, help="Optional path to JSON containing K (reference 3840x2160)")
    args = ap.parse_args()

    # Default K (based on your Hikvision 4mm FOV at 3840x2160)
    # Replace if you already have your own K.
    K_ref = np.array([[1812.48, 0.0, 1920.0],
                      [0.0, 2472.02, 1080.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)

    if args.K and args.K_json:
        raise ValueError("Use only one of --K or --K-json (not both).")

    if args.K:
        K_ref = parse_k_string(args.K)
    elif args.K_json:
        K_ref = load_k_from_json(args.K_json)

    w, h, fps = read_video_resolution(args.video)

    print(f"Video: {args.video}")
    print(f"Detected resolution: {w} x {h}  (fps={fps:.3f})")
    print(f"Reference resolution: {REF_W} x {REF_H}")

    if (w, h) == (REF_W, REF_H):
        print("✅ Video matches reference resolution. K does not need scaling.")
        print("K_ref:\n", K_ref)
        return

    K_scaled, sx, sy = scale_k(K_ref, w, h)
    print(f"Scale factors: scale_x={sx:.6f}, scale_y={sy:.6f}")
    print("K_ref:\n", K_ref)
    print("K_scaled:\n", K_scaled)

    # Also print a JSON snippet you can paste into configs
    out = {"video_resolution": [w, h], "reference_resolution": [REF_W, REF_H], "scale": [sx, sy], "K_scaled": K_scaled.tolist()}
    print("\nPasteable JSON:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
