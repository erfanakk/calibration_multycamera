#instrices.py
import os
import sys
import numpy as np
from cameraInfo import *

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *

# === YOUR CAMERA SPECS ===
IMAGE_W = 3840
IMAGE_H = 2160
HFOV_DEG = 93.3
VFOV_DEG = 47.2

# Your cameras
CAMERA_NUMBERS = [1, 2]   # adjust if you use different ids


def build_K_from_fov(w, h, hfov_deg, vfov_deg):
    fx = (w / 2.0) / np.tan(np.deg2rad(hfov_deg / 2.0))
    fy = (h / 2.0) / np.tan(np.deg2rad(vfov_deg / 2.0))
    cx = w / 2.0
    cy = h / 2.0
    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)
    return K


def init_intrinsics_no_chessboard():
    K = build_K_from_fov(IMAGE_W, IMAGE_H, HFOV_DEG, VFOV_DEG)

    camera_infos = []
    for cam_id in CAMERA_NUMBERS:
        cam = CameraInfo(cam_id)
        cam.mtx = K.copy()

        # OpenCV distortion shape is usually (1,5) or (5,1)
        cam.dist = np.zeros((5, 1), dtype=np.float32)

        cam.newcameramtx = cam.mtx.copy()
        cam.roi = (0, 0, IMAGE_W, IMAGE_H)

        # no chessboard points
        cam.objpoints = []
        cam.imgpoints = []

        camera_infos.append(cam)

    save_pickle(camera_infos, PATH_CALIBRATION_MATRIX)
    print("Saved intrinsics (no chessboard) to:", PATH_CALIBRATION_MATRIX)
    print("K =\n", K)
    print("dist = zeros")


if __name__ == "__main__":
    init_intrinsics_no_chessboard()
