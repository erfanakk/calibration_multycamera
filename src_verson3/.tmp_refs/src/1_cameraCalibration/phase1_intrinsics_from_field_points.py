import os
import sys
import json
import cv2
import numpy as np

from cameraInfo import CameraInfo

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.config import PATH_JSON_DISTORTED, PATH_CALIBRATION_MATRIX, VALID_CAMERA_NUMBERS
from utils.utils import save_pickle


W, H = 3840, 2160  # your frame size


def make_initial_K():
    # simple reasonable guess (will be optimized)
    fx = fy = 2600.0
    cx, cy = W / 2.0, H / 2.0
    return np.array([[fx, 0, cx],
                     [0, fy, cy],
                     [0, 0, 1]], dtype=np.float64)


def reproj_error(obj, img, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - img, axis=1)
    return float(err.mean()), float(err.max())

def calibrate_one_camera(points_list):
    obj = np.array([p["world_coordinate"] for p in points_list], dtype=np.float32)
    img = np.array([p["image_coordinate"] for p in points_list], dtype=np.float32).reshape(-1, 1, 2)

    if len(obj) < 8:
        raise ValueError("Need at least ~8 good correspondences per camera.")

    objpoints = [obj]
    imgpoints = [img]

    K0 = make_initial_K()
    dist0 = np.zeros((5, 1), dtype=np.float64)

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS |
        cv2.CALIB_FIX_PRINCIPAL_POINT |   # keeps cx,cy at image center (stable)
        cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5
    )

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (W, H), K0, dist0, flags=flags
    )

    mean_err, max_err = reproj_error(obj, img.reshape(-1, 2), rvecs[0], tvecs[0], K, dist)
    return ret, K, dist, rvecs, tvecs, objpoints, imgpoints, mean_err, max_err


if __name__ == "__main__":
    with open(PATH_JSON_DISTORTED, "r") as f:
        data = json.load(f)

    cameras = []
    for cam_id in VALID_CAMERA_NUMBERS:
        cam_key = str(cam_id)
        if cam_key not in data:
            print(f"Camera {cam_id} not found in JSON, skipping.")
            continue

        pts = data[cam_key]["points"]
        ret, K, dist, rvecs, tvecs, objpoints, imgpoints, mean_err, max_err = calibrate_one_camera(pts)

        cam = CameraInfo(cam_id)
        cam.mtx = K
        cam.dist = dist
        cam.objpoints = objpoints
        cam.imgpoints = imgpoints
        cam.rvecs = rvecs
        cam.tvecs = tvecs

        # optional: new camera matrix
        cam.newcameramtx, cam.roi = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 1, (W, H))

        cameras.append(cam)

        print(f"\nCamera {cam_id}")
        print("K:\n", K)
        print("dist:", dist.ravel())
        print(f"reproj error mean={mean_err:.2f}px  max={max_err:.2f}px")

    save_pickle(cameras, PATH_CALIBRATION_MATRIX)
    print("\nSaved:", PATH_CALIBRATION_MATRIX)
