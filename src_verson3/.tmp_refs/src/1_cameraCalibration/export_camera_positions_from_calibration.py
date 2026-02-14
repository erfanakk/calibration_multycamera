import importlib.util
import json
import os
import sys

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

from utils.config import PATH_CALIBRATION_MATRIX, PATH_CAMERA_POS, VALID_CAMERA_NUMBERS
from utils.utils import load_pickle, take_info_camera


def normalize_vector(v):
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        return v
    return v / n


def read_existing_field_corners(camera_pos_path):
    if not os.path.exists(camera_pos_path):
        return []
    try:
        with open(camera_pos_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        corners = old.get("field_corners", [])
        return corners if isinstance(corners, list) else []
    except Exception:
        return []


def main():
    cameras = load_pickle(PATH_CALIBRATION_MATRIX)

    output = {
        "camera_positions": {},
        "camera_directions": {},
        "field_corners": read_existing_field_corners(PATH_CAMERA_POS),
    }

    for cam_id in VALID_CAMERA_NUMBERS:
        cam, _ = take_info_camera(cam_id, cameras)
        if cam is None:
            print(f"[WARN] Camera {cam_id} not found in calibration.pkl")
            continue

        extrinsic = getattr(cam, "extrinsic_matrix", None)
        if extrinsic is None:
            print(f"[WARN] Camera {cam_id} missing extrinsic_matrix")
            continue

        E = np.asarray(extrinsic, dtype=float)
        if E.shape != (4, 4):
            print(f"[WARN] Camera {cam_id} extrinsic shape is {E.shape}, expected (4,4)")
            continue

        R = E[:3, :3]
        t = E[:3, 3]
        forward = normalize_vector(R @ np.array([0.0, 0.0, 1.0], dtype=float))

        output["camera_positions"][str(cam_id)] = [float(x) for x in t]
        output["camera_directions"][str(cam_id)] = [float(x) for x in forward]

    os.makedirs(os.path.dirname(PATH_CAMERA_POS), exist_ok=True)
    with open(PATH_CAMERA_POS, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print(f"[INFO] Wrote camera positions from calibration to: {PATH_CAMERA_POS}")
    print(f"[INFO] Cameras written: {sorted(output['camera_positions'].keys())}")
    print(f"[INFO] field_corners count: {len(output['field_corners'])}")


if __name__ == "__main__":
    main()
