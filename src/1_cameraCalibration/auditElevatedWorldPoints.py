from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(CALIB_DIR) not in sys.path:
    sys.path.append(str(CALIB_DIR))

from utils.config import PATH_CALIBRATION_MATRIX  # type: ignore
from utils.utils import load_pickle, take_info_camera  # type: ignore
from utilsCameraCalibration.utilsSelectPoints import (  # type: ignore
    FIELD_L,
    FIELD_W,
    GOAL_TOP_HEIGHT_M,
    GOAL_Y_BOT,
    GOAL_Y_TOP,
    WORLD_POINTS_ORDER,
)


ELEVATED_IDS = [8, 9, 22, 23]
OUT_JSON = ROOT / "data" / "diagnostics" / "elevated_world_points_audit.json"
OUT_TXT = ROOT / "data" / "diagnostics" / "elevated_world_points_audit.txt"


def import_extrinsics() -> Any:
    path = CALIB_DIR / "extrinsics.py"
    spec = importlib.util.spec_from_file_location("audit_extrinsics_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def as_float_list(values: Any) -> List[float]:
    return [float(v) for v in values]


def world_points_by_id() -> Dict[int, np.ndarray]:
    return {idx + 1: np.asarray(pt, dtype=np.float32) for idx, pt in enumerate(WORLD_POINTS_ORDER)}


def per_camera_reprojection(extrinsics: Any, camera_number: int) -> Dict[str, Any]:
    world_points, image_points, point_ids, skipped = extrinsics.get_correspondences(camera_number)
    if world_points is None or image_points is None:
        return {"available": False, "skipped_ids": skipped}

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)
    if camera_info is None:
        return {"available": False, "skipped_ids": skipped, "error": "camera_info_missing"}

    camera_matrix = np.asarray(camera_info.mtx, dtype=np.float32)
    distortion = np.asarray(camera_info.dist, dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(world_points, image_points, camera_matrix, distortion)
    if not ok:
        return {"available": False, "skipped_ids": skipped, "error": "solvePnP_failed"}

    projected, _ = cv2.projectPoints(world_points, rvec, tvec, camera_matrix, distortion)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(projected - image_points, axis=1)
    per_point = {}
    for idx, pid in enumerate(point_ids):
        if int(pid) not in ELEVATED_IDS:
            continue
        per_point[str(pid)] = {
            "image_point": as_float_list(image_points[idx]),
            "projected_point": as_float_list(projected[idx]),
            "error_px": float(errors[idx]),
            "world_point": as_float_list(world_points[idx]),
        }
    return {
        "available": True,
        "skipped_ids": [int(pid) for pid in skipped],
        "point_ids_used": [int(pid) for pid in point_ids],
        "mean_error_px": float(errors.mean()),
        "rms_error_px": float(np.sqrt(np.mean(errors**2))),
        "max_error_px": float(errors.max()),
        "elevated_points": per_point,
    }


def manual_points(extrinsics: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for cam_key in ("cam1", "cam2"):
        cam_points = extrinsics.MANUAL_POINTS_JSON.get(cam_key, {})
        out[cam_key] = {str(pid): cam_points.get(str(pid)) for pid in ELEVATED_IDS}
    return out


def main() -> None:
    extrinsics = import_extrinsics()
    world_by_id = world_points_by_id()
    elevated_world = {str(pid): as_float_list(world_by_id[pid]) for pid in ELEVATED_IDS}
    z_is_2_1 = {
        str(pid): bool(math.isclose(float(world_by_id[pid][2]), 2.1, rel_tol=0.0, abs_tol=1e-6))
        for pid in ELEVATED_IDS
    }
    report = {
        "world_points_order_units": "meters",
        "geometry": {
            "field_length_m": float(FIELD_L),
            "field_width_m": float(FIELD_W),
            "goal_y_top_m": float(GOAL_Y_TOP),
            "goal_y_bottom_m": float(GOAL_Y_BOT),
            "goal_top_height_m": float(GOAL_TOP_HEIGHT_M),
        },
        "elevated_world_points": elevated_world,
        "z_equals_2_1": z_is_2_1,
        "manual_2d_points": manual_points(extrinsics),
        "extrinsics": {
            "uses_manual_points": bool(extrinsics.USE_MANUAL_POINTS),
            "removed_point_ids": sorted(int(pid) for pid in extrinsics.REMOVED_POINT_IDS),
            "undistorted_flag_default_in_main": False,
            "image_point_space": "raw_distorted_image_coordinates",
            "camera_matrix": "camera_info.mtx",
            "distortion_coefficients_passed": True,
        },
        "reprojection": {
            "cam1": per_camera_reprojection(extrinsics, 1),
            "cam2": per_camera_reprojection(extrinsics, 2),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "Elevated World Points Audit",
        f"WORLD_POINTS_ORDER units: {report['world_points_order_units']}",
        f"Goal top height constant: {GOAL_TOP_HEIGHT_M}",
        "Elevated world points:",
        json.dumps(elevated_world, indent=2),
        "Z equals 2.1:",
        json.dumps(z_is_2_1, indent=2),
        "Manual 2D points:",
        json.dumps(report["manual_2d_points"], indent=2),
        "Reprojection elevated points:",
        json.dumps(report["reprojection"], indent=2),
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ELEVATED-AUDIT] wrote {OUT_JSON}")
    print(f"[ELEVATED-AUDIT] wrote {OUT_TXT}")
    print(json.dumps({"elevated_world_points": elevated_world, "z_equals_2_1": z_is_2_1}, indent=2))


if __name__ == "__main__":
    main()
