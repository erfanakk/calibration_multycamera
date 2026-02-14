"""
paramters.py

Two-camera futsal calibration with heavy verification output.
"""

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


# ============================================================
# 1) INPUTS
# ============================================================
CAM1 = {
    1: (1306, 230), 2: (1037, 305), 3: (1202, 322), 4: (874, 427), 5: (538, 545),
    6: (461, 499), 7: (862, 348), 8: (845, 240), 9: (631, 314), 10: (643, 420),
    11: (204, 614), 12: (317, 967), 13: (1363, 545), 14: (2131, 331), 15: (3773, 811),
    16: (3720, 996), 17: (3000, 720), 18: (2635, 941), 19: (1930, 1363), 20: (3240, 2030),
    21: (3497, 1550), 22: (3612, 1150), 23: (3718, 859), 24: (3655, 1169), 25: (-1, -1)
}

CAM2 = {
    1: (-1, -1), 2: (3391, 1572), 3: (1886, 1001), 4: (2609, 569), 5: (2959, 370),
    6: (3725, 586), 7: (3593, 1061), 8: (3662, 624), 9: (3713, 398), 10: (3686, 734),
    11: (3751, 427), 12: (2057, 122), 13: (1294, 374), 14: (278, 886), 15: (170, 629),
    16: (418, 482), 17: (490, 506), 18: (823, 346), 19: (1135, 216), 20: (979, 216),
    21: (787, 293), 22: (785, 187), 23: (576, 276), 24: (590, 391), 25: (1229, 134)
}

COURT = {
    1: (131, 125), 2: (132, 271), 3: (264, 271), 4: (262, 434), 5: (264, 620),
    6: (132, 621), 7: (132, 346), 8: (44, 346), 9: (44, 519), 10: (133, 518),
    11: (132, 760), 12: (647, 759), 13: (648, 409), 14: (647, 123), 15: (1197, 124),
    16: (1198, 264), 17: (1065, 264), 18: (1063, 414), 19: (1066, 616), 20: (1197, 616),
    21: (1196, 519), 22: (1290, 520), 23: (1288, 349), 24: (1198, 346), 25: (1197, 761),
}

IMG_W, IMG_H = 3840, 2160
HFOV_DEG = 93.3
VFOV_DEG = 47.2

GOAL_TOP_IDS = (8, 9, 22, 23)
GOAL_TOP_Z = 2.0

EXCLUDE_IDS_DEFAULT: Set[int] = set()

PNP_RANSAC_REPROJ_ERROR_PX = 25.0
PNP_RANSAC_ITERATIONS = 5000
PNP_RANSAC_CONFIDENCE = 0.999

BAD_POINT_MIN_THRESHOLD_PX = 30.0
BAD_POINT_FACTOR = 1.35


# ============================================================
# 2) LOGGING
# ============================================================
LOGGER = logging.getLogger("calibration_debug")


def configure_logging(log_path: Path, quiet_console: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(str(log_path), mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING if quiet_console else logging.INFO)
    console_handler.setFormatter(formatter)

    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)


# ============================================================
# 3) WORLD MODEL
# ============================================================
def build_world_points_45x25() -> Dict[int, Tuple[float, float, float]]:
    l_m, w_m = 45.0, 25.0
    half_l = l_m / 2.0
    half_w = w_m / 2.0

    box_depth = 7.0
    box_y_top = 7.0
    box_y_bot = 18.0
    box_y_mid = (box_y_top + box_y_bot) / 2.0

    goal_depth = 2.0
    goal_y_top = 11.0
    goal_y_bot = 14.0

    x_left = 0.0
    x_right = l_m
    x_mid = half_l
    x_box_l = box_depth
    x_box_r = l_m - box_depth
    x_goal_l_out = -goal_depth
    x_goal_r_out = l_m + goal_depth

    world = {
        1: (x_left, 0.0, 0.0), 14: (x_mid, 0.0, 0.0), 15: (x_right, 0.0, 0.0),
        11: (x_left, w_m, 0.0), 12: (x_mid, w_m, 0.0), 25: (x_right, w_m, 0.0),
        13: (x_mid, half_w, 0.0),
        2: (x_left, box_y_top, 0.0), 3: (x_box_l, box_y_top, 0.0), 4: (x_box_l, box_y_mid, 0.0),
        5: (x_box_l, box_y_bot, 0.0), 6: (x_left, box_y_bot, 0.0),
        7: (x_left, goal_y_top, 0.0), 10: (x_left, goal_y_bot, 0.0),
        8: (x_goal_l_out, goal_y_top, 0.0), 9: (x_goal_l_out, goal_y_bot, 0.0),
        16: (x_right, box_y_top, 0.0), 17: (x_box_r, box_y_top, 0.0), 18: (x_box_r, box_y_mid, 0.0),
        19: (x_box_r, box_y_bot, 0.0), 20: (x_right, box_y_bot, 0.0),
        24: (x_right, goal_y_top, 0.0), 21: (x_right, goal_y_bot, 0.0),
        23: (x_goal_r_out, goal_y_top, 0.0), 22: (x_goal_r_out, goal_y_bot, 0.0),
    }
    return world


def apply_goal_top_height(
    world: Dict[int, Tuple[float, float, float]],
    goal_top_ids: Tuple[int, ...] = GOAL_TOP_IDS,
    goal_top_z: float = GOAL_TOP_Z,
) -> Dict[int, Tuple[float, float, float]]:
    world_2 = dict(world)
    for pid in goal_top_ids:
        if pid not in world_2:
            raise ValueError(f"GOAL_TOP_ID {pid} not in world points")
        x_m, y_m, _ = world_2[pid]
        world_2[pid] = (x_m, y_m, goal_top_z)
    return world_2


# ============================================================
# 4) CAMERA INTRINSICS
# ============================================================
def k_from_fov(
    width: int = IMG_W,
    height: int = IMG_H,
    hfov_deg: float = HFOV_DEG,
    vfov_deg: float = VFOV_DEG,
) -> np.ndarray:
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    cx = width / 2.0
    cy = height / 2.0
    return np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


# ============================================================
# 5) PAIR BUILDERS
# ============================================================
def build_pairs_2d(
    src: Dict[int, Tuple[int, int]],
    dst: Dict[int, Tuple[int, int]],
    exclude_ids: Optional[Set[int]] = None,
):
    if exclude_ids is None:
        exclude_ids = set()

    src_pts, dst_pts, ids = [], [], []
    for pid, (u, v) in src.items():
        if pid in exclude_ids:
            continue
        if (u, v) == (-1, -1):
            continue
        if pid not in dst:
            continue

        src_pts.append([float(u), float(v)])
        dst_pts.append([float(dst[pid][0]), float(dst[pid][1])])
        ids.append(int(pid))

    return np.array(src_pts, np.float64), np.array(dst_pts, np.float64), ids


def build_pairs_3d(
    cam: Dict[int, Tuple[int, int]],
    world: Dict[int, Tuple[float, float, float]],
    exclude_ids: Optional[Set[int]] = None,
):
    if exclude_ids is None:
        exclude_ids = set()

    obj_pts, img_pts, ids = [], [], []
    for pid, (u, v) in cam.items():
        if pid in exclude_ids:
            continue
        if (u, v) == (-1, -1):
            continue
        if pid not in world:
            continue

        obj_pts.append(world[pid])
        img_pts.append([float(u), float(v)])
        ids.append(int(pid))

    return np.array(obj_pts, np.float64), np.array(img_pts, np.float64), ids


# ============================================================
# 6) HOMOGRAPHY + PNP + PROJECTION HELPERS
# ============================================================
def compute_homography(
    cam_pts: Dict[int, Tuple[int, int]],
    court_pts: Dict[int, Tuple[int, int]],
    ransac_px: float = 5.0,
    exclude_ids: Optional[Set[int]] = None,
):
    src, dst, ids = build_pairs_2d(cam_pts, court_pts, exclude_ids=exclude_ids)
    if len(ids) < 4:
        raise ValueError("Need >=4 correspondences for homography")

    h_mat, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if h_mat is None:
        raise RuntimeError("findHomography failed")

    if inlier_mask is None:
        inlier_bool = np.ones((len(ids),), dtype=bool)
    else:
        inlier_bool = inlier_mask.reshape(-1).astype(bool)

    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2).astype(np.float32), h_mat).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1)

    rows = []
    for i, pid in enumerate(ids):
        rows.append(
            {
                "id": int(pid),
                "src_uv": [float(src[i, 0]), float(src[i, 1])],
                "dst_court": [float(dst[i, 0]), float(dst[i, 1])],
                "mapped_court": [float(proj[i, 0]), float(proj[i, 1])],
                "error_px": float(err[i]),
                "inlier": bool(inlier_bool[i]),
            }
        )

    return {
        "H": h_mat,
        "ids": ids,
        "src": src,
        "dst": dst,
        "proj": proj,
        "err": err,
        "inlier_mask": inlier_bool,
        "inliers": int(np.sum(inlier_bool)),
        "rows": rows,
    }


def solve_pnp_robust(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    ransac_px: float = PNP_RANSAC_REPROJ_ERROR_PX,
    iterations: int = PNP_RANSAC_ITERATIONS,
    confidence: float = PNP_RANSAC_CONFIDENCE,
):
    if len(obj_pts) < 4:
        raise ValueError("Need >=4 correspondences for solvePnP")

    img_pnp = img_pts.reshape(-1, 1, 2)

    if len(obj_pts) < 6:
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts,
            img_pnp,
            k_mat,
            dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError("solvePnP failed (iterative fallback)")
        return {
            "rvec": rvec,
            "tvec": tvec,
            "inlier_idx": np.arange(len(obj_pts), dtype=int),
            "method": "solvePnP_iterative_fallback",
        }

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts,
        img_pnp,
        k_mat,
        dist,
        useExtrinsicGuess=False,
        iterationsCount=int(iterations),
        reprojectionError=float(ransac_px),
        confidence=float(confidence),
        flags=cv2.SOLVEPNP_EPNP,
    )

    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts,
            img_pnp,
            k_mat,
            dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError("solvePnPRansac and solvePnP both failed")

        return {
            "rvec": rvec,
            "tvec": tvec,
            "inlier_idx": np.arange(len(obj_pts), dtype=int),
            "method": "solvePnP_iterative_after_ransac_fail",
        }

    inlier_idx = inliers.ravel().astype(int) if inliers is not None else np.arange(len(obj_pts), dtype=int)
    method = "solvePnPRansac"

    if inlier_idx is not None and len(inlier_idx) >= 6:
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                obj_pts[inlier_idx],
                img_pnp[inlier_idx],
                k_mat,
                dist,
                rvec,
                tvec,
            )
            method = "solvePnPRansac+solvePnPRefineLM"
        except cv2.error as exc:
            LOGGER.warning("solvePnPRefineLM failed, keeping RANSAC solution: %s", exc)

    return {
        "rvec": rvec,
        "tvec": tvec,
        "inlier_idx": inlier_idx,
        "method": method,
    }


def project_points_distorted(
    obj_pts: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, dist)
    return proj.reshape(-1, 2)


def reprojection_details(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    ids: List[int],
    k_mat: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
):
    proj = project_points_distorted(obj_pts, rvec, tvec, k_mat, dist)
    residual = proj - img_pts
    err = np.linalg.norm(residual, axis=1)

    rows = []
    for i, pid in enumerate(ids):
        rows.append(
            {
                "id": int(pid),
                "world_xyz": [float(obj_pts[i, 0]), float(obj_pts[i, 1]), float(obj_pts[i, 2])],
                "click_uv": [float(img_pts[i, 0]), float(img_pts[i, 1])],
                "proj_uv": [float(proj[i, 0]), float(proj[i, 1])],
                "dx_px": float(residual[i, 0]),
                "dy_px": float(residual[i, 1]),
                "error_px": float(err[i]),
            }
        )

    return {
        "rows": rows,
        "errors": err,
        "mean_error_px": float(np.mean(err)) if len(err) else float("nan"),
        "median_error_px": float(np.median(err)) if len(err) else float("nan"),
        "max_error_px": float(np.max(err)) if len(err) else float("nan"),
    }


def projection_matrix(k_mat: np.ndarray, rvec: np.ndarray, tvec: np.ndarray):
    r_mat, _ = cv2.Rodrigues(rvec)
    p_mat = k_mat @ np.hstack([r_mat, tvec.reshape(3, 1)])
    return r_mat, p_mat


def camera_center_world(r_mat: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    tvec = tvec.reshape(3, 1)
    center = -r_mat.T @ tvec
    return center.reshape(3)


def rotation_matrix_to_euler_deg(r_mat: np.ndarray) -> np.ndarray:
    sy = math.sqrt(r_mat[0, 0] * r_mat[0, 0] + r_mat[1, 0] * r_mat[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(r_mat[2, 1], r_mat[2, 2])
        y = math.atan2(-r_mat[2, 0], sy)
        z = math.atan2(r_mat[1, 0], r_mat[0, 0])
    else:
        x = math.atan2(-r_mat[1, 2], r_mat[1, 1])
        y = math.atan2(-r_mat[2, 0], sy)
        z = 0.0

    return np.array([math.degrees(x), math.degrees(y), math.degrees(z)], dtype=np.float64)


def map_point(h_mat: np.ndarray, u: float, v: float):
    p = np.array([u, v, 1.0], dtype=np.float64)
    q = h_mat @ p
    q /= q[2]
    return float(q[0]), float(q[1])


def undistort_point(u: float, v: float, k_mat: np.ndarray, dist: np.ndarray):
    pts = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, k_mat, dist, P=k_mat)
    return float(und[0, 0, 0]), float(und[0, 0, 1])


def project_point_linear(p_mat: np.ndarray, xyz: np.ndarray):
    xyz_h = np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    uvw = p_mat @ xyz_h
    if abs(float(uvw[2])) < 1e-12:
        return None
    return np.array([uvw[0] / uvw[2], uvw[1] / uvw[2]], dtype=np.float64)


def triangulate_point(
    u1: float,
    v1: float,
    u2: float,
    v2: float,
    k1: np.ndarray,
    dist1: np.ndarray,
    p1: np.ndarray,
    k2: np.ndarray,
    dist2: np.ndarray,
    p2: np.ndarray,
):
    u1u, v1u = undistort_point(u1, v1, k1, dist1)
    u2u, v2u = undistort_point(u2, v2, k2, dist2)

    x1 = np.array([[u1u], [v1u]], dtype=np.float64)
    x2 = np.array([[u2u], [v2u]], dtype=np.float64)
    xh = cv2.triangulatePoints(p1, p2, x1, x2).reshape(-1)

    if len(xh) != 4 or abs(float(xh[3])) < 1e-12:
        return None

    x = xh[:3] / xh[3]
    if not np.all(np.isfinite(x)):
        return None

    return x


def triangulate_point_checked(
    u1: float,
    v1: float,
    u2: float,
    v2: float,
    cam1,
    cam2,
):
    x = triangulate_point(u1, v1, u2, v2, cam1.K, cam1.dist, cam1.P, cam2.K, cam2.dist, cam2.P)
    if x is None:
        return None

    p1_und = np.array(undistort_point(u1, v1, cam1.K, cam1.dist), dtype=np.float64)
    p2_und = np.array(undistort_point(u2, v2, cam2.K, cam2.dist), dtype=np.float64)

    p1_proj_und = project_point_linear(cam1.P, x)
    p2_proj_und = project_point_linear(cam2.P, x)

    if p1_proj_und is None or p2_proj_und is None:
        return None

    err1_und = float(np.linalg.norm(p1_proj_und - p1_und))
    err2_und = float(np.linalg.norm(p2_proj_und - p2_und))

    proj1_raw = project_points_distorted(
        np.array([x], dtype=np.float64),
        cam1.rvec,
        cam1.tvec,
        cam1.K,
        cam1.dist,
    )[0]
    proj2_raw = project_points_distorted(
        np.array([x], dtype=np.float64),
        cam2.rvec,
        cam2.tvec,
        cam2.K,
        cam2.dist,
    )[0]

    err1_raw = float(np.linalg.norm(proj1_raw - np.array([u1, v1], dtype=np.float64)))
    err2_raw = float(np.linalg.norm(proj2_raw - np.array([u2, v2], dtype=np.float64)))

    x_cam1 = cam1.R @ x.reshape(3, 1) + cam1.tvec.reshape(3, 1)
    x_cam2 = cam2.R @ x.reshape(3, 1) + cam2.tvec.reshape(3, 1)

    return {
        "X": x,
        "reproj_und_cam1_px": err1_und,
        "reproj_und_cam2_px": err2_und,
        "reproj_raw_cam1_px": err1_raw,
        "reproj_raw_cam2_px": err2_raw,
        "depth_cam1": float(x_cam1[2, 0]),
        "depth_cam2": float(x_cam2[2, 0]),
    }


# ============================================================
# 7) DISTORTION + POSE REFINEMENT
# ============================================================
def _run_calibration_mode(
    mode_name: str,
    fix_k3: bool,
    obj_used: np.ndarray,
    img_used: np.ndarray,
    obj_all: np.ndarray,
    img_all: np.ndarray,
    ids_all: List[int],
    k_init: np.ndarray,
    dist_init: np.ndarray,
    image_size: Tuple[int, int],
):
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_FOCAL_LENGTH
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3

    obj_list = [obj_used.astype(np.float32)]
    img_list = [img_used.reshape(-1, 1, 2).astype(np.float32)]

    k_seed = k_init.astype(np.float64).copy()
    dist_seed = dist_init.reshape(-1, 1).astype(np.float64).copy()

    rms, k_ref, dist_ref, rvecs, tvecs = cv2.calibrateCamera(
        obj_list,
        img_list,
        image_size,
        k_seed,
        dist_seed,
        flags=flags,
    )

    rvec = rvecs[0]
    tvec = tvecs[0]
    details_all = reprojection_details(obj_all, img_all, ids_all, k_ref, dist_ref, rvec, tvec)

    return {
        "mode": mode_name,
        "fix_k3": bool(fix_k3),
        "rms": float(rms),
        "K": k_ref,
        "dist": dist_ref,
        "rvec": rvec,
        "tvec": tvec,
        "details_all": details_all,
    }


def refine_distortion_keep_k_fixed(
    k_init: np.ndarray,
    dist_init: np.ndarray,
    cam_pts: Dict[int, Tuple[int, int]],
    world_pts: Dict[int, Tuple[float, float, float]],
    exclude_ids: Optional[Set[int]] = None,
    pnp_ransac_px: float = PNP_RANSAC_REPROJ_ERROR_PX,
):
    obj, img, ids = build_pairs_3d(cam_pts, world_pts, exclude_ids=exclude_ids)
    if len(ids) < 4:
        raise ValueError("Need >=4 correspondences for pose refinement")

    pnp = solve_pnp_robust(obj, img, k_init, dist_init, ransac_px=pnp_ransac_px)
    rvec0 = pnp["rvec"]
    tvec0 = pnp["tvec"]
    inlier_idx = pnp["inlier_idx"]

    before_details = reprojection_details(obj, img, ids, k_init, dist_init, rvec0, tvec0)

    if inlier_idx is not None and len(inlier_idx) >= 8:
        calib_idx = np.array(inlier_idx, dtype=int)
        calib_reason = "ransac_inliers"
    else:
        calib_idx = np.arange(len(ids), dtype=int)
        calib_reason = "all_points"

    obj_used = obj[calib_idx]
    img_used = img[calib_idx]

    candidates = []
    mode_errors = []

    try:
        cand_free = _run_calibration_mode(
            mode_name="free_k3",
            fix_k3=False,
            obj_used=obj_used,
            img_used=img_used,
            obj_all=obj,
            img_all=img,
            ids_all=ids,
            k_init=k_init,
            dist_init=dist_init,
            image_size=(IMG_W, IMG_H),
        )
        candidates.append(cand_free)
    except cv2.error as exc:
        mode_errors.append(f"free_k3 failed: {exc}")

    try:
        cand_fix = _run_calibration_mode(
            mode_name="fix_k3",
            fix_k3=True,
            obj_used=obj_used,
            img_used=img_used,
            obj_all=obj,
            img_all=img,
            ids_all=ids,
            k_init=k_init,
            dist_init=dist_init,
            image_size=(IMG_W, IMG_H),
        )
        candidates.append(cand_fix)
    except cv2.error as exc:
        mode_errors.append(f"fix_k3 failed: {exc}")

    if not candidates:
        r_mat, p_mat = projection_matrix(k_init, rvec0, tvec0)
        return {
            "K": k_init,
            "dist": dist_init,
            "rvec": rvec0,
            "tvec": tvec0,
            "R": r_mat,
            "P": p_mat,
            "rms": float("nan"),
            "ids_used": ids,
            "ids_used_calibration": [ids[i] for i in calib_idx.tolist()],
            "pnp_inlier_ids": [ids[i] for i in inlier_idx.tolist()] if inlier_idx is not None else [],
            "pnp_method": pnp["method"],
            "before_details": before_details,
            "after_details": before_details,
            "mode_used": "fallback_no_calibrate",
            "mode_candidates": [],
            "mode_errors": mode_errors,
            "calib_reason": calib_reason,
        }

    best = min(
        candidates,
        key=lambda c: (
            c["details_all"]["mean_error_px"],
            c["details_all"]["median_error_px"],
            c["details_all"]["max_error_px"],
            c["rms"],
        ),
    )

    rvec1 = best["rvec"]
    tvec1 = best["tvec"]
    k_ref = best["K"]
    dist_ref = best["dist"]

    after_details = reprojection_details(obj, img, ids, k_ref, dist_ref, rvec1, tvec1)
    r_mat, p_mat = projection_matrix(k_ref, rvec1, tvec1)

    return {
        "K": k_ref,
        "dist": dist_ref,
        "rvec": rvec1,
        "tvec": tvec1,
        "R": r_mat,
        "P": p_mat,
        "rms": float(best["rms"]),
        "ids_used": ids,
        "ids_used_calibration": [ids[i] for i in calib_idx.tolist()],
        "pnp_inlier_ids": [ids[i] for i in inlier_idx.tolist()] if inlier_idx is not None else [],
        "pnp_method": pnp["method"],
        "before_details": before_details,
        "after_details": after_details,
        "mode_used": best["mode"],
        "mode_candidates": [
            {
                "mode": c["mode"],
                "fix_k3": c["fix_k3"],
                "rms": c["rms"],
                "mean_error_px": c["details_all"]["mean_error_px"],
                "median_error_px": c["details_all"]["median_error_px"],
                "max_error_px": c["details_all"]["max_error_px"],
                "dist": c["dist"].reshape(-1).astype(float).tolist(),
            }
            for c in candidates
        ],
        "mode_errors": mode_errors,
        "calib_reason": calib_reason,
    }


# ============================================================
# 8) DRAWING / VERIFICATION OVERLAYS
# ============================================================
def draw_cross(img: np.ndarray, pt: Tuple[int, int], color: Tuple[int, int, int], size: int = 10, thickness: int = 2):
    x_i, y_i = int(pt[0]), int(pt[1])
    cv2.line(img, (x_i - size, y_i), (x_i + size, y_i), color, thickness)
    cv2.line(img, (x_i, y_i - size), (x_i, y_i + size), color, thickness)


def load_reference_camera_image(camera_index: int):
    candidates = [
        Path("data/images/distorted") / f"cam_{camera_index}.jpg",
        Path("data/images/distorted") / f"cam_{camera_index}.png",
        Path("data/images/distorted_before") / f"cam_{camera_index}.jpg",
        Path("data/images/distorted_before") / f"cam_{camera_index}.png",
        Path("data/images") / f"cam_{camera_index}.jpg",
        Path("data/images") / f"cam_{camera_index}.png",
    ]

    for path in candidates:
        if path.exists():
            img = cv2.imread(str(path))
            if img is not None:
                return str(path), img

    search_dirs = [Path("data/images/distorted"), Path("data/images/distorted_before"), Path("data/images")]
    for root in search_dirs:
        if not root.exists():
            continue
        for path in sorted(root.glob(f"*{camera_index}*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                return str(path), img

    return None, None


def _clip_point(pt: Tuple[float, float], width: int, height: int) -> Tuple[int, int]:
    x_i = int(round(float(pt[0])))
    y_i = int(round(float(pt[1])))
    x_i = max(0, min(width - 1, x_i))
    y_i = max(0, min(height - 1, y_i))
    return x_i, y_i


def save_reprojection_overlay(
    image: np.ndarray,
    rows: List[dict],
    title: str,
    out_path: Path,
    summary: dict,
    bad_threshold_px: float,
):
    vis = image.copy()
    h, w = vis.shape[:2]

    for row in rows:
        pid = int(row["id"])
        click_uv = row["click_uv"]
        proj_uv = row["proj_uv"]
        err = float(row["error_px"])

        click_pt = _clip_point((click_uv[0], click_uv[1]), w, h)
        proj_pt = _clip_point((proj_uv[0], proj_uv[1]), w, h)

        is_bad = err >= bad_threshold_px
        line_color = (0, 165, 255) if is_bad else (0, 255, 255)
        txt_color = (0, 165, 255) if is_bad else (255, 255, 255)

        cv2.circle(vis, click_pt, 8, (0, 0, 255), 2)
        draw_cross(vis, proj_pt, (0, 255, 0), size=8, thickness=2)
        cv2.line(vis, click_pt, proj_pt, line_color, 2)

        label = f"{pid}:{err:.1f}"
        lx = min(w - 180, max(5, click_pt[0] + 6))
        ly = min(h - 6, max(16, click_pt[1] - 6))
        cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1, cv2.LINE_AA)

    summary_line = (
        f"{title} | mean={summary['mean_error_px']:.2f}px "
        f"median={summary['median_error_px']:.2f}px max={summary['max_error_px']:.2f}px"
    )
    cv2.putText(vis, summary_line, (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        vis,
        f"red=clicked green=projected yellow=line bad_if_err>{bad_threshold_px:.1f}px",
        (30, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def save_homography_camera_overlay(
    image: np.ndarray,
    homography_result: dict,
    title: str,
    out_path: Path,
):
    vis = image.copy()
    h, w = vis.shape[:2]

    src = homography_result["src"]
    ids = homography_result["ids"]
    inlier_mask = homography_result["inlier_mask"]
    err = homography_result["err"]

    for i, pid in enumerate(ids):
        pt = _clip_point((src[i, 0], src[i, 1]), w, h)
        inlier = bool(inlier_mask[i])

        color = (0, 255, 0) if inlier else (0, 0, 255)
        cv2.circle(vis, pt, 8, color, 2)

        label = f"{pid}:{err[i]:.1f}{'I' if inlier else 'O'}"
        lx = min(w - 180, max(5, pt[0] + 6))
        ly = min(h - 6, max(16, pt[1] - 6))
        cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    info = f"{title} | inliers={homography_result['inliers']}/{len(ids)}"
    cv2.putText(vis, info, (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        vis,
        "green=inlier red=outlier (RANSAC)",
        (30, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def load_court_canvas():
    template_path = Path("data/txtfiles/measures.jpg")
    if template_path.exists():
        img = cv2.imread(str(template_path))
        if img is not None:
            return img, str(template_path), (0, 0)

    coords = np.array(list(COURT.values()), dtype=np.float64)
    max_x = int(np.ceil(np.max(coords[:, 0]))) + 60
    max_y = int(np.ceil(np.max(coords[:, 1]))) + 60
    canvas = np.zeros((max(900, max_y), max(1400, max_x), 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)
    return canvas, "generated_blank_canvas", (20, 20)


def save_homography_court_overlay(homography_result: dict, title: str, out_path: Path):
    canvas, canvas_source, offset = load_court_canvas()
    vis = canvas.copy()

    ids = homography_result["ids"]
    gt = homography_result["dst"]
    mapped = homography_result["proj"]
    inlier_mask = homography_result["inlier_mask"]
    err = homography_result["err"]

    h, w = vis.shape[:2]
    ox, oy = offset

    for i, pid in enumerate(ids):
        gt_pt = _clip_point((gt[i, 0] + ox, gt[i, 1] + oy), w, h)
        mp_pt = _clip_point((mapped[i, 0] + ox, mapped[i, 1] + oy), w, h)
        inlier = bool(inlier_mask[i])

        line_color = (0, 255, 255) if inlier else (255, 0, 255)

        cv2.circle(vis, gt_pt, 7, (0, 0, 255), 2)
        draw_cross(vis, mp_pt, (0, 255, 0), size=7, thickness=2)
        cv2.line(vis, gt_pt, mp_pt, line_color, 2)

        label = f"{pid}:{err[i]:.1f}"
        lx = min(w - 160, max(5, gt_pt[0] + 6))
        ly = min(h - 6, max(16, gt_pt[1] - 6))
        cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        f"{title} | red=GT court point, green=mapped by H, yellow/purple=error",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"canvas_source={canvas_source} | inliers={homography_result['inliers']}/{len(ids)}",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


# ============================================================
# 9) REPORT HELPERS
# ============================================================
def suggest_bad_ids(rows: List[dict], min_threshold_px: float = BAD_POINT_MIN_THRESHOLD_PX, factor: float = BAD_POINT_FACTOR):
    if not rows:
        return float(min_threshold_px), []

    errors = np.array([float(r["error_px"]) for r in rows], dtype=np.float64)
    threshold = max(float(min_threshold_px), float(np.mean(errors) * factor))
    bad = sorted({int(r["id"]) for r in rows if float(r["error_px"]) >= threshold})
    return float(threshold), bad


def log_top_points(prefix: str, rows: List[dict], top_k: int = 8):
    if not rows:
        LOGGER.info("%s: no points", prefix)
        return

    rows_sorted = sorted(rows, key=lambda r: float(r["error_px"]), reverse=True)
    for rank, row in enumerate(rows_sorted[:top_k], start=1):
        LOGGER.info(
            "%s worst#%d | PID=%s err=%.2fpx world=%s click=%s proj=%s",
            prefix,
            rank,
            row["id"],
            row["error_px"],
            row.get("world_xyz", "-"),
            row.get("click_uv", "-"),
            row.get("proj_uv", "-"),
        )


# ============================================================
# 10) OUTPUT CONTAINER
# ============================================================
@dataclass
class CameraOutputs:
    name: str
    K: np.ndarray
    dist: np.ndarray
    H_cam_to_court: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray
    P: np.ndarray
    homography_inliers: int
    homography_points: int
    pnp_points: int
    pnp_inliers: int
    pnp_method: str
    reproj_before_px: float
    reproj_after_px: float
    reproj_before_median_px: float
    reproj_after_median_px: float
    reproj_after_max_px: float
    rms: float
    ids_used_pose: List[int]
    ids_used_pose_calibration: List[int]
    ids_used_h: List[int]
    homography_inlier_ids: List[int]
    homography_outlier_ids: List[int]
    suggested_bad_threshold_px: float
    suggested_bad_ids: List[int]
    camera_center_world_xyz: List[float]
    euler_deg: List[float]
    mode_used: str
    mode_candidates: List[dict]
    mode_errors: List[str]
    calib_reason: str
    details_before: List[dict]
    details_after: List[dict]
    homography_rows: List[dict]
    debug_paths: Dict[str, str]


def to_jsonable(out: CameraOutputs):
    return {
        "name": out.name,
        "K": out.K.tolist(),
        "dist": out.dist.reshape(-1).tolist(),
        "H_cam_to_court": out.H_cam_to_court.tolist(),
        "rvec": out.rvec.reshape(-1).tolist(),
        "tvec": out.tvec.reshape(-1).tolist(),
        "R": out.R.tolist(),
        "P": out.P.tolist(),
        "homography_inliers": out.homography_inliers,
        "homography_points": out.homography_points,
        "pnp_points": out.pnp_points,
        "pnp_inliers": out.pnp_inliers,
        "pnp_method": out.pnp_method,
        "reproj_before_px": out.reproj_before_px,
        "reproj_after_px": out.reproj_after_px,
        "reproj_before_median_px": out.reproj_before_median_px,
        "reproj_after_median_px": out.reproj_after_median_px,
        "reproj_after_max_px": out.reproj_after_max_px,
        "rms": out.rms,
        "ids_used_pose": out.ids_used_pose,
        "ids_used_pose_calibration": out.ids_used_pose_calibration,
        "ids_used_h": out.ids_used_h,
        "homography_inlier_ids": out.homography_inlier_ids,
        "homography_outlier_ids": out.homography_outlier_ids,
        "suggested_bad_threshold_px": out.suggested_bad_threshold_px,
        "suggested_bad_ids": out.suggested_bad_ids,
        "camera_center_world_xyz": out.camera_center_world_xyz,
        "euler_deg_xyz": out.euler_deg,
        "mode_used": out.mode_used,
        "mode_candidates": out.mode_candidates,
        "mode_errors": out.mode_errors,
        "calib_reason": out.calib_reason,
        "details_before": out.details_before,
        "details_after": out.details_after,
        "homography_rows": out.homography_rows,
        "debug_paths": out.debug_paths,
    }


# ============================================================
# 11) PER-CAMERA PIPELINE
# ============================================================
def run_for_camera(
    name: str,
    camera_index: int,
    cam_pts: Dict[int, Tuple[int, int]],
    k_init: np.ndarray,
    dist0: np.ndarray,
    world: Dict[int, Tuple[float, float, float]],
    exclude_ids: Set[int],
    homography_ransac_px: float,
    pnp_ransac_px: float,
    debug_dir: Path,
):
    LOGGER.info("========== %s ==========", name)

    h_res = compute_homography(
        cam_pts,
        COURT,
        ransac_px=homography_ransac_px,
        exclude_ids=exclude_ids,
    )

    ref = refine_distortion_keep_k_fixed(
        k_init,
        dist0,
        cam_pts,
        world,
        exclude_ids=exclude_ids,
        pnp_ransac_px=pnp_ransac_px,
    )

    before = ref["before_details"]
    after = ref["after_details"]
    bad_threshold_px, bad_ids = suggest_bad_ids(after["rows"])

    inlier_ids_h = [int(h_res["ids"][i]) for i, ok in enumerate(h_res["inlier_mask"]) if bool(ok)]
    outlier_ids_h = [int(h_res["ids"][i]) for i, ok in enumerate(h_res["inlier_mask"]) if not bool(ok)]
    pnp_inlier_ids = ref.get("pnp_inlier_ids", [])

    center = camera_center_world(ref["R"], ref["tvec"])
    euler_deg = rotation_matrix_to_euler_deg(ref["R"])

    LOGGER.info("%s homography inliers/points: %d/%d", name, h_res["inliers"], len(h_res["ids"]))
    LOGGER.info(
        "%s pnp_inliers/points: %d/%d method=%s",
        name,
        len(pnp_inlier_ids),
        len(ref["ids_used"]),
        ref["pnp_method"],
    )
    LOGGER.info(
        "%s reprojection before=%.3fpx after=%.3fpx median_after=%.3fpx max_after=%.3fpx rms=%.3f",
        name,
        before["mean_error_px"],
        after["mean_error_px"],
        after["median_error_px"],
        after["max_error_px"],
        ref["rms"],
    )
    LOGGER.info(
        "%s camera_center_xyz=(%.3f, %.3f, %.3f) euler_deg_xyz=(%.2f, %.2f, %.2f)",
        name,
        center[0], center[1], center[2],
        euler_deg[0], euler_deg[1], euler_deg[2],
    )
    LOGGER.info("%s dist=%s", name, ref["dist"].reshape(-1))
    LOGGER.info("%s suggested_bad_threshold=%.2fpx ids=%s", name, bad_threshold_px, bad_ids)

    log_top_points(f"{name} BEFORE", before["rows"], top_k=10)
    log_top_points(f"{name} AFTER", after["rows"], top_k=10)
    log_top_points(f"{name} HOMOGRAPHY", h_res["rows"], top_k=10)

    cam_debug_dir = debug_dir / name.lower()
    cam_debug_dir.mkdir(parents=True, exist_ok=True)

    debug_paths: Dict[str, str] = {}
    image_path, image = load_reference_camera_image(camera_index)
    if image is not None:
        debug_paths["source_image"] = image_path

        before_img_path = cam_debug_dir / f"{name.lower()}_reprojection_before.png"
        after_img_path = cam_debug_dir / f"{name.lower()}_reprojection_after.png"
        hom_cam_img_path = cam_debug_dir / f"{name.lower()}_homography_inliers.png"

        save_reprojection_overlay(
            image=image,
            rows=before["rows"],
            title=f"{name} REPROJECTION BEFORE",
            out_path=before_img_path,
            summary=before,
            bad_threshold_px=bad_threshold_px,
        )
        save_reprojection_overlay(
            image=image,
            rows=after["rows"],
            title=f"{name} REPROJECTION AFTER",
            out_path=after_img_path,
            summary=after,
            bad_threshold_px=bad_threshold_px,
        )
        save_homography_camera_overlay(
            image=image,
            homography_result=h_res,
            title=f"{name} HOMOGRAPHY INLIERS",
            out_path=hom_cam_img_path,
        )

        debug_paths["reprojection_before"] = str(before_img_path)
        debug_paths["reprojection_after"] = str(after_img_path)
        debug_paths["homography_inliers"] = str(hom_cam_img_path)
    else:
        LOGGER.warning("%s: no reference image found for annotation", name)

    hom_court_img_path = cam_debug_dir / f"{name.lower()}_homography_court.png"
    save_homography_court_overlay(
        homography_result=h_res,
        title=f"{name} HOMOGRAPHY COURT CHECK",
        out_path=hom_court_img_path,
    )
    debug_paths["homography_court"] = str(hom_court_img_path)

    point_report_path = cam_debug_dir / f"{name.lower()}_point_report.json"
    with open(point_report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "camera": name,
                "before": {
                    "mean_error_px": float(before["mean_error_px"]),
                    "median_error_px": float(before["median_error_px"]),
                    "max_error_px": float(before["max_error_px"]),
                    "rows": before["rows"],
                },
                "after": {
                    "mean_error_px": float(after["mean_error_px"]),
                    "median_error_px": float(after["median_error_px"]),
                    "max_error_px": float(after["max_error_px"]),
                    "rows": after["rows"],
                },
                "homography": {
                    "inliers": int(h_res["inliers"]),
                    "points": int(len(h_res["ids"])),
                    "rows": h_res["rows"],
                },
                "suggested_bad_threshold_px": bad_threshold_px,
                "suggested_bad_ids": bad_ids,
            },
            f,
            indent=2,
        )
    debug_paths["point_report_json"] = str(point_report_path)

    out = CameraOutputs(
        name=name,
        K=ref["K"],
        dist=ref["dist"],
        H_cam_to_court=h_res["H"],
        rvec=ref["rvec"],
        tvec=ref["tvec"],
        R=ref["R"],
        P=ref["P"],
        homography_inliers=int(h_res["inliers"]),
        homography_points=int(len(h_res["ids"])),
        pnp_points=int(len(ref["ids_used"])),
        pnp_inliers=int(len(pnp_inlier_ids)),
        pnp_method=str(ref["pnp_method"]),
        reproj_before_px=float(before["mean_error_px"]),
        reproj_after_px=float(after["mean_error_px"]),
        reproj_before_median_px=float(before["median_error_px"]),
        reproj_after_median_px=float(after["median_error_px"]),
        reproj_after_max_px=float(after["max_error_px"]),
        rms=float(ref["rms"]),
        ids_used_pose=[int(x) for x in ref["ids_used"]],
        ids_used_pose_calibration=[int(x) for x in ref["ids_used_calibration"]],
        ids_used_h=[int(x) for x in h_res["ids"]],
        homography_inlier_ids=inlier_ids_h,
        homography_outlier_ids=outlier_ids_h,
        suggested_bad_threshold_px=float(bad_threshold_px),
        suggested_bad_ids=[int(x) for x in bad_ids],
        camera_center_world_xyz=[float(center[0]), float(center[1]), float(center[2])],
        euler_deg=[float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2])],
        mode_used=str(ref["mode_used"]),
        mode_candidates=ref["mode_candidates"],
        mode_errors=ref["mode_errors"],
        calib_reason=str(ref["calib_reason"]),
        details_before=before["rows"],
        details_after=after["rows"],
        homography_rows=h_res["rows"],
        debug_paths=debug_paths,
    )

    print(f"\n=== {name} ===")
    print(f"Homography inliers/points: {out.homography_inliers}/{out.homography_points}")
    print(f"PnP inliers/points      : {out.pnp_inliers}/{out.pnp_points} ({out.pnp_method})")
    print(f"PnP reproj BEFORE mean  : {out.reproj_before_px:.3f} px")
    print(f"PnP reproj AFTER mean   : {out.reproj_after_px:.3f} px   (RMS={out.rms:.3f}, mode={out.mode_used})")
    print(f"dist                    : {out.dist.reshape(-1)}")
    print(f"suggested bad IDs       : {out.suggested_bad_ids} (thr={out.suggested_bad_threshold_px:.1f}px)")

    return out


# ============================================================
# 12) STEREO CONSISTENCY CHECK
# ============================================================
def stereo_consistency_report(
    cam1_pts: Dict[int, Tuple[int, int]],
    cam2_pts: Dict[int, Tuple[int, int]],
    world: Dict[int, Tuple[float, float, float]],
    cam1_out: CameraOutputs,
    cam2_out: CameraOutputs,
    exclude_ids: Set[int],
):
    ids = sorted(set(cam1_pts.keys()).intersection(cam2_pts.keys()).intersection(world.keys()))
    rows = []

    for pid in ids:
        if pid in exclude_ids:
            continue

        p1 = cam1_pts[pid]
        p2 = cam2_pts[pid]
        if p1 == (-1, -1) or p2 == (-1, -1):
            continue

        tri = triangulate_point_checked(p1[0], p1[1], p2[0], p2[1], cam1_out, cam2_out)
        if tri is None:
            continue

        x = tri["X"]
        gt = np.array(world[pid], dtype=np.float64)
        xyz_err = float(np.linalg.norm(x - gt))

        rows.append(
            {
                "id": int(pid),
                "triangulated_xyz": [float(x[0]), float(x[1]), float(x[2])],
                "world_xyz": [float(gt[0]), float(gt[1]), float(gt[2])],
                "xyz_error_m": xyz_err,
                "reproj_und_cam1_px": float(tri["reproj_und_cam1_px"]),
                "reproj_und_cam2_px": float(tri["reproj_und_cam2_px"]),
                "reproj_raw_cam1_px": float(tri["reproj_raw_cam1_px"]),
                "reproj_raw_cam2_px": float(tri["reproj_raw_cam2_px"]),
                "depth_cam1": float(tri["depth_cam1"]),
                "depth_cam2": float(tri["depth_cam2"]),
            }
        )

    if not rows:
        return {
            "points": 0,
            "rows": [],
            "mean_xyz_error_m": None,
            "median_xyz_error_m": None,
            "max_xyz_error_m": None,
            "mean_reproj_raw_cam1_px": None,
            "mean_reproj_raw_cam2_px": None,
            "negative_depth_ids": [],
            "suggested_bad_ids": [],
        }

    xyz_err = np.array([r["xyz_error_m"] for r in rows], dtype=np.float64)
    repr1 = np.array([r["reproj_raw_cam1_px"] for r in rows], dtype=np.float64)
    repr2 = np.array([r["reproj_raw_cam2_px"] for r in rows], dtype=np.float64)

    neg_ids = sorted(
        [
            int(r["id"])
            for r in rows
            if (float(r["depth_cam1"]) <= 0.0 or float(r["depth_cam2"]) <= 0.0)
        ]
    )

    thr_xyz = max(1.0, float(np.mean(xyz_err) * 1.5))
    bad_ids = sorted([int(r["id"]) for r in rows if float(r["xyz_error_m"]) >= thr_xyz])

    rows_sorted = sorted(rows, key=lambda r: float(r["xyz_error_m"]), reverse=True)
    for rank, row in enumerate(rows_sorted[:10], start=1):
        LOGGER.info(
            "STEREO worst#%d | PID=%d xyz_err=%.3fm raw_reproj=(%.2f,%.2f) depth=(%.3f,%.3f)",
            rank,
            row["id"],
            row["xyz_error_m"],
            row["reproj_raw_cam1_px"],
            row["reproj_raw_cam2_px"],
            row["depth_cam1"],
            row["depth_cam2"],
        )

    LOGGER.info(
        "STEREO summary | points=%d mean_xyz=%.3fm median_xyz=%.3fm max_xyz=%.3fm mean_reproj_raw=(%.2f,%.2f) neg_depth_ids=%s",
        len(rows),
        float(np.mean(xyz_err)),
        float(np.median(xyz_err)),
        float(np.max(xyz_err)),
        float(np.mean(repr1)),
        float(np.mean(repr2)),
        neg_ids,
    )

    return {
        "points": int(len(rows)),
        "rows": rows,
        "mean_xyz_error_m": float(np.mean(xyz_err)),
        "median_xyz_error_m": float(np.median(xyz_err)),
        "max_xyz_error_m": float(np.max(xyz_err)),
        "mean_reproj_raw_cam1_px": float(np.mean(repr1)),
        "mean_reproj_raw_cam2_px": float(np.mean(repr2)),
        "negative_depth_ids": neg_ids,
        "suggested_bad_threshold_xyz_m": float(thr_xyz),
        "suggested_bad_ids": bad_ids,
    }


# ============================================================
# 13) CLI
# ============================================================
def parse_exclude_ids(value: str) -> Set[int]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text:
        return set()

    out = set()
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        out.add(int(token))
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Two-camera calibration with rich debug artifacts.")
    parser.add_argument("--output-json", default="calibration_all_refined.json")
    parser.add_argument("--debug-dir", default="data/debug_calibration")
    parser.add_argument("--exclude-ids", default="", help="Comma-separated point IDs to ignore (example: 4,18)")
    parser.add_argument("--homography-ransac-px", type=float, default=5.0)
    parser.add_argument("--pnp-ransac-px", type=float, default=PNP_RANSAC_REPROJ_ERROR_PX)
    parser.add_argument("--quiet", action="store_true", help="Reduce console logs (file log still full)")
    return parser.parse_args()


# ============================================================
# 14) MAIN
# ============================================================
if __name__ == "__main__":
    args = parse_args()

    debug_dir = Path(args.debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_path = debug_dir / "calibration_debug.log"
    configure_logging(log_path=log_path, quiet_console=args.quiet)

    LOGGER.info("Starting calibration run")
    LOGGER.info("Output JSON: %s", args.output_json)
    LOGGER.info("Debug dir: %s", str(debug_dir))
    LOGGER.info("OpenCV version: %s", cv2.__version__)

    world_0 = build_world_points_45x25()
    world = apply_goal_top_height(world_0, goal_top_ids=GOAL_TOP_IDS, goal_top_z=GOAL_TOP_Z)

    k0 = k_from_fov()
    dist0 = np.zeros((5, 1), dtype=np.float64)

    exclude = set(EXCLUDE_IDS_DEFAULT)
    exclude |= parse_exclude_ids(args.exclude_ids)

    LOGGER.info("Image size: %dx%d", IMG_W, IMG_H)
    LOGGER.info("FOV: HFOV=%.3f, VFOV=%.3f", HFOV_DEG, VFOV_DEG)
    LOGGER.info("Initial K:\n%s", k0)
    LOGGER.info("Goal top IDs: %s, Z=%.3fm", list(GOAL_TOP_IDS), GOAL_TOP_Z)
    LOGGER.info("Exclude IDs: %s", sorted(list(exclude)))
    LOGGER.info("Homography RANSAC px: %.3f", args.homography_ransac_px)
    LOGGER.info("PnP RANSAC px: %.3f", args.pnp_ransac_px)

    cam1_out = run_for_camera(
        name="CAM1",
        camera_index=1,
        cam_pts=CAM1,
        k_init=k0,
        dist0=dist0,
        world=world,
        exclude_ids=exclude,
        homography_ransac_px=float(args.homography_ransac_px),
        pnp_ransac_px=float(args.pnp_ransac_px),
        debug_dir=debug_dir,
    )

    cam2_out = run_for_camera(
        name="CAM2",
        camera_index=2,
        cam_pts=CAM2,
        k_init=k0,
        dist0=dist0,
        world=world,
        exclude_ids=exclude,
        homography_ransac_px=float(args.homography_ransac_px),
        pnp_ransac_px=float(args.pnp_ransac_px),
        debug_dir=debug_dir,
    )

    stereo = stereo_consistency_report(CAM1, CAM2, world, cam1_out, cam2_out, exclude)

    out_json = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "image_size": [IMG_W, IMG_H],
            "hfov_deg": HFOV_DEG,
            "vfov_deg": VFOV_DEG,
            "goal_top_ids": list(GOAL_TOP_IDS),
            "goal_top_z_m": GOAL_TOP_Z,
            "exclude_ids": sorted(list(exclude)),
            "homography_ransac_px": float(args.homography_ransac_px),
            "pnp_ransac_px": float(args.pnp_ransac_px),
            "debug_dir": str(debug_dir),
            "log_file": str(log_path),
        },
        "cam1": to_jsonable(cam1_out),
        "cam2": to_jsonable(cam2_out),
        "stereo_consistency": stereo,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    debug_report_path = debug_dir / "calibration_debug_report.json"
    with open(debug_report_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    LOGGER.info("Saved calibration JSON: %s", args.output_json)
    LOGGER.info("Saved debug report: %s", str(debug_report_path))

    print(f"\nSaved: {args.output_json}")
    print(f"Debug log: {log_path}")
    print(f"Debug report: {debug_report_path}")

    if stereo["points"] > 0:
        print(
            "Stereo consistency: "
            f"points={stereo['points']}, "
            f"mean_xyz_err={stereo['mean_xyz_error_m']:.3f}m, "
            f"mean_raw_reproj=({stereo['mean_reproj_raw_cam1_px']:.2f},{stereo['mean_reproj_raw_cam2_px']:.2f})px"
        )
        print(
            "Stereo suggested bad IDs: "
            f"{stereo.get('suggested_bad_ids', [])} "
            f"(thr_xyz={stereo.get('suggested_bad_threshold_xyz_m', 0.0):.2f}m)"
        )
