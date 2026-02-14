import os
import sys
import json
import numpy as np
import cv2

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.config import PATH_JSON_DISTORTED, PATH_CALIBRATION_MATRIX, VALID_CAMERA_NUMBERS
from utils.utils import load_pickle, save_pickle

# Set True to ignore goal-top points (Z > 0) for stability.
IGNORE_Z_GT_0 = False

# If size cannot be inferred from K, use this fallback.
DEFAULT_W, DEFAULT_H = 3840, 2160

# -------- Outlier pruning controls --------
ENABLE_OUTLIER_PRUNING = True
PRUNE_MAX_ITERS = 6
PRUNE_SIGMA_MULT = 2.0
PRUNE_ABS_ERR_PX = 100.0
PRUNE_FORCE_ERR_PX = 85.0
PRUNE_MAX_REMOVE_FRAC = 0.25
PRUNE_MAX_REMOVE_TOTAL = 3
PRUNE_MAX_REMOVE_PER_ITER = 2
PRUNE_MIN_POINTS = 22

# If cv2.getOptimalNewCameraMatrix returns too-small valid ROI,
# fallback to full-frame undistortion (newK=K, roi=full image).
MIN_VALID_ROI_AREA_RATIO = 0.35


def get_cam(camera_infos, cam_id):
    for c in camera_infos:
        if c.camera_number == cam_id:
            return c
    return None


def build_arrays(points):
    obj = []
    img = []
    ids = []
    for idx, p in enumerate(points):
        X, Y, Z = p["world_coordinate"]
        u, v = p["image_coordinate"]
        if IGNORE_Z_GT_0 and Z > 0:
            continue
        obj.append([X, Y, Z])
        img.append([u, v])
        ids.append(int(p.get("id", idx + 1)))
    obj = np.array(obj, dtype=np.float32)
    img = np.array(img, dtype=np.float32).reshape(-1, 1, 2)
    return obj, img, ids


def reproj_stats(obj, img2d, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    img2d = img2d.reshape(-1, 2)
    err = np.linalg.norm(proj - img2d, axis=1)
    return float(err.mean()), float(err.max()), err


def print_worst_points(errors, obj, img, pids, topk=6):
    if len(errors) == 0:
        return
    idx_sorted = np.argsort(-errors)
    print(f"Worst {min(topk, len(errors))} points:")
    for k in range(min(topk, len(errors))):
        i = int(idx_sorted[k])
        print(
            f"  #{k+1}: PID={pids[i]} err={errors[i]:.2f}px "
            f"world={obj[i].tolist()} click={img.reshape(-1, 2)[i].tolist()}"
        )


def print_removed_points(removed):
    if not removed:
        print("Pruning: no points removed.")
        return
    print(f"Pruning removed {len(removed)} point(s):")
    for i, r in enumerate(removed, start=1):
        print(
            f"  [{i}] iter={r['iter']} PID={r['pid']} err={r['error_px']:.2f}px "
            f"world={r['world']} click={r['image']}"
        )


def run_calibration(obj, img, K_init, dist_init, image_size, mode):
    """
    mode:
      - "fixK"    : keep fx,fy,cx,cy fixed; solve distortion + pose
      - "refineK" : allow fx,fy to refine; keep principal point fixed
    """
    objpoints = [obj]
    imgpoints = [img]

    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if hasattr(cv2, "CALIB_FIX_SKEW"):
        flags |= cv2.CALIB_FIX_SKEW

    # Keep principal point stable.
    flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    # Prevent overfitting high-order distortion.
    flags |= cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6

    if mode == "fixK":
        flags |= cv2.CALIB_FIX_FOCAL_LENGTH
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    elif mode == "refineK":
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    else:
        raise ValueError("mode must be 'fixK' or 'refineK'")

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, K_init.copy(), dist_init.copy(), flags=flags
    )
    return ret, K, dist, rvecs[0], tvecs[0]


def compute_prune_budget(n_points):
    frac_budget = int(np.floor(n_points * PRUNE_MAX_REMOVE_FRAC))
    return max(0, min(PRUNE_MAX_REMOVE_TOTAL, frac_budget))


def iterative_calibration(obj_all, img_all, pids_all, K_init, dist_init, image_size, mode):
    active = np.arange(len(obj_all), dtype=np.int32)
    removed = []
    budget = compute_prune_budget(len(active)) if ENABLE_OUTLIER_PRUNING else 0

    K_seed = K_init.copy()
    dist_seed = dist_init.copy()
    history = []

    for it in range(1, PRUNE_MAX_ITERS + 1):
        obj = obj_all[active]
        img = img_all[active]

        _, K, dist, rvec, tvec = run_calibration(obj, img, K_seed, dist_seed, image_size, mode=mode)
        mean_err, max_err, err = reproj_stats(obj, img, rvec, tvec, K, dist)
        all_mean_err, all_max_err, _ = reproj_stats(obj_all, img_all, rvec, tvec, K, dist)

        candidate = {
            "mode": mode,
            "iter": it,
            "K": K,
            "dist": dist,
            "rvec": rvec,
            "tvec": tvec,
            "mean_err": mean_err,
            "max_err": max_err,
            "all_mean_err": all_mean_err,
            "all_max_err": all_max_err,
            "errors": err.copy(),
            "active_idx": active.copy(),
            "removed": list(removed),
            "removed_count": len(removed),
            "kept_count": len(active),
        }
        history.append(candidate)

        if not ENABLE_OUTLIER_PRUNING:
            break
        if len(active) <= PRUNE_MIN_POINTS:
            break

        remaining_budget = budget - len(removed)
        if remaining_budget <= 0:
            break

        std_err = float(np.std(err))
        thr = max(PRUNE_ABS_ERR_PX, mean_err + PRUNE_SIGMA_MULT * std_err)
        bad_local = np.where((err > thr) | (err > PRUNE_FORCE_ERR_PX))[0]
        if len(bad_local) == 0:
            break

        keep_floor = len(active) - PRUNE_MIN_POINTS
        remove_n = min(len(bad_local), remaining_budget, PRUNE_MAX_REMOVE_PER_ITER, keep_floor)
        if remove_n <= 0:
            break

        ranked = bad_local[np.argsort(-err[bad_local])]
        remove_local = ranked[:remove_n]
        remove_global = active[remove_local]

        for loc, gidx in zip(remove_local.tolist(), remove_global.tolist()):
            removed.append({
                "iter": it,
                "pid": int(pids_all[gidx]),
                "error_px": float(err[loc]),
                "world": obj_all[gidx].tolist(),
                "image": img_all[gidx, 0].tolist(),
            })

        keep_mask = np.ones(len(active), dtype=bool)
        keep_mask[remove_local] = False
        active = active[keep_mask]

        # Warm-start the next iteration from current estimate.
        K_seed = K
        dist_seed = dist

    if not history:
        raise RuntimeError(f"Calibration failed in mode={mode}")

    # Pick the iteration that best generalizes to all points.
    best = min(
        history,
        key=lambda c: (
            c["all_mean_err"] + 0.05 * c["all_max_err"],
            c["all_max_err"],
            c["all_mean_err"],
            c["mean_err"],
            c["removed_count"],
        ),
    )

    kept = best["active_idx"]
    best["obj_kept"] = obj_all[kept]
    best["img_kept"] = img_all[kept]
    best["pids_kept"] = [pids_all[i] for i in kept]
    return best


def choose_better(a, b):
    """
    Prefer lower weighted all-point reprojection, then lower inlier reprojection.
    """
    a_key = (
        a["all_mean_err"] + 0.05 * a["all_max_err"],
        a["all_max_err"],
        a["all_mean_err"],
        a["mean_err"],
        a["removed_count"],
    )
    b_key = (
        b["all_mean_err"] + 0.05 * b["all_max_err"],
        b["all_max_err"],
        b["all_mean_err"],
        b["mean_err"],
        b["removed_count"],
    )
    if b_key < a_key:
        return b
    return a


def safe_new_camera_matrix(K, dist, image_size):
    W, H = int(image_size[0]), int(image_size[1])
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, image_size, 1, image_size)
    x, y, w, h = [int(v) for v in roi]
    full_area = float(max(1, W * H))
    roi_area = float(max(0, w) * max(0, h))
    area_ratio = roi_area / full_area

    if w <= 0 or h <= 0 or area_ratio < MIN_VALID_ROI_AREA_RATIO:
        return K.copy(), (0, 0, W, H), area_ratio, True
    return newK, (x, y, w, h), area_ratio, False


def main():
    with open(PATH_JSON_DISTORTED, "r") as f:
        data = json.load(f)

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

    for cam_id in VALID_CAMERA_NUMBERS:
        cam_key = str(cam_id)
        if cam_key not in data:
            print(f"[WARN] Camera {cam_id} missing in JSON.")
            continue

        cam = get_cam(camera_infos, cam_id)
        if cam is None:
            print(f"[WARN] Camera {cam_id} missing in calibration.pkl.")
            continue

        pts = data[cam_key]["points"]
        obj_all, img_all, pids_all = build_arrays(pts)

        if len(obj_all) < 10:
            print(f"[ERROR] Camera {cam_id} has too few points after filtering: {len(obj_all)}")
            continue

        K_init = np.array(cam.mtx, dtype=np.float64)
        dist_init = np.zeros((8, 1), dtype=np.float64)

        W = int(round(K_init[0, 2] * 2))
        H = int(round(K_init[1, 2] * 2))
        if W <= 0 or H <= 0:
            W, H = DEFAULT_W, DEFAULT_H
        image_size = (W, H)

        print(f"\n=== Camera {cam_id} | points={len(obj_all)} | image_size={image_size} ===")

        res_fix = iterative_calibration(
            obj_all, img_all, pids_all, K_init, dist_init, image_size, mode="fixK"
        )
        print(
            f"[fixK] mean={res_fix['mean_err']:.2f}px max={res_fix['max_err']:.2f}px "
            f"all_mean={res_fix['all_mean_err']:.2f}px all_max={res_fix['all_max_err']:.2f}px "
            f"kept={res_fix['kept_count']}/{len(obj_all)} removed={res_fix['removed_count']} "
            f"dist={res_fix['dist'].ravel()[:5]}"
        )
        print_removed_points(res_fix["removed"])

        res_refine = iterative_calibration(
            obj_all, img_all, pids_all, K_init, res_fix["dist"], image_size, mode="refineK"
        )
        print(
            f"[refineK] mean={res_refine['mean_err']:.2f}px max={res_refine['max_err']:.2f}px "
            f"all_mean={res_refine['all_mean_err']:.2f}px all_max={res_refine['all_max_err']:.2f}px "
            f"kept={res_refine['kept_count']}/{len(obj_all)} removed={res_refine['removed_count']}"
        )
        print(f"[refineK] K=\n{res_refine['K']}\n dist={res_refine['dist'].ravel()[:5]}")
        print_removed_points(res_refine["removed"])

        best = choose_better(res_fix, res_refine)
        cam.mtx = best["K"]
        cam.dist = best["dist"]
        cam.newcameramtx, cam.roi, roi_ratio, roi_fallback = safe_new_camera_matrix(
            cam.mtx, cam.dist, image_size
        )

        print(
            f"-> Chosen: {best['mode']} (inliers mean={best['mean_err']:.2f}px max={best['max_err']:.2f}px, "
            f"all-points mean={best['all_mean_err']:.2f}px max={best['all_max_err']:.2f}px)"
        )
        if roi_fallback:
            print(
                f"[WARN] Camera {cam_id}: tiny ROI from optimal newK (ratio={roi_ratio:.3f}). "
                "Falling back to full-frame newK=K and roi=(0,0,W,H)."
            )
        else:
            print(f"[INFO] Camera {cam_id}: undistort ROI ratio={roi_ratio:.3f}, roi={cam.roi}")
        print_worst_points(best["errors"], best["obj_kept"], best["img_kept"], best["pids_kept"], topk=6)

    save_pickle(camera_infos, PATH_CALIBRATION_MATRIX)
    print("\nSaved updated intrinsics+distortion to:", PATH_CALIBRATION_MATRIX)
    print("Now re-run: extrinsics.py and phase1_verify_reprojection.py")


if __name__ == "__main__":
    main()
