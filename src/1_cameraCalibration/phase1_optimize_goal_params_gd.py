import os
import sys
import runpy
import importlib.util
import numpy as np

os.environ["INCLUDE_GOAL_TOP_POINTS"] = "1"

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

# Compatibility shim for loading pickled CameraInfo objects that reference module name "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.config import PATH_CALIBRATION_MATRIX, VALID_CAMERA_NUMBERS
from utils.utils import load_pickle, take_info_camera


def env_float(name, default):
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def env_int(name, default):
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


MAKE_MOD = runpy.run_path(os.path.join(current_path, "phase1_make_world_points_json_clean.py"))
REFINE_MOD = runpy.run_path(os.path.join(current_path, "phase1_refine_intrinsics_distortion.py"))

CAM_MAP = {
    1: MAKE_MOD["CAM1"],
    2: MAKE_MOD["CAM2"],
}

# Copy all base world points except goal-top points; these are rebuilt with optimized Z.
WORLD_BASE = {
    int(pid): tuple(float(v) for v in xyz)
    for pid, xyz in MAKE_MOD["WORLD"].items()
    if int(pid) not in (8, 9, 22, 23)
}

# Fixed by setup: top goal points are on end-line plane (no depth offset).
GOAL_TOP_DEPTH_M = 0.0
GOAL_LEFT_X = 0.0
GOAL_RIGHT_X = 45.0


def build_world(goal_top_z):
    world = dict(WORLD_BASE)
    z = float(goal_top_z)
    d = float(GOAL_TOP_DEPTH_M)
    world[8] = (GOAL_LEFT_X - d, 10.5, z)
    world[9] = (GOAL_LEFT_X - d, 15.0, z)
    world[22] = (GOAL_RIGHT_X + d, 15.0, z)
    world[23] = (GOAL_RIGHT_X + d, 10.5, z)
    return world


def build_points_for_camera(cam_points, world):
    points = []
    for pid in sorted(cam_points.keys()):
        u, v = cam_points[pid]
        if u < 0 or v < 0:
            continue
        if pid not in world:
            continue
        X, Y, Z = world[pid]
        points.append(
            {
                "id": int(pid),
                "world_coordinate": [float(X), float(Y), float(Z)],
                "image_coordinate": [float(u), float(v)],
            }
        )
    return points


def score_world(goal_top_z, camera_infos, valid_cam_ids):
    build_arrays = REFINE_MOD["build_arrays"]
    iterative_calibration = REFINE_MOD["iterative_calibration"]
    choose_better = REFINE_MOD["choose_better"]

    world = build_world(goal_top_z)
    total = 0.0
    details = {}

    for cam_id in valid_cam_ids:
        cam_points = CAM_MAP.get(cam_id)
        if cam_points is None:
            continue

        cam_info, _ = take_info_camera(cam_id, camera_infos)
        if cam_info is None:
            continue

        points = build_points_for_camera(cam_points, world)
        obj_all, img_all, pids_all = build_arrays(points)
        if len(obj_all) < 10:
            raise RuntimeError(f"Camera {cam_id}: too few points ({len(obj_all)})")

        K_init = np.array(cam_info.mtx, dtype=np.float64)
        dist_init = np.zeros((8, 1), dtype=np.float64)

        W = int(round(K_init[0, 2] * 2))
        H = int(round(K_init[1, 2] * 2))
        if W <= 0 or H <= 0:
            W, H = 3840, 2160
        image_size = (W, H)

        res_fix = iterative_calibration(obj_all, img_all, pids_all, K_init, dist_init, image_size, mode="fixK")
        res_ref = iterative_calibration(
            obj_all, img_all, pids_all, K_init, res_fix["dist"], image_size, mode="refineK"
        )
        best = choose_better(res_fix, res_ref)

        cam_score = float(best["all_mean_err"] + 0.05 * best["all_max_err"])
        total += cam_score
        details[cam_id] = {
            "mode": best["mode"],
            "all_mean_err": float(best["all_mean_err"]),
            "all_max_err": float(best["all_max_err"]),
            "score": cam_score,
        }

    return total, details


def clamp_z(z, z_min, z_max):
    return float(np.clip(float(z), float(z_min), float(z_max)))


def main():
    z_min = env_float("GD_Z_MIN", 1.2)
    z_max = env_float("GD_Z_MAX", 2.6)
    z = clamp_z(env_float("GD_INIT_Z", 2.0), z_min, z_max)

    lr = env_float("GD_LR", 0.25)
    max_iters = env_int("GD_ITERS", 12)
    fd_eps_z = env_float("GD_FD_EPS_Z", 0.05)
    grad_tol = env_float("GD_GRAD_TOL", 1e-4)

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    valid_cam_ids = [int(c) for c in VALID_CAMERA_NUMBERS if int(c) in CAM_MAP]

    cache = {}

    def objective(z_val):
        key = round(float(z_val), 6)
        if key not in cache:
            cache[key] = score_world(float(z_val), camera_infos, valid_cam_ids)
        return cache[key]

    def finite_diff_grad(z_val):
        zp = min(z_max, float(z_val) + fd_eps_z)
        zm = max(z_min, float(z_val) - fd_eps_z)
        if zp == zm:
            return 0.0
        fp, _ = objective(zp)
        fm, _ = objective(zm)
        return (fp - fm) / (zp - zm)

    best_z = z
    best_score, best_details = objective(best_z)
    current_score, current_details = best_score, best_details

    print("=== Gradient Descent: GOAL_TOP_Z (depth fixed 0.0) ===")
    print(f"Bounds: Z in [{z_min}, {z_max}]")
    print(f"Init:   Z={z:.4f}, score={current_score:.4f}")
    for cid in sorted(current_details.keys()):
        d = current_details[cid]
        print(
            f"  cam{cid}: mode={d['mode']} mean={d['all_mean_err']:.2f}px "
            f"max={d['all_max_err']:.2f}px score={d['score']:.4f}"
        )

    for it in range(1, max_iters + 1):
        grad = float(finite_diff_grad(z))
        gabs = abs(grad)
        print(f"\nIter {it:02d}: grad={grad:.6f}")
        if gabs < grad_tol:
            print("Gradient magnitude below threshold. Stopping.")
            break

        direction = grad / (gabs + 1e-12)
        step = float(lr)
        improved = False
        trial_z = z
        trial_score = current_score
        trial_details = current_details

        while step >= 1e-3:
            candidate = clamp_z(z - step * direction, z_min, z_max)
            cand_score, cand_details = objective(candidate)
            if cand_score < current_score:
                improved = True
                trial_z = candidate
                trial_score = cand_score
                trial_details = cand_details
                break
            step *= 0.5

        if not improved:
            print("No improving step found. Stopping.")
            break

        z = trial_z
        current_score = trial_score
        current_details = trial_details
        print(f"  accepted: step={step:.4f} -> Z={z:.4f}, score={current_score:.4f}")
        for cid in sorted(current_details.keys()):
            d = current_details[cid]
            print(
                f"    cam{cid}: mode={d['mode']} mean={d['all_mean_err']:.2f}px "
                f"max={d['all_max_err']:.2f}px"
            )

        if current_score < best_score:
            best_z = z
            best_score = current_score
            best_details = current_details

    print("\n=== Best parameter found ===")
    print(f"GOAL_TOP_Z={best_z:.4f}")
    print(f"GOAL_TOP_DEPTH_M={GOAL_TOP_DEPTH_M:.1f} (fixed)")
    print(f"objective={best_score:.4f}")
    for cid in sorted(best_details.keys()):
        d = best_details[cid]
        print(
            f"  cam{cid}: mode={d['mode']} mean={d['all_mean_err']:.2f}px "
            f"max={d['all_max_err']:.2f}px"
        )

    print("\nRun next with:")
    print("  $env:INCLUDE_GOAL_TOP_POINTS='1'")
    print(f"  $env:GOAL_TOP_Z='{best_z:.4f}'")
    print("  python 1_cameraCalibration/phase1_make_world_points_json_clean.py")
    print("  python 1_cameraCalibration/phase1_refine_intrinsics_distortion.py")
    print("  python 1_cameraCalibration/extrinsics.py")
    print("  python 1_cameraCalibration/phase1_verify_reprojection.py")


if __name__ == "__main__":
    main()
