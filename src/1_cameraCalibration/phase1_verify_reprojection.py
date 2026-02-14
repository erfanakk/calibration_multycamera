import os
import re
import json
import cv2
import numpy as np
import sys

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.config import (
    PATH_JSON_DISTORTED,
    PATH_CALIBRATION_MATRIX,
    PATH_FRAME_DISTORTED,
    VALID_CAMERA_NUMBERS,
)
from utils.utils import load_pickle

# If True, ignore all Z>0 points in the verification report.
IGNORE_Z_GT_0 = False

# RANSAC settings for robust pose estimation during verification.
RANSAC_REPROJ_ERROR_PX = 10.0
RANSAC_ITERATIONS = 5000
RANSAC_CONFIDENCE = 0.999

# World->ID fallback when "id" is missing in JSON.
WORLD_ID = {
    (0.0, 0.0, 0.0): 1,
    (0.0, 7.0, 0.0): 2,
    (7.0, 7.0, 0.0): 3,
    (7.0, 12.75, 0.0): 4,
    (7.0, 18.5, 0.0): 5,
    (0.0, 18.5, 0.0): 6,
    (0.0, 10.5, 0.0): 7,
    (0.0, 10.5, 2.0): 8,
    (0.0, 15.0, 2.0): 9,
    (0.0, 15.0, 0.0): 10,
    (0.0, 25.5, 0.0): 11,
    (22.5, 25.5, 0.0): 12,
    (22.5, 12.75, 0.0): 13,
    (22.5, 0.0, 0.0): 14,
    (45.0, 0.0, 0.0): 15,
    (45.0, 7.0, 0.0): 16,
    (38.0, 7.0, 0.0): 17,
    (38.0, 12.75, 0.0): 18,
    (38.0, 18.5, 0.0): 19,
    (45.0, 18.5, 0.0): 20,
    (45.0, 15.0, 0.0): 21,
    (45.0, 15.0, 2.0): 22,
    (45.0, 10.5, 2.0): 23,
    (45.0, 10.5, 0.0): 24,
    (45.0, 25.5, 0.0): 25,
}


def key3(xyz):
    return (round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3))


def find_frame_for_camera(camera_number):
    for name in [f"{camera_number}.png", f"{camera_number}.jpg", f"{camera_number}.jpeg"]:
        p = os.path.join(PATH_FRAME_DISTORTED, name)
        if os.path.exists(p):
            return p

    for fn in os.listdir(PATH_FRAME_DISTORTED):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        nums = re.findall(r"\d+", fn)
        if nums and int(nums[0]) == camera_number:
            return os.path.join(PATH_FRAME_DISTORTED, fn)

    raise FileNotFoundError(f"No frame found for camera {camera_number} in {PATH_FRAME_DISTORTED}")


def get_cam(camera_infos, cam_id):
    for c in camera_infos:
        if c.camera_number == cam_id:
            return c
    return None


def infer_pid(point):
    if "id" in point and point["id"] is not None:
        return int(point["id"])
    return WORLD_ID.get(key3(point["world_coordinate"]), None)


def solve_pnp_robust(world, image, K, dist):
    def pose_reproj_key(rvec, tvec):
        proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
        proj = proj.reshape(-1, 2)
        err = np.linalg.norm(proj - image.reshape(-1, 2), axis=1)
        return float(np.mean(err)), float(np.max(err))

    if len(world) < 6:
        ok, rvec, tvec = cv2.solvePnP(
            world, image.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        return ok, rvec, tvec, None

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world,
        image.reshape(-1, 1, 2),
        K,
        dist,
        useExtrinsicGuess=False,
        iterationsCount=RANSAC_ITERATIONS,
        reprojectionError=RANSAC_REPROJ_ERROR_PX,
        confidence=RANSAC_CONFIDENCE,
        flags=cv2.SOLVEPNP_EPNP,
    )
    candidates = []

    if ok:
        if inliers is not None and len(inliers) >= 6:
            inlier_idx = inliers.ravel().astype(int)
            rvec, tvec = cv2.solvePnPRefineLM(
                world[inlier_idx],
                image[inlier_idx].reshape(-1, 1, 2),
                K,
                dist,
                rvec,
                tvec,
            )
        mean_err, max_err = pose_reproj_key(rvec, tvec)
        candidates.append((mean_err, max_err, rvec, tvec, inliers))

    ok_iter, rvec_iter, tvec_iter = cv2.solvePnP(
        world, image.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if ok_iter:
        mean_err, max_err = pose_reproj_key(rvec_iter, tvec_iter)
        candidates.append((mean_err, max_err, rvec_iter, tvec_iter, None))

    if not candidates:
        return False, None, None, None

    _, _, best_rvec, best_tvec, best_inliers = min(candidates, key=lambda c: (c[0], c[1]))
    return True, best_rvec, best_tvec, best_inliers


def main():
    with open(PATH_JSON_DISTORTED, "r") as f:
        data = json.load(f)

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    out_dir = os.path.join(os.path.dirname(PATH_FRAME_DISTORTED), "reprojection_check")
    os.makedirs(out_dir, exist_ok=True)
    print("Saving overlays to:", out_dir)

    for cam_id in VALID_CAMERA_NUMBERS:
        cam_key = str(cam_id)
        if cam_key not in data:
            print(f"[WARN] Camera {cam_id} missing in JSON, skipping.")
            continue

        cam = get_cam(camera_infos, cam_id)
        if cam is None:
            print(f"[WARN] Camera {cam_id} missing in calibration.pkl, skipping.")
            continue

        frame_path = find_frame_for_camera(cam_id)
        frame = cv2.imread(frame_path)
        if frame is None:
            raise FileNotFoundError(f"Cannot read frame: {frame_path}")

        raw_points = data[cam_key]["points"]
        pts_list = []
        for p in raw_points:
            z = float(p["world_coordinate"][2])
            if IGNORE_Z_GT_0 and z > 0:
                continue
            pts_list.append(p)

        if len(pts_list) < 6:
            print(f"[WARN] Camera {cam_id}: too few points after filtering ({len(pts_list)}), skipping.")
            continue

        world = np.array([p["world_coordinate"] for p in pts_list], dtype=np.float32)
        img2d = np.array([p["image_coordinate"] for p in pts_list], dtype=np.float32)
        pids = [infer_pid(p) for p in pts_list]

        K = np.array(cam.mtx, dtype=np.float64)
        dist = np.array(cam.dist, dtype=np.float64)

        ok, rvec, tvec, inliers = solve_pnp_robust(world, img2d, K, dist)
        if not ok:
            print(f"[ERROR] solvePnP failed for cam {cam_id}")
            continue

        proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
        proj = proj.reshape(-1, 2)

        errors = np.linalg.norm(proj - img2d, axis=1)
        mean_err = float(errors.mean())
        max_err = float(errors.max())
        print(f"\nCamera {cam_id}: mean error={mean_err:.2f}px, max error={max_err:.2f}px")

        if inliers is not None:
            print(f"Inliers (RANSAC): {len(inliers)}/{len(world)}")

        idx_sorted = np.argsort(-errors)
        print("Worst points:")
        for k in range(min(8, len(errors))):
            i = int(idx_sorted[k])
            pid = pids[i]
            print(
                f"  #{k+1}: PID={pid} err={errors[i]:.2f}px"
                f"  world={world[i].tolist()}"
                f"  click={img2d[i].tolist()}"
                f"  proj={proj[i].tolist()}"
            )

        suggest_threshold = max(30.0, mean_err * 1.35)
        suggest = []
        for i in idx_sorted:
            if errors[int(i)] < suggest_threshold:
                break
            pid = pids[int(i)]
            if pid is not None:
                suggest.append(int(pid))
        if suggest:
            suggest = sorted(list(set(suggest)))
            print(f"Suggested re-click/remove IDs (> {suggest_threshold:.1f}px): {suggest}")

        vis = frame.copy()
        for (u, v), (x, y), pid, e in zip(img2d, proj, pids, errors):
            u_i, v_i = int(round(u)), int(round(v))
            x_i, y_i = int(round(x)), int(round(y))
            cv2.circle(vis, (u_i, v_i), 10, (0, 0, 255), 2)
            cv2.circle(vis, (x_i, y_i), 10, (0, 255, 0), 2)
            cv2.line(vis, (u_i, v_i), (x_i, y_i), (0, 255, 255), 2)
            if pid is not None:
                cv2.putText(vis, str(pid), (u_i + 8, v_i - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if e >= suggest_threshold:
                cv2.putText(vis, "BAD", (x_i + 6, y_i + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.putText(
            vis,
            f"Cam {cam_id} red=click green=proj yellow=error  mean={mean_err:.2f}px max={max_err:.2f}px",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        out_path = os.path.join(out_dir, f"camera{cam_id}_reprojection.png")
        cv2.imwrite(out_path, vis)
        print("Saved:", out_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
