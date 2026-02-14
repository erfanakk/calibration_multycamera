#homography.py
import os
import cv2
import sys
import json
import numpy as np
from cameraInfo import *

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *

coordinates_by_camera = read_json_file_and_structure_data(PATH_JSON_DISTORTED)
camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

# -------- Homography pruning controls --------
ENABLE_HOMOGRAPHY_PRUNING = True
HOMO_MAX_ITERS = 6
HOMO_SIGMA_MULT = 2.0
HOMO_ABS_ERR_PX = 35.0
HOMO_FORCE_ERR_PX = 45.0
HOMO_MAX_REMOVE_TOTAL = 100
HOMO_MAX_REMOVE_PER_ITER = 2
HOMO_MIN_POINTS = 8
HOMO_MAX_GROWTH_FACTOR = 1.15



def find_common_points(camera_number_1: int, camera_number_2: int):
    """
    Finds common world points between two cameras and retrieves their corresponding image points.

    Parameters:
        camera_number_1 (int): first camera number.
        camera_number_2 (int): second camera number.

    Returns:
        tuple: (points_cam1, points_cam2, point_ids) for common correspondences.
    """
    
    key_1 = str(camera_number_1)
    key_2 = str(camera_number_2)

    if key_1 not in coordinates_by_camera or key_2 not in coordinates_by_camera:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), []

    with open(PATH_JSON_DISTORTED, "r") as f:
        raw_json = json.load(f)

    pts_1 = raw_json.get(key_1, {}).get("points", [])
    pts_2 = raw_json.get(key_2, {}).get("points", [])
    if len(pts_1) == 0 or len(pts_2) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), []

    # Prefer stable ID matching when available; fallback to world-coordinate matching.
    if all("id" in p for p in pts_1) and all("id" in p for p in pts_2):
        map_1 = {int(p["id"]): p["image_coordinate"] for p in pts_1}
        map_2 = {int(p["id"]): p["image_coordinate"] for p in pts_2}
        common_ids = sorted(set(map_1.keys()) & set(map_2.keys()))
        points_1 = np.array([map_1[i] for i in common_ids], dtype=np.float32)
        points_2 = np.array([map_2[i] for i in common_ids], dtype=np.float32)
        return points_1, points_2, common_ids

    world_points_1 = np.array(coordinates_by_camera[key_1]["world_coordinates"], dtype=np.float32)
    image_points_1 = np.array(coordinates_by_camera[key_1]["image_coordinates"], dtype=np.float32)
    world_points_2 = np.array(coordinates_by_camera[key_2]["world_coordinates"], dtype=np.float32)
    image_points_2 = np.array(coordinates_by_camera[key_2]["image_coordinates"], dtype=np.float32)

    points_1 = []
    points_2 = []
    point_ids = []
    for pos1, elem1 in enumerate(world_points_1):
        for pos2, elem2 in enumerate(world_points_2):
            if np.allclose(elem1, elem2, atol=1e-3):
                points_1.append(image_points_1[pos1])
                points_2.append(image_points_2[pos2])
                point_ids.append(None)

    return np.array(points_1, np.float32), np.array(points_2, np.float32), point_ids


def find_camera_image(camera_number):
    candidates = [
        os.path.join(PATH_FRAME_DISTORTED, f"cam_{camera_number}.png"),
        os.path.join(PATH_FRAME_DISTORTED, f"cam_{camera_number}.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, f"cam_{camera_number}.jpeg"),
        os.path.join(PATH_FRAME_DISTORTED, f"{camera_number}.png"),
        os.path.join(PATH_FRAME_DISTORTED, f"{camera_number}.jpg"),
        os.path.join(PATH_FRAME_DISTORTED, f"{camera_number}.jpeg"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def compute_homography_errors(src_points, dst_points, homography):
    projected = cv2.perspectiveTransform(src_points.reshape(-1, 1, 2), homography).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst_points, axis=1)
    return errors


def estimate_homography_with_pruning(points_src, points_dst, point_ids):
    active = np.arange(len(points_src), dtype=np.int32)
    removed = []
    history = []
    budget = min(HOMO_MAX_REMOVE_TOTAL, max(0, len(active) - HOMO_MIN_POINTS))

    for it in range(1, HOMO_MAX_ITERS + 1):
        if len(active) < 4:
            break

        src = points_src[active]
        dst = points_dst[active]
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None:
            break

        err_active = compute_homography_errors(src, dst, H)
        err_all = compute_homography_errors(points_src, points_dst, H)

        cand = {
            "iter": it,
            "H": H,
            "active": active.copy(),
            "mean_err": float(err_active.mean()),
            "max_err": float(err_active.max()),
            "all_mean_err": float(err_all.mean()),
            "all_max_err": float(err_all.max()),
            "errors": err_active.copy(),
            "removed": list(removed),
            "removed_count": len(removed),
            "kept_count": len(active),
        }
        history.append(cand)

        if not ENABLE_HOMOGRAPHY_PRUNING:
            break
        if len(active) <= HOMO_MIN_POINTS:
            break

        remaining_budget = budget - len(removed)
        if remaining_budget <= 0:
            break

        std_err = float(np.std(err_active))
        threshold = max(HOMO_ABS_ERR_PX, cand["mean_err"] + HOMO_SIGMA_MULT * std_err)
        bad_local = np.where((err_active > threshold) | (err_active > HOMO_FORCE_ERR_PX))[0]
        if len(bad_local) == 0:
            break

        keep_floor = len(active) - HOMO_MIN_POINTS
        remove_n = min(len(bad_local), remaining_budget, HOMO_MAX_REMOVE_PER_ITER, keep_floor)
        if remove_n <= 0:
            break

        ranked = bad_local[np.argsort(-err_active[bad_local])]
        remove_local = ranked[:remove_n]
        remove_global = active[remove_local]

        for loc, gidx in zip(remove_local.tolist(), remove_global.tolist()):
            removed.append({
                "iter": it,
                "id": point_ids[gidx] if gidx < len(point_ids) else None,
                "error_px": float(err_active[loc]),
                "src": points_src[gidx].tolist(),
                "dst": points_dst[gidx].tolist(),
            })

        keep_mask = np.ones(len(active), dtype=bool)
        keep_mask[remove_local] = False
        active = active[keep_mask]

    if not history:
        return None, None

    baseline_max = history[0]["all_max_err"]
    guarded = [c for c in history if c["all_max_err"] <= baseline_max * HOMO_MAX_GROWTH_FACTOR]
    pool = guarded if guarded else history
    best = min(
        pool,
        key=lambda c: (
            c["all_mean_err"] + 0.08 * c["all_max_err"],
            c["all_max_err"],
            c["all_mean_err"],
            c["mean_err"],
            c["removed_count"],
        ),
    )
    best["kept_ids"] = [point_ids[i] if i < len(point_ids) else None for i in best["active"]]
    return best["H"], best


def print_homography_report(camera_number_1, camera_number_2, report):
    print(
        f"Homography {camera_number_1}->{camera_number_2}: "
        f"kept={report['kept_count']} removed={report['removed_count']} "
        f"inlier_mean={report['mean_err']:.2f}px inlier_max={report['max_err']:.2f}px "
        f"all_mean={report['all_mean_err']:.2f}px all_max={report['all_max_err']:.2f}px"
    )
    if report["removed_count"] > 0:
        print("  Removed correspondences:")
        for r in report["removed"]:
            print(
                f"    iter={r['iter']} ID={r['id']} err={r['error_px']:.2f}px "
                f"src={r['src']} dst={r['dst']}"
            )
    err = report["errors"]
    order = np.argsort(-err)
    print("  Worst kept correspondences:")
    for k in range(min(5, len(order))):
        i = int(order[k])
        pid = report["kept_ids"][i]
        print(
            f"    #{k+1}: ID={pid} err={err[i]:.2f}px"
        )


def homography_undistorted_cameras(points_1, points_2, point_ids, camera_number_1, camera_number_2):
    """
    Calculates the homography matrix between two cameras using their undistorted common points.

    Parameters:
        points_1 (numpy.ndarray): image points from the first camera.
        points_2 (numpy.ndarray): image points from the second camera.
        camera_number_1 (int): first camera number.
        camera_number_2 (int): second camera number.

    Returns:
        numpy.ndarray: homography matrix between the two cameras.
    """
    
    camera_info_1, _ = take_info_camera(camera_number_1, camera_infos)
    camera_info_2, _ = take_info_camera(camera_number_2, camera_infos)

    if points_1.shape[0] < 4 or points_2.shape[0] < 4:
        print(f"Too few points to compute the homography map between cam {camera_number_1} - {camera_number_2}")
        hom = None
    else:
        if camera_number_1 != 0:
            points_1_undistorted = cv2.undistortPoints(
                points_1.reshape(-1, 1, 2), camera_info_1.mtx, camera_info_1.dist, P=camera_info_1.newcameramtx
            ).reshape(-1, 2)
        else:
            points_1_undistorted = points_1.reshape(-1, 2)

        if camera_number_2 != 0:
            points_2_undistorted = cv2.undistortPoints(
                points_2.reshape(-1, 1, 2), camera_info_2.mtx, camera_info_2.dist, P=camera_info_2.newcameramtx
            ).reshape(-1, 2)
        else:
            points_2_undistorted = points_2.reshape(-1, 2)

        hom, report = estimate_homography_with_pruning(points_1_undistorted, points_2_undistorted, point_ids)
        if hom is None:
            return None

        report["H"] = hom
        print_homography_report(camera_number_1, camera_number_2, report)
    
    return hom


def calculate_homography_all_cameras():
    """
    Computes homography matrices for all pairs of cameras and saves them in a pkl file.
    """
    
    HomographyInfolist = []
    cameras = VALID_CAMERA_NUMBERS.copy()

    has_court_image = find_camera_image(0) is not None
    has_court_points = "0" in coordinates_by_camera
    if has_court_points:
        cameras.append(0)  # Add court as virtual camera only if present in JSON
    elif has_court_image:
        print("[INFO] cam_0 image found, but camera 0 points are missing in JSON. Computing homography only for real cameras.")

    cameras = sorted(set(cameras))

    for camera_number_1 in cameras:
        for camera_number_2 in cameras:
            if camera_number_1 == camera_number_2:
                continue

            points_1, points_2, point_ids = find_common_points(camera_number_1, camera_number_2)
            if points_1.shape[0] < 4 or points_2.shape[0] < 4:
                print(
                    f"Skipping homography {camera_number_1}->{camera_number_2}: "
                    f"common points={min(points_1.shape[0], points_2.shape[0])}"
                )
                homographyMatrix = None
            else:
                homographyMatrix = homography_undistorted_cameras(
                    points_1, points_2, point_ids, camera_number_1, camera_number_2
                )

            homographyInfo = HomographyInfo(camera_number_1, camera_number_2)
            homographyInfo.homography = homographyMatrix
            HomographyInfolist.append(homographyInfo)
    
    os.makedirs(os.path.dirname(PATH_HOMOGRAPHY_MATRIX), exist_ok=True)
    save_pickle(HomographyInfolist, PATH_HOMOGRAPHY_MATRIX)


def test_homography():
    """
    Loads homography matrices and allows user to interactively test homographies by selecting points on images.
    """
    homographyInfos = load_pickle(PATH_HOMOGRAPHY_MATRIX)
    cameras_info = load_pickle(PATH_CALIBRATION_MATRIX)
    
    def mouse_callback(event, x, y, flags, param):
        """
        Mouse callback to show corresponding points in two camera views when clicked.
        
        Parameters:
            event (int): type of mouse event (e.g., left button down).
            x (int): x-coordinate of the mouse click.
            y (int): y-coordinate of the mouse click.
            flags (int): additional flags for the mouse event.
            param (tuple): additional parameters for the callback (unused).
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            x_original = x / scale_factor_src
            y_original = y / scale_factor_src

            if camera_src != 0:
                point = np.array([[x_original + camera_info_1.roi[0], y_original + camera_info_1.roi[1]]], dtype=np.float32)
            else:
                point = np.array([[x_original, y_original]], dtype=np.float32)

            point_transformed = cv2.perspectiveTransform(point.reshape(-1, 1, 2), homography).reshape(-1, 2)

            x_transformed = point_transformed[0][0] - (camera_info_2.roi[0] if camera_dst != 0 else 0)
            y_transformed = point_transformed[0][1] - (camera_info_2.roi[1] if camera_dst != 0 else 0)

            x_transformed_resized = int(x_transformed * scale_factor_dst)
            y_transformed_resized = int(y_transformed * scale_factor_dst)

            cv2.circle(img_src_resized, (int(x), int(y)), 15, (0, 255, 0), -1)
            cv2.circle(img_dst_resized, (x_transformed_resized, y_transformed_resized), 15, (0, 255, 0), -1)

            concatenated_image = cv2.hconcat([img_src_resized, img_dst_resized])
            cv2.imshow(f"Camera {camera_src} and {camera_dst}", concatenated_image)

    for homographyInfo in homographyInfos:
        camera_src = homographyInfo.camera_number_1
        camera_dst = homographyInfo.camera_number_2
        homography = homographyInfo.homography
        
        if homography is None:
            print(f"No homography available for cameras {camera_src} and {camera_dst}")
            continue
        
        src_path = find_camera_image(camera_src)
        dst_path = find_camera_image(camera_dst)
        img_src = cv2.imread(src_path) if src_path else None
        img_dst = cv2.imread(dst_path) if dst_path else None
        
        if camera_src != 0:
            camera_info_1, _ = take_info_camera(camera_src, cameras_info)
            img_src = undistorted(img_src, camera_info_1)
        if camera_dst != 0:
            camera_info_2, _ = take_info_camera(camera_dst, cameras_info)
            img_dst = undistorted(img_dst, camera_info_2)
        
        if img_src is None or img_dst is None:
            print(f"Could not load images for cameras {camera_src} and {camera_dst}")
            continue

        height_src, width_src = img_src.shape[:2]
        height_dst, width_dst = img_dst.shape[:2]
        desired_height = max(height_src, height_dst)
        scale_factor_src = desired_height / height_src
        scale_factor_dst = desired_height / height_dst

        img_src_resized = cv2.resize(img_src, (int(width_src * scale_factor_src), desired_height))
        img_dst_resized = cv2.resize(img_dst, (int(width_dst * scale_factor_dst), desired_height))

        concatenated_image = cv2.hconcat([img_src_resized, img_dst_resized])

        cv2.namedWindow(f"Camera {camera_src} and {camera_dst}")
        cv2.setMouseCallback(f"Camera {camera_src} and {camera_dst}", mouse_callback)

        cv2.imshow(f"Camera {camera_src} and {camera_dst}", concatenated_image)
        
        print(f"Click on the image from Camera {camera_src} to see the corresponding point on Camera {camera_dst}")
        print("Press 'q' to move to the next pair of cameras or exit")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('s'):
                break
        
        cv2.destroyAllWindows()


if __name__ == '__main__':

    calculate_homography_all_cameras()
    
    test_homography()
