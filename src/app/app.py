from flask import Flask, render_template, jsonify, request, Response
import cv2
import numpy as np
import os
import sys
import torch
import random
import importlib
import threading

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *
from ultralytics import YOLO


os.environ['APP_SHOW_DISTORTED'] = '1'

app = Flask(__name__, static_folder=PATH_STATIC)

YOLO_INPUT_SIZE = 1600

pathWeight = os.path.join(PATH_WEIGHT, 'best_det2.pt')
model = YOLO(pathWeight)

if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

selected_cameras = {
    "camera_src": 1,
    "camera_dst": 2
}

APP_CROP_UNDISTORTED = os.environ.get("APP_CROP_UNDISTORTED", "0").strip().lower() in {"1", "true", "yes", "on"}
APP_SHOW_DISTORTED = os.environ.get("APP_SHOW_DISTORTED", "1").strip().lower() in {"1", "true", "yes", "on"}


_cache = {
    "calib_mtime": None,
    "calib": None,
    "homo_mtime": None,
    "homo": None,
}


def _load_cached_pickle(path, mtime_key, value_key):
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None

    if _cache[mtime_key] != mtime or _cache[value_key] is None:
        _cache[value_key] = load_pickle(path)
        _cache[mtime_key] = mtime
    return _cache[value_key]


def get_camera_infos():
    return _load_cached_pickle(PATH_CALIBRATION_MATRIX, "calib_mtime", "calib")


def get_homography_infos():
    return _load_cached_pickle(PATH_HOMOGRAPHY_MATRIX, "homo_mtime", "homo")


def get_roi_offset(camera_info):
    if not APP_CROP_UNDISTORTED:
        return 0, 0
    roi = getattr(camera_info, "roi", None)
    if roi is None or len(roi) != 4:
        return 0, 0
    return int(roi[0]), int(roi[1])


def draw_point(image, x, y):
    radius = max(6, int((image.shape[0] + image.shape[1]) / 220))
    cv2.circle(image, (int(x), int(y)), radius, (0, 255, 0), -1)


def distorted_to_model(points_xy, camera_info):
    """
    Convert distorted pixel coordinates to the undistorted/model pixel coordinates
    used when homographies were estimated (P = camera_info.newcameramtx).
    """
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    model_pts = cv2.undistortPoints(pts, camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx)
    return model_pts.reshape(-1, 2)


def model_to_distorted(points_xy, camera_info):
    """
    Convert undistorted/model pixel coordinates back to distorted image pixels.
    """
    target = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    # Start from target pixels as initial guess.
    estimate = target.copy()
    eps = 1.0
    max_iter = 15

    for _ in range(max_iter):
        und = cv2.undistortPoints(
            estimate.reshape(-1, 1, 2), camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx
        ).reshape(-1, 2)
        err = target - und
        if np.max(np.linalg.norm(err, axis=1)) < 1e-3:
            break

        # Numerical Jacobian d(undistorted)/d(distorted) per point.
        est_dx = estimate.copy()
        est_dx[:, 0] += eps
        und_dx = cv2.undistortPoints(
            est_dx.reshape(-1, 1, 2), camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx
        ).reshape(-1, 2)

        est_dy = estimate.copy()
        est_dy[:, 1] += eps
        und_dy = cv2.undistortPoints(
            est_dy.reshape(-1, 1, 2), camera_info.mtx, camera_info.dist, P=camera_info.newcameramtx
        ).reshape(-1, 2)

        j_col_x = (und_dx - und) / eps
        j_col_y = (und_dy - und) / eps

        for i in range(len(estimate)):
            J = np.array(
                [
                    [j_col_x[i, 0], j_col_y[i, 0]],
                    [j_col_x[i, 1], j_col_y[i, 1]],
                ],
                dtype=np.float32,
            )
            e = err[i]
            try:
                delta = np.linalg.solve(J, e)
            except np.linalg.LinAlgError:
                delta = np.linalg.pinv(J) @ e
            delta = np.clip(delta, -50.0, 50.0)
            estimate[i] += delta.astype(np.float32)

    return estimate


def find_camera_frame(camera_number):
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


def ret_homography(camera_src, camera_dst):
    inter_info = get_homography_infos()
    if inter_info is None:
        return None
    inter_camera_info = next((inter for inter in inter_info if inter.camera_number_1 == camera_src and inter.camera_number_2 == camera_dst), None)
    if inter_camera_info is None:
        return None
    return inter_camera_info.homography

@app.route('/')
def index():
    return render_template('index.html', css_path=PATH_CSS, available_cameras=VALID_CAMERA_NUMBERS)

@app.route('/set_cameras', methods=['POST'])
def set_cameras():
    global selected_cameras
    selected_cameras['camera_src'] = int(request.json['camera_src'])
    selected_cameras['camera_dst'] = int(request.json['camera_dst'])
    return jsonify(success=True)

@app.route('/get_images')
def get_images():
    generated = [
        "src_img.png",
        "dst_img.png",
        "court_img.jpg",
        "src_img_updated.png",
        "dst_img_updated.png",
        "court_img_updated.jpg",
    ]
    for file_name in generated:
        file_path = os.path.join(PATH_STATIC, file_name)
        if os.path.isfile(file_path):
            os.remove(file_path)

    cameras_info = get_camera_infos()
    if cameras_info is None:
        return jsonify(error=f"Calibration file not found: {PATH_CALIBRATION_MATRIX}")

    camera_src = selected_cameras['camera_src']
    camera_dst = selected_cameras['camera_dst']

    src_path = find_camera_frame(camera_src)
    dst_path = find_camera_frame(camera_dst)

    if src_path is None or dst_path is None:
        return jsonify(error=f"Missing source/destination frame for cameras {camera_src}/{camera_dst}")

    img_src = cv2.imread(src_path)
    img_dst = cv2.imread(dst_path)
    img_court = cv2.imread(PATH_COURT)

    if img_src is None or img_dst is None or img_court is None:
        return jsonify(error="Could not load source/destination/court image")

    camera_info_1, _ = take_info_camera(camera_src, cameras_info)
    camera_info_2, _ = take_info_camera(camera_dst, cameras_info)

    if camera_info_1 is None or camera_info_2 is None:
        return jsonify(error=f"Camera calibration missing for camera {camera_src} or {camera_dst}")

    if not APP_SHOW_DISTORTED:
        img_src = undistorted(img_src, camera_info_1, crop_to_roi=APP_CROP_UNDISTORTED)
        img_dst = undistorted(img_dst, camera_info_2, crop_to_roi=APP_CROP_UNDISTORTED)

    success_src = cv2.imwrite(os.path.join(PATH_STATIC, 'src_img.png'), img_src)
    success_dst = cv2.imwrite(os.path.join(PATH_STATIC, 'dst_img.png'), img_dst)
    success_court = cv2.imwrite(os.path.join(PATH_STATIC, 'court_img.jpg'), img_court)

    if not success_src or not success_dst or not success_court:
        return jsonify(error="Could not save generated images")

    return jsonify(
        src_img='static/src_img.png',
        dst_img='static/dst_img.png',
        court_img='static/court_img.jpg'
    )

@app.route('/project_point', methods=['POST'])
def project_point():
    data = request.json
    x = int(data['x'])
    y = int(data['y'])

    print(f"Received point: ({x}, {y})")

    camera_src = selected_cameras['camera_src']
    camera_dst = selected_cameras['camera_dst']

    cameras_info = get_camera_infos()
    if cameras_info is None:
        return jsonify(error=f"Calibration file not found: {PATH_CALIBRATION_MATRIX}")

    homography = ret_homography(camera_src, camera_dst)
    homography_court = ret_homography(camera_src, 0)

    if homography is None:
        return jsonify(error=f"No homography available for cameras {camera_src} and {camera_dst}")

    camera_info_1, _ = take_info_camera(camera_src, cameras_info)
    camera_info_2, _ = take_info_camera(camera_dst, cameras_info)
    if camera_info_1 is None or camera_info_2 is None:
        return jsonify(error=f"Camera calibration missing for camera {camera_src} or {camera_dst}")

    src_off_x, src_off_y = get_roi_offset(camera_info_1)
    dst_off_x, dst_off_y = get_roi_offset(camera_info_2)
    if APP_SHOW_DISTORTED:
        point = distorted_to_model([[x, y]], camera_info_1).astype(np.float32)
    else:
        point = np.array([[x + src_off_x, y + src_off_y]], dtype=np.float32)
    
    point_transformed = cv2.perspectiveTransform(point.reshape(-1, 1, 2), homography).reshape(-1, 2)
    point_transformed_court = None
    if homography_court is not None:
        point_transformed_court = cv2.perspectiveTransform(point.reshape(-1, 1, 2), homography_court).reshape(-1, 2)
    
    img_src = cv2.imread(os.path.join(PATH_STATIC, 'src_img.png'))
    img_dst = cv2.imread(os.path.join(PATH_STATIC, 'dst_img.png'))
    img_court = cv2.imread(os.path.join(PATH_STATIC, 'court_img.jpg'))
    if img_src is None or img_dst is None or img_court is None:
        return jsonify(error="Generated images are missing. Click 'Load Images' first.")

    draw_point(img_src, x, y)
    
    if APP_SHOW_DISTORTED:
        point_transformed_disp = model_to_distorted(point_transformed, camera_info_2)[0]
        x_transformed = int(point_transformed_disp[0])
        y_transformed = int(point_transformed_disp[1])
    else:
        x_transformed = int(point_transformed[0][0] - dst_off_x)
        y_transformed = int(point_transformed[0][1] - dst_off_y)
    x_transformed_court = None
    y_transformed_court = None
    if point_transformed_court is not None:
        x_transformed_court = int(point_transformed_court[0][0])
        y_transformed_court = int(point_transformed_court[0][1])
            
    draw_point(img_dst, x_transformed, y_transformed)
    if x_transformed_court is not None and y_transformed_court is not None:
        draw_point(img_court, x_transformed_court, y_transformed_court)

    # Save updated images
    cv2.imwrite(os.path.join(PATH_STATIC, 'src_img_updated.png'), img_src)
    cv2.imwrite(os.path.join(PATH_STATIC, 'dst_img_updated.png'), img_dst)
    cv2.imwrite(os.path.join(PATH_STATIC, 'court_img_updated.jpg'), img_court)
    
    # Return relative paths (static/...) instead of absolute paths
    return jsonify(
        src_img='static/src_img_updated.png',
        dst_img='static/dst_img_updated.png',
        court_img='static/court_img_updated.jpg',
        x_transformed=x_transformed,
        y_transformed=y_transformed,
        x_transformed_court=x_transformed_court,
        y_transformed_court=y_transformed_court,
        warning=None if homography_court is not None else f"No homography available for camera {camera_src} -> court (0)"
    )


@app.route('/project_point_from_court', methods=['POST'])
def project_point_from_court():
    data = request.json
    x = int(data['x'])
    y = int(data['y'])

    print(f"Received court point: ({x}, {y})")

    camera_src = selected_cameras['camera_src']
    camera_dst = selected_cameras['camera_dst']

    cameras_info = get_camera_infos()
    if cameras_info is None:
        return jsonify(error=f"Calibration file not found: {PATH_CALIBRATION_MATRIX}")

    homography_court_to_src = ret_homography(0, camera_src)
    homography_court_to_dst = ret_homography(0, camera_dst)

    if homography_court_to_src is None and homography_court_to_dst is None:
        return jsonify(error=f"No homography available for court (0) -> cameras {camera_src}/{camera_dst}")

    camera_info_1, _ = take_info_camera(camera_src, cameras_info)
    camera_info_2, _ = take_info_camera(camera_dst, cameras_info)
    if camera_info_1 is None or camera_info_2 is None:
        return jsonify(error=f"Camera calibration missing for camera {camera_src} or {camera_dst}")

    point_court = np.array([[x, y]], dtype=np.float32)

    point_on_src = None
    point_on_dst = None

    if homography_court_to_src is not None:
        point_on_src = cv2.perspectiveTransform(point_court.reshape(-1, 1, 2), homography_court_to_src).reshape(-1, 2)[0]

    if homography_court_to_dst is not None:
        point_on_dst = cv2.perspectiveTransform(point_court.reshape(-1, 1, 2), homography_court_to_dst).reshape(-1, 2)[0]

    img_src = cv2.imread(os.path.join(PATH_STATIC, 'src_img.png'))
    img_dst = cv2.imread(os.path.join(PATH_STATIC, 'dst_img.png'))
    img_court = cv2.imread(os.path.join(PATH_STATIC, 'court_img.jpg'))
    if img_src is None or img_dst is None or img_court is None:
        return jsonify(error="Generated images are missing. Click 'Load Images' first.")

    draw_point(img_court, x, y)

    x_src = None
    y_src = None
    x_dst = None
    y_dst = None
    warnings = []
    src_off_x, src_off_y = get_roi_offset(camera_info_1)
    dst_off_x, dst_off_y = get_roi_offset(camera_info_2)

    if point_on_src is not None:
        if APP_SHOW_DISTORTED:
            point_on_src_disp = model_to_distorted([point_on_src], camera_info_1)[0]
            x_src = int(point_on_src_disp[0])
            y_src = int(point_on_src_disp[1])
        else:
            x_src = int(point_on_src[0] - src_off_x)
            y_src = int(point_on_src[1] - src_off_y)
        draw_point(img_src, x_src, y_src)
    else:
        warnings.append(f"No homography available for court (0) -> camera {camera_src}")

    if point_on_dst is not None:
        if APP_SHOW_DISTORTED:
            point_on_dst_disp = model_to_distorted([point_on_dst], camera_info_2)[0]
            x_dst = int(point_on_dst_disp[0])
            y_dst = int(point_on_dst_disp[1])
        else:
            x_dst = int(point_on_dst[0] - dst_off_x)
            y_dst = int(point_on_dst[1] - dst_off_y)
        draw_point(img_dst, x_dst, y_dst)
    else:
        warnings.append(f"No homography available for court (0) -> camera {camera_dst}")

    cv2.imwrite(os.path.join(PATH_STATIC, 'src_img_updated.png'), img_src)
    cv2.imwrite(os.path.join(PATH_STATIC, 'dst_img_updated.png'), img_dst)
    cv2.imwrite(os.path.join(PATH_STATIC, 'court_img_updated.jpg'), img_court)

    return jsonify(
        src_img='static/src_img_updated.png',
        dst_img='static/dst_img_updated.png',
        court_img='static/court_img_updated.jpg',
        x_transformed_src=x_src,
        y_transformed_src=y_src,
        x_transformed_dst=x_dst,
        y_transformed_dst=y_dst,
        warning=' | '.join(warnings) if warnings else None
    )

if __name__ == "__main__":
    app.run(debug=True)
