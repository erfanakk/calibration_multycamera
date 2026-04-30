import re
import os
import cv2
import sys
import logging
import numpy as np
from tqdm import tqdm
from cameraInfo import *

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *

logger = logging.getLogger(__name__)

CHESSBOARD_ROWS = 6
CHESSBOARD_COLS = 9
CHESSBOARD_SQUARE_SIZE_MM = 105.0

CHESSBOARD_SIZES_BY_CAMERA = {
    1: (CHESSBOARD_ROWS, CHESSBOARD_COLS),
    2: (CHESSBOARD_ROWS, CHESSBOARD_COLS)
}

IMAGE_DIRS_BY_CAMERA = {
    1: PATH_CHESS_CAM1,
    2: PATH_CHESS_CAM2
}

IMAGE_FILE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def list_image_files(directory):
    """
    Lists image files in a directory with supported extensions.

    Parameters:
        directory (str): path to the directory containing images.

    Returns:
        list: sorted list of absolute image paths.
    """
    if not os.path.isdir(directory):
        logger.error("Image directory not found: %s", directory)
        return []

    files = []
    for file in os.listdir(directory):
        _, ext = os.path.splitext(file)
        if ext.lower() in IMAGE_FILE_EXTS:
            files.append(os.path.join(directory, file))
    files.sort()
    return files


def find_points_from_images(image_paths, cameraInfo, debug=True):
    """
    Detects and collects chessboard corner points from images for camera calibration.

    Parameters:
        image_paths (list): list of image paths.
        cameraInfo (CameraInfo): camera information object containing chessboard size and camera number.
        debug (bool): if True, saves frames with and without corners marked for debugging.

    Returns:
        tuple: tuple containing object points, image points, and the grayscale version of the last frame.
    """
    
    chess_rows, chess_cols = cameraInfo.chessboard_size
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 40, 0.01)

    objp = np.zeros((chess_rows * chess_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:chess_cols, 0:chess_rows].T.reshape(-1, 2)
    objp *= CHESSBOARD_SQUARE_SIZE_MM

    retObjpoints = []  
    retImgpoints = []  

    if len(image_paths) == 0:
        logger.warning("No images provided for camera %s", cameraInfo.camera_number)
        return retObjpoints, retImgpoints, None

    logger.info("Starting calibrations for camera %s", cameraInfo.camera_number)
    logger.info("Number of images: %s", len(image_paths))

    if debug:
        output_dir_original = f"{PATH_FRAME_SAMPLES_CALIBRATION}/Camera{cameraInfo.camera_number}/originalImages"
        output_dir_original = os.path.join(os.path.dirname(__file__), output_dir_original)
        os.makedirs(output_dir_original, exist_ok=True)
        for file in os.listdir(output_dir_original):
            os.remove(os.path.join(output_dir_original, file))
        
        output_dir_corners = f"{PATH_FRAME_SAMPLES_CALIBRATION}/Camera{cameraInfo.camera_number}/withCorners"
        output_dir_corners = os.path.join(os.path.dirname(__file__), output_dir_corners)
        os.makedirs(output_dir_corners, exist_ok=True)
        for file in os.listdir(output_dir_corners):
            os.remove(os.path.join(output_dir_corners, file))

    last_gray = None
    with tqdm(total=len(image_paths), desc=f"Processing Camera {cameraInfo.camera_number}", unit="image") as pbar:
        for idx, image_path in enumerate(image_paths, start=1):
            img = cv2.imread(image_path)
            if img is None:
                logger.warning("Failed to read image: %s", image_path)
                pbar.update(1)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            last_gray = gray
            ret, corners = cv2.findChessboardCorners(
                gray,
                (chess_cols, chess_rows),
                None,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
            )

            if ret:
                retObjpoints.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (10, 10), (-1, -1), criteria)
                retImgpoints.append(corners2)

                if debug:
                    cv2.imwrite(f"{output_dir_original}/frame{idx:04d}.jpg", img)
                    cv2.drawChessboardCorners(img, (chess_cols, chess_rows), corners2, ret)
                    cv2.imwrite(f"{output_dir_corners}/frame{idx:04d}.jpg", img)
            else:
                logger.debug("Chessboard not found in image: %s", image_path)

            pbar.update(1)

    logger.info(
        "Camera %s: detected chessboards in %s/%s images",
        cameraInfo.camera_number,
        len(retImgpoints),
        len(image_paths)
    )
    return retObjpoints, retImgpoints, last_gray


def compute_calibration_all(camerasInfo, image_dirs_by_camera, debug=True):
    """
    Computes the intrinsic calibration for all cameras by analyzing calibration images.

    Parameters:
        camerasInfo (list): list of CameraInfo objects with camera metadata.
        image_dirs_by_camera (dict): mapping of camera number to image directory.
        debug (bool): if True, saves debug images with chessboard corners.

    Returns:
        list: updated list of CameraInfo objects with calibration parameters.
    """
    
    for camera in camerasInfo:
        camera_number = camera.camera_number
        image_dir = image_dirs_by_camera.get(camera_number)
        if image_dir is None:
            logger.warning("No image directory configured for camera %s", camera_number)
            continue

        image_paths = list_image_files(image_dir)
        if len(image_paths) == 0:
            logger.warning("No images found for camera %s in %s", camera_number, image_dir)
            continue

        camera.objpoints, camera.imgpoints, gray = find_points_from_images(image_paths, camera, debug=debug)

        if len(camera.objpoints) == 0 or gray is None:
            logger.warning("Camera %s not calibrated - No points found", camera_number)
            continue

        ret, camera.mtx, camera.dist, camera.rvecs, camera.tvecs = cv2.calibrateCamera(
            camera.objpoints, camera.imgpoints, gray.shape[::-1], None, None
        )

        if ret:
            h, w = gray.shape[:2]
            camera.newcameramtx, camera.roi = cv2.getOptimalNewCameraMatrix(
                camera.mtx, camera.dist, (w, h), 1, (w, h)
            )
            logger.info("Camera %s calibrated successfully", camera_number)
        else:
            logger.warning("Camera %s not calibrated - Not enough points found", camera_number)
    
    save_pickle(camerasInfo, PATH_CALIBRATION_MATRIX)
    return camerasInfo


def compute_calibration_single(cameraInfo, image_dir, debug=True):
    """
    Computes intrinsic calibration for a single camera using calibration images.

    Parameters:
        cameraInfo (CameraInfo): camera information object for calibration.
        image_dir (str): directory containing calibration images.
        debug (bool): if True, saves debug images with chessboard corners.

    Returns:
        CameraInfo: updated camera information object with calibration parameters.
    """
    image_paths = list_image_files(image_dir)
    if len(image_paths) == 0:
        logger.warning("No images found for camera %s in %s", cameraInfo.camera_number, image_dir)
        return cameraInfo

    cameraInfo.objpoints, cameraInfo.imgpoints, gray = find_points_from_images(image_paths, cameraInfo, debug=debug)

    if len(cameraInfo.objpoints) == 0 or gray is None:
        logger.warning("Camera %s not calibrated - No points found", cameraInfo.camera_number)
        return cameraInfo

    ret, cameraInfo.mtx, cameraInfo.dist, cameraInfo.rvecs, cameraInfo.tvecs = cv2.calibrateCamera(
        cameraInfo.objpoints, cameraInfo.imgpoints, gray.shape[::-1], None, None
    )

    if ret:
        h, w = gray.shape[:2]
        cameraInfo.newcameramtx, cameraInfo.roi = cv2.getOptimalNewCameraMatrix(
            cameraInfo.mtx, cameraInfo.dist, (w, h), 1, (w, h)
        )
        logger.info("Camera %s calibrated successfully", cameraInfo.camera_number)
    else:
        logger.warning("Camera %s not calibrated - Not enough points found", cameraInfo.camera_number)

    return cameraInfo


def calibrate_all_intrinsic(debug=True):
    """
    Initiates the intrinsic calibration for all cameras using preset chessboard sizes.
    """
    camerasInfo = []
    for camera_number in CHESSBOARD_SIZES_BY_CAMERA.keys():
        camera = CameraInfo(camera_number)
        camera.chessboard_size = CHESSBOARD_SIZES_BY_CAMERA[camera_number]
        camerasInfo.append(camera)
    camerasInfo = compute_calibration_all(camerasInfo, IMAGE_DIRS_BY_CAMERA, debug=debug)

def calibrate_camera_intrinsic(camera_number):
    """
    Calibrates a specific camera using intrinsic parameters and saves the calibration.

    Parameters:
        camera_number (int): camera number to calibrate.
    """
    
    camerasInfo = load_pickle(PATH_CALIBRATION_MATRIX)
    cameraInfo = None

    for chessNumber in CHESSBOARD_SIZES_BY_CAMERA.keys():
        if chessNumber == camera_number:
            cameraInfo = CameraInfo(camera_number)
            cameraInfo.chessboard_size = CHESSBOARD_SIZES_BY_CAMERA[camera_number]

    if cameraInfo is None:
        logger.warning("Camera %s not configured in CHESSBOARD_SIZES_BY_CAMERA", camera_number)
        return

    image_dir = IMAGE_DIRS_BY_CAMERA.get(camera_number)
    if image_dir is None:
        logger.warning("No image directory configured for camera %s", camera_number)
        return

    cameraInfo = compute_calibration_single(cameraInfo, image_dir, debug=True)
    flagFind = False

    for i, camera in enumerate(camerasInfo):
        if camera.camera_number == camera_number:
            camerasInfo[i] = cameraInfo
            flagFind = True
            break

    if not flagFind:
        camerasInfo.append(cameraInfo)

    save_pickle(camerasInfo, PATH_CALIBRATION_MATRIX)


def check_errors():
    """
    Checks calibration errors for each camera and prints the mean reprojection error.
    """
    
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

    for elem in camera_infos:
        if getattr(elem, "rvecs", None) is None or getattr(elem, "tvecs", None) is None:
            logger.warning("Missing rvecs/tvecs for camera %s, skipping error check", elem.camera_number)
            continue

        mean_error = 0
        for i in range(len(elem.objpoints)):
            imgpoints2, _ = cv2.projectPoints(elem.objpoints[i], elem.rvecs[i], elem.tvecs[i], elem.mtx, elem.dist)
            error = cv2.norm(elem.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        
        print("\ncamera number: {}".format(elem.camera_number))
        print("total error: {}".format(mean_error / len(elem.objpoints)))


def test_calibration():
    """
    Saves side-by-side distorted vs undistorted frames for visual validation.
    Randomly samples up to 10 frames and saves both cameras in one combined image.
    Adds timestamp labels to distorted and undistorted halves.
    """
    
    videos = find_files(PATH_VIDEOS)
    videos.sort()
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

    video_by_camera = {}
    for video in videos:
        if not video.lower().endswith(".mp4"):
            continue
        camera_numbers = re.findall(r'\d+', video.replace(".mp4", ""))
        if not camera_numbers:
            continue
        camera_number = int(camera_numbers[0])
        if camera_number in VALID_CAMERA_NUMBERS and camera_number not in video_by_camera:
            video_by_camera[camera_number] = video

    required_cameras = VALID_CAMERA_NUMBERS
    if not all(cam in video_by_camera for cam in required_cameras):
        logger.warning("Expected videos for cameras %s; found %s", required_cameras, list(video_by_camera.keys()))
        return

    camera_info_by_number = {}
    for cam_num in required_cameras:
        camera_info = next((cam for cam in camera_infos if cam.camera_number == cam_num), None)
        if camera_info is None:
            logger.warning("No calibration found for camera %s", cam_num)
            return
        camera_info_by_number[cam_num] = camera_info

    path_video_1 = os.path.join(PATH_VIDEOS, video_by_camera[required_cameras[0]])
    path_video_2 = os.path.join(PATH_VIDEOS, video_by_camera[required_cameras[1]])
    cap1 = cv2.VideoCapture(path_video_1)
    cap2 = cv2.VideoCapture(path_video_2)
    if not cap1.isOpened() or not cap2.isOpened():
        logger.warning("Failed to open videos: %s, %s", path_video_1, path_video_2)
        cap1.release()
        cap2.release()
        return

    output_root = os.path.join(os.path.dirname(__file__), PATH_FRAME_SAMPLES_CALIBRATION, "test_calibration")
    combined_name = f"{os.path.splitext(video_by_camera[required_cameras[0]])[0]}__{os.path.splitext(video_by_camera[required_cameras[1]])[0]}"
    output_dir = os.path.join(output_root, "combined", combined_name)
    os.makedirs(output_dir, exist_ok=True)
    for file in os.listdir(output_dir):
        if os.path.splitext(file)[1].lower() in IMAGE_FILE_EXTS:
            os.remove(os.path.join(output_dir, file))

    def format_time_text(frame_idx, fps):
        if fps and fps > 0:
            return f"{frame_idx / fps:.2f}s"
        return f"frame {frame_idx}"

    def make_comparison(frame, camera_info, cam_label, time_text):
        undistorted_frame = undistorted(frame, camera_info)
        undistorted_frame = cv2.resize(undistorted_frame, (frame.shape[1], frame.shape[0]))
        comparison_frame = np.hstack((frame, undistorted_frame))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1
        thickness = 2
        color = (0, 255, 0)
        cv2.putText(
            comparison_frame,
            f"{cam_label} Distorted t={time_text}",
            (10, 30),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            comparison_frame,
            f"{cam_label} Undistorted t={time_text}",
            (frame.shape[1] + 10, 30),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        return comparison_frame

    fps1 = cap1.get(cv2.CAP_PROP_FPS)
    fps2 = cap2.get(cv2.CAP_PROP_FPS)
    total_frames_1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames_2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))

    def pad_to_width(image, target_width):
        h, w = image.shape[:2]
        if w == target_width:
            return image
        pad_width = target_width - w
        if pad_width <= 0:
            return image
        pad = np.zeros((h, pad_width, 3), dtype=image.dtype)
        return np.hstack((image, pad))

    if total_frames_1 > 0 and total_frames_2 > 0:
        total_frames = min(total_frames_1, total_frames_2)
        sample_count = min(10, total_frames)
        frame_indices = np.random.choice(total_frames, size=sample_count, replace=False)
        frame_indices.sort()

        for frame_idx in frame_indices:
            cap1.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            cap2.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            if not ret1 or not ret2 or frame1 is None or frame2 is None:
                logger.warning("Failed to read frame %s from one of the videos", frame_idx)
                continue

            time_text_1 = format_time_text(frame_idx, fps1)
            time_text_2 = format_time_text(frame_idx, fps2)
            comp1 = make_comparison(frame1, camera_info_by_number[required_cameras[0]], f"Cam{required_cameras[0]}", time_text_1)
            comp2 = make_comparison(frame2, camera_info_by_number[required_cameras[1]], f"Cam{required_cameras[1]}", time_text_2)

            target_width = max(comp1.shape[1], comp2.shape[1])
            comp1 = pad_to_width(comp1, target_width)
            comp2 = pad_to_width(comp2, target_width)
            combined = np.vstack((comp1, comp2))

            out_path = os.path.join(output_dir, f"frame_{int(frame_idx):06d}.jpg")
            cv2.imwrite(out_path, combined)
    else:
        sample_count = 10
        sampled_pairs = []
        frame_idx = 0
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            if not ret1 or not ret2 or frame1 is None or frame2 is None:
                break

            pair = (frame_idx, frame1, frame2)
            if len(sampled_pairs) < sample_count:
                sampled_pairs.append(pair)
            else:
                pick = np.random.randint(0, frame_idx + 1)
                if pick < sample_count:
                    sampled_pairs[pick] = pair

            frame_idx += 1

        if len(sampled_pairs) == 0:
            logger.warning("No frames read from videos")
            cap1.release()
            cap2.release()
            return

        sampled_pairs.sort(key=lambda x: x[0])
        for frame_idx, frame1, frame2 in sampled_pairs:
            time_text_1 = format_time_text(frame_idx, fps1)
            time_text_2 = format_time_text(frame_idx, fps2)
            comp1 = make_comparison(frame1, camera_info_by_number[required_cameras[0]], f"Cam{required_cameras[0]}", time_text_1)
            comp2 = make_comparison(frame2, camera_info_by_number[required_cameras[1]], f"Cam{required_cameras[1]}", time_text_2)

            target_width = max(comp1.shape[1], comp2.shape[1])
            comp1 = pad_to_width(comp1, target_width)
            comp2 = pad_to_width(comp2, target_width)
            combined = np.vstack((comp1, comp2))

            out_path = os.path.join(output_dir, f"frame_{int(frame_idx):06d}.jpg")
            cv2.imwrite(out_path, combined)

    cap1.release()
    cap2.release()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    calibrate_all_intrinsic(debug=True)

    # camera_number = 2
    # calibrate_camera_intrinsic(camera_number)

    check_errors()
    # test_calibration()
