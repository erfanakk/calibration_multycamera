import os
import cv2
import sys
import numpy as np
from cameraInfo import *

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *

HOMOGRAPHY_EXCLUDED_POINT_IDS = {8, 9, 22, 23} #8, 9, 22, 23


MANUAL_POINTS_JSON = {
    "cam2": {
        "1": [-1, -1],
        "2": [3286, 1826],
        "3": [1795, 1207],
        "4": [2532, 806],
        "5": [2902, 610],
        "6": [3677, 811],
        "7": [3509, 1318],
        "8": [3607, 859],
        "9": [3682, 619],
        "10": [3619, 996],
        "11": [3715, 677],
        "12": [2011, 326],
        "13": [1236, 540],
        "14": [218, 970],
        "15": [120, 698],
        "16": [367, 564],
        "17": [434, 607],
        "18": [756, 475],
        "19": [1085, 365],
        "20": [919, 365],
        "21": [758, 410],
        "22": [742, 295],
        "23": [528, 389],
        "24": [542, 490],
        "25": [1186, 288],
    },
    "cam1": {
        "1": [1306, 230],
        "2": [1037, 305],
        "3": [1202, 322],
        "4": [874, 427],
        "5": [538, 545],
        "6": [461, 499],
        "7": [862, 348],
        "8": [847, 245],
        "9": [622, 314],
        "10": [643, 420],
        "11": [204, 614],
        "12": [317, 967],
        "13": [1363, 545],
        "14": [2131, 331],
        "15": [3773, 811],
        "16": [3720, 996],
        "17": [3000, 720],
        "18": [2635, 941],
        "19": [1930, 1363],
        "20": [3240, 2030],
        "21": [3497, 1550],
        "22": [3610, 1145],
        "23": [3713, 866],
        "24": [3655, 1169],
        "25": [-1, -1],
    },
    "field": {
        "1": [40, 40],
        "2": [40, 272],
        "3": [308, 272],
        "4": [308, 506],
        "5": [308, 740],
        "6": [40, 740],
        "7": [40, 416],
        "8": [40, 416],
        "9": [40, 596],
        "10": [40, 596],
        "11": [40, 972],
        "12": [920, 972],
        "13": [920, 506],
        "14": [920, 40],
        "15": [1800, 40],
        "16": [1800, 272],
        "17": [1532, 272],
        "18": [1532, 506],
        "19": [1532, 740],
        "20": [1800, 740],
        "21": [1800, 596],
        "22": [1800, 596],
        "23": [1800, 416],
        "24": [1800, 416],
        "25": [1800, 972],
    },
}




coordinates_by_camera = None
camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)


def _get_coordinates_by_camera():
    global coordinates_by_camera
    if coordinates_by_camera is not None:
        return coordinates_by_camera
    if not os.path.exists(PATH_JSON_DISTORTED):
        coordinates_by_camera = {}
        return coordinates_by_camera
    coordinates_by_camera = read_json_file_and_structure_data(PATH_JSON_DISTORTED)
    return coordinates_by_camera


def _manual_points_for_camera(camera_number):
    if camera_number == 0:
        key = "field"
    else:
        key = f"cam{camera_number}"
    pts = MANUAL_POINTS_JSON.get(key)
    if not pts:
        return None
    out = {}
    for pid, xy in pts.items():
        try:
            pid_int = int(pid)
        except Exception:
            continue
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            continue
        x, y = float(xy[0]), float(xy[1])
        if x < 0 or y < 0:
            continue
        out[pid_int] = [x, y]
    return out if out else None


def find_common_points(camera_number_1: int, camera_number_2: int):
    """
    Finds common world points between two cameras and retrieves their corresponding image points.

    Parameters:
        camera_number_1 (int): first camera number.
        camera_number_2 (int): second camera number.

    Returns:
        tuple: two lists of image points for the common world points in the two cameras.
    """
    
    points_1 = []
    points_2 = []

    manual_1 = _manual_points_for_camera(camera_number_1)
    manual_2 = _manual_points_for_camera(camera_number_2)

    if manual_1 is not None and manual_2 is not None:
        common_ids = sorted(set(manual_1.keys()) & set(manual_2.keys()))
        for pid in common_ids:
            if pid in HOMOGRAPHY_EXCLUDED_POINT_IDS:
                continue
            points_1.append(manual_1[pid])
            points_2.append(manual_2[pid])
        return np.array(points_1, np.float32), np.array(points_2, np.float32)

    coordinates = _get_coordinates_by_camera()
    if not coordinates:
        return np.array(points_1, np.float32), np.array(points_2, np.float32)

    for camera_id, coords in coordinates.items():
        if int(camera_id) == camera_number_1:
            world_points_1 = np.array(coords["world_coordinates"], dtype=np.float32)
            image_points_1 = np.array(coords["image_coordinates"], dtype=np.float32)
        elif int(camera_id) == camera_number_2:
            world_points_2 = np.array(coords["world_coordinates"], dtype=np.float32)
            image_points_2 = np.array(coords["image_coordinates"], dtype=np.float32)

    if 'world_points_1' not in locals() or 'world_points_2' not in locals():
        return np.array(points_1, np.float32), np.array(points_2, np.float32)

    for pos1, elem1 in enumerate(world_points_1):
        for pos2, elem2 in enumerate(world_points_2):
            if len(elem1) >= 3 and len(elem2) >= 3:
                # Homography is planar: keep only field-plane points and match full XYZ.
                if elem1[2] != 0 or elem2[2] != 0:
                    continue
                same_world = (elem1[0] == elem2[0]) and (elem1[1] == elem2[1]) and (elem1[2] == elem2[2])
            else:
                same_world = (elem1[0] == elem2[0]) and (elem1[1] == elem2[1])
            if same_world:
                points_1.append(image_points_1[pos1])
                points_2.append(image_points_2[pos2])
    
    points_1 = np.array(points_1, np.float32)
    points_2 = np.array(points_2, np.float32)
    
    return points_1, points_2


def homography_undistorted_cameras(points_1, points_2, camera_number_1, camera_number_2):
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
        points_1_undistorted = cv2.undistortPoints(points_1, camera_info_1.mtx, camera_info_1.dist, P=camera_info_1.newcameramtx) if camera_number_1 != 0 else points_1
        points_2_undistorted = cv2.undistortPoints(points_2, camera_info_2.mtx, camera_info_2.dist, P=camera_info_2.newcameramtx) if camera_number_2 != 0 else points_2

        hom, _ = cv2.findHomography(points_1_undistorted, points_2_undistorted, method=0)
    
    return hom


def calculate_homography_all_cameras():
    """
    Computes homography matrices for all pairs of cameras and saves them in a pkl file.
    """
    
    HomographyInfolist = []
    cameras = VALID_CAMERA_NUMBERS.copy()
    cameras.append(0)  # Add the court as a virtual camera for homography calculation
    cameras.sort()

    for camera_number_1 in cameras:
        for camera_number_2 in cameras:
            if camera_number_1 == camera_number_2:
                continue

            points_1, points_2 = find_common_points(camera_number_1, camera_number_2)
            homographyMatrix = homography_undistorted_cameras(points_1, points_2, camera_number_1, camera_number_2)

            homographyInfo = HomographyInfo(camera_number_1, camera_number_2)
            homographyInfo.homography = homographyMatrix
            HomographyInfolist.append(homographyInfo)
    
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
        
        if camera_src == 0:
            img_src = cv2.imread(PATH_COURT)
        else:
            img_src = cv2.imread(f"{PATH_FRAME_DISTORTED}/cam_{camera_src}.png")

        if camera_dst == 0:
            img_dst = cv2.imread(PATH_COURT)
        else:
            img_dst = cv2.imread(f"{PATH_FRAME_DISTORTED}/cam_{camera_dst}.png")

        if img_src is None or img_dst is None:
            print(f"Could not load images for cameras {camera_src} and {camera_dst}")
            continue

        camera_info_1 = None
        camera_info_2 = None
        if camera_src != 0:
            camera_info_1, _ = take_info_camera(camera_src, cameras_info)
            if camera_info_1 is None:
                print(f"Missing calibration for camera {camera_src}")
                continue
            img_src = undistorted(img_src, camera_info_1)
        if camera_dst != 0:
            camera_info_2, _ = take_info_camera(camera_dst, cameras_info)
            if camera_info_2 is None:
                print(f"Missing calibration for camera {camera_dst}")
                continue
            img_dst = undistorted(img_dst, camera_info_2)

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
            if key == ord('q'):
                break
        
        cv2.destroyAllWindows()


if __name__ == '__main__':

    calculate_homography_all_cameras()
    
    # test_homography()
