import os
import cv2
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

from utils.utils import *
from utils.config import *
from utilsCameraCalibration.utilsSelectPoints import WORLD_POINTS_ORDER, camera_coordinates_real_world

USE_MANUAL_POINTS = True
REMOVED_POINT_IDS = set()
FLIP_CAMERA_Z_AXIS = True
EXPORT_KNOWN_CAMERA_POSITIONS = True
EXPORT_CAMERA_POSITIONS = True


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


def _points_json_to_dict(points_json):
    return {int(pid): (float(xy[0]), float(xy[1])) for pid, xy in points_json.items()}


def _world_points_by_id():
    return {idx + 1: np.array(pt, dtype=np.float32) for idx, pt in enumerate(WORLD_POINTS_ORDER)}


def _manual_correspondences(camera_number):
    if MANUAL_POINTS_JSON is None:
        raise ValueError("MANUAL_POINTS_JSON not available. Check annotate_three_images.py")

    cam_key = f"cam{camera_number}"
    if cam_key not in MANUAL_POINTS_JSON:
        raise ValueError(f"Missing manual points for {cam_key}")

    image_points_by_id = _points_json_to_dict(MANUAL_POINTS_JSON[cam_key])
    world_points_by_id = _world_points_by_id()

    world_points = []
    image_points = []
    point_ids = []
    skipped_ids = []

    for pid in sorted(image_points_by_id.keys()):
        if pid in REMOVED_POINT_IDS:
            continue
        x, y = image_points_by_id[pid]
        if x < 0 or y < 0:
            skipped_ids.append(pid)
            continue
        world_pt = world_points_by_id.get(pid)
        if world_pt is None:
            skipped_ids.append(pid)
            continue
        world_points.append(world_pt)
        image_points.append([x, y])
        point_ids.append(pid)

    world_points = np.array(world_points, dtype=np.float32)
    image_points = np.array(image_points, dtype=np.float32)

    return world_points, image_points, point_ids, skipped_ids


def _json_correspondences(camera_number):
    pathToRead = PATH_JSON_DISTORTED
    if not os.path.exists(pathToRead):
        print(f"JSON not found: {pathToRead}")
        return None, None, None

    with open(pathToRead, "r") as f:
        raw = json.load(f)

    key = str(camera_number)
    if key not in raw:
        print(f"Camera {camera_number} not found in the dataset.")
        return None, None, None

    points = raw.get(key, {}).get("points", [])
    if not points:
        return None, None, None

    world_points = []
    image_points = []
    point_ids = []
    for idx, p in enumerate(points, start=1):
        world = p.get("world_coordinate")
        image = p.get("image_coordinate")
        if world is None or image is None:
            continue
        world_points.append(world)
        image_points.append(image)
        point_ids.append(int(p.get("id", idx)))

    if not world_points:
        return None, None, None

    return np.array(world_points, dtype=np.float32), np.array(image_points, dtype=np.float32), point_ids


def get_correspondences(camera_number):
    if USE_MANUAL_POINTS:
        try:
            world_points, image_points, point_ids, skipped = _manual_correspondences(camera_number)
        except ValueError as exc:
            print(f"Manual points error for camera {camera_number}: {exc}")
            return None, None, [], []

        if len(world_points) < 4:
            print(f"Not enough valid points for camera {camera_number} (found {len(world_points)}).")
            return None, None, [], skipped

        if skipped:
            print(f"Camera {camera_number} skipped point ids: {sorted(skipped)}")

        return world_points, image_points, point_ids, skipped

    world_points, image_points, point_ids = _json_correspondences(camera_number)
    if world_points is None or image_points is None or len(world_points) < 4:
        return None, None, [], []
    return world_points, image_points, point_ids, []


def calculate_extrinsics(camera_number, undistortedFlag=False):
    """
    Calculates the extrinsic matrix for a specified camera, including rotation matrix and translation vector.

    Parameters:
        camera_number (int): the number of the camera to calculate extrinsics for.
        undistortedFlag (bool): if True, undistorts the image points and later compute extrinsic parameter with new_mtx.

    Returns:
        numpy.ndarray: the 4x4 extrinsic matrix, including rotation matrix and translation vector if calculation is successful;
                      otherwise, None.
    """
    
    world_points, image_points, _, _ = get_correspondences(camera_number)
    if world_points is None or image_points is None:
        return None

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)

    if camera_info is None:
        print(f"Camera info for camera {camera_number} not found.")
        return None

    if undistortedFlag:
        image_points = np.expand_dims(image_points, axis=1)
        image_points = cv2.undistortPoints(image_points, camera_info.mtx, camera_info.dist, None, camera_info.newcameramtx)
        image_points = image_points.reshape(-1, 2)
        camera_matrix = np.array(camera_info.newcameramtx, dtype=np.float32)
    else:
        camera_matrix = np.array(camera_info.mtx, dtype=np.float32)

    distortion_coefficients = np.array(camera_info.dist, dtype=np.float32)

    _, rotation_vector, translation_vector = cv2.solvePnP(
        world_points, image_points, camera_matrix, distortion_coefficients
    )

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    inverse_rotation_matrix = np.linalg.inv(rotation_matrix)
    inverse_translation_vector = -np.dot(inverse_rotation_matrix, translation_vector)
    extrinsic_matrix = np.hstack((inverse_rotation_matrix, inverse_translation_vector))
    extrinsic_matrix = np.vstack((extrinsic_matrix, [0, 0, 0, 1]))

    return extrinsic_matrix


def compute_all_extrinsics(undistortedFlag=False):
    """
    Compute the extrinsic parameters for all valid cameras and updates them in the calibration file.

    Parameters:
        undistortedFlag (bool): if True, calculates undistorted extrinsics for each camera.
    """
    
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

    for camera_number in VALID_CAMERA_NUMBERS:
        _, pos = take_info_camera(camera_number, camera_infos)
        extrinsic_matrix = calculate_extrinsics(camera_number, undistortedFlag)
        camera_infos[pos].extrinsic_matrix = extrinsic_matrix

    save_pickle(camera_infos, PATH_CALIBRATION_MATRIX)
    return camera_infos


def plot_3d_data(extrinsic_matrices, camera_numbers=None, timeout_sec=None):
    """
    Plots 3D data of camera positions, world points, and their orientations based on extrinsic matrices.

    Parameters:
        extrinsic_matrices (list or numpy.ndarray): extrinsic matrices of the cameras.
        camera_numbers (list, optional): list of camera numbers corresponding to extrinsic matrices.
                                         If None, uses sequential numbering.
    """
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    data = {}
    world_points_by_id = _world_points_by_id()
    manual_point_ids = set()
    for cam_key in ("cam1", "cam2", "field"):
        cam_points = MANUAL_POINTS_JSON.get(cam_key, {})
        for pid, xy in cam_points.items():
            try:
                pid_int = int(pid)
            except Exception:
                continue
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                continue
            if xy[0] < 0 or xy[1] < 0:
                continue
            if pid_int in world_points_by_id:
                manual_point_ids.add(pid_int)

    calculated_camera_color = 'red'
    real_camera_color = 'green'
    points_color = 'blue'

    all_points = []

    if not isinstance(extrinsic_matrices, list):
        extrinsic_matrices = [extrinsic_matrices]
    
    if camera_numbers is None:
        camera_numbers = list(range(1, len(extrinsic_matrices) + 1))
    elif not isinstance(camera_numbers, list):
        camera_numbers = [camera_numbers]

    for extrinsic_matrix, camera_number in zip(extrinsic_matrices, camera_numbers):
        camera_position = extrinsic_matrix[:3, 3]
        ax.scatter(camera_position[0], camera_position[1], camera_position[2], 
                   c=calculated_camera_color, marker="o", s=100, 
                   label='Calculated Camera Positions' if camera_number == camera_numbers[0] else '')
        all_points.append(camera_position.tolist())

        direction_vector_size = 5
        camera_direction = extrinsic_matrix[:3, :3] @ np.array([0, 0, direction_vector_size]) + camera_position
        ax.plot([camera_position[0], camera_direction[0]],
                [camera_position[1], camera_direction[1]],
                [camera_position[2], camera_direction[2]],
                c="red", label="Camera Direction" if camera_number == camera_numbers[0] else '')

        ax.text(camera_position[0], camera_position[1], camera_position[2], 
                f'Calc Cam {camera_number}', fontsize=8)

        real_camera_coords = camera_coordinates_real_world.get(camera_number)
        if isinstance(real_camera_coords, (list, tuple)) and len(real_camera_coords) == 3:
            ax.scatter(*real_camera_coords, color=real_camera_color, s=100, 
                       label='Real Camera Positions' if camera_number == camera_numbers[0] else '')
            ax.text(real_camera_coords[0], real_camera_coords[1], real_camera_coords[2], 
                    f'Real Cam {camera_number}', fontsize=8)
            all_points.append(list(real_camera_coords))

    first_point = True
    for pid in sorted(manual_point_ids):
        world_coord = world_points_by_id.get(pid)
        if world_coord is None:
            continue
        all_points.append(world_coord.tolist())
        ax.scatter(*world_coord, color=points_color, s=50, 
                   label='World Points' if first_point else '')
        first_point = False

    if len(all_points) == 0:
        center = np.array([0.0, 0.0, 0.0])
        radius = 1.0
    else:
        all_points = np.array(all_points, dtype=np.float32)
        center = all_points.mean(axis=0)
        radius = np.max(np.linalg.norm(all_points - center, axis=1))

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2], center[2] + radius)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Visualization of Cameras and World Points')
    ax.legend()
    plt.tight_layout()
    if timeout_sec is None:
        plt.show()
    else:
        plt.show(block=False)
        plt.pause(float(timeout_sec))
        plt.close(fig)


def plot_camera(camera_number):
    """
    Plots the extrinsic matrix and 3D data for a specified camera.

    Parameters:
        camera_number (int): camera number to plot.
    """
    
    if camera_number not in VALID_CAMERA_NUMBERS:
        print(f"Camera {camera_number} is not a valid camera number.")
        return

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    _, pos = take_info_camera(camera_number, camera_infos)
    extrinsic_matrix = camera_infos[pos].extrinsic_matrix

    display_extrinsic_matrix(extrinsic_matrix, camera_number)
    plot_3d_data(extrinsic_matrix, camera_number)


def plot_all_cameras():
    """
    Plots the extrinsic matrices and 3D data for all available cameras.
    """
    
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    extrinsic_matrices = []
    camera_numbers = []

    for camera_info in camera_infos:
        extrinsic_matrices.append(camera_info.extrinsic_matrix)
        camera_numbers.append(camera_info.camera_number)
        display_extrinsic_matrix(camera_info.extrinsic_matrix, camera_info.camera_number)

    plot_3d_data(extrinsic_matrices, camera_numbers)


def plot_all_cameras_with_timeout(timeout_sec=8.0):
    """
    Plots all cameras and auto-closes after timeout_sec.
    """
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    extrinsic_matrices = []
    camera_numbers = []

    for camera_info in camera_infos:
        extrinsic_matrices.append(camera_info.extrinsic_matrix)
        camera_numbers.append(camera_info.camera_number)

    plot_3d_data(extrinsic_matrices, camera_numbers, timeout_sec=timeout_sec)


def print_all_extrinsics():
    """
    Prints extrinsic matrices for all cameras without plotting.
    """
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    for camera_info in camera_infos:
        display_extrinsic_matrix(camera_info.extrinsic_matrix, camera_info.camera_number)


def display_extrinsic_matrix(extrinsic_matrix, camera_number=None):
    """
    Displays the extrinsic matrix, rotation matrix, translation vector, and Euler angles for a camera.

    Parameters:
        extrinsic_matrix (numpy.ndarray): extrinsic matrix to display.
        camera_number (int, optional): camera number, if applicable, to identify the matrix.
    """
    
    if extrinsic_matrix is not None:
        print(f"\nExtrinsic Matrix for Camera {camera_number}:")
        print(extrinsic_matrix)

        rotation = extrinsic_matrix[:3, :3]
        translation = extrinsic_matrix[:3, 3]

        print("\nRotation Matrix:")
        print(rotation)
        print("\nTranslation Vector:")
        print(translation)

        euler_angles = rotation_matrix_to_euler_angles(rotation)
        print("\nEuler Angles (in degrees):")
        print(f"Roll: {np.degrees(euler_angles[0]):.2f}")
        print(f"Pitch: {np.degrees(euler_angles[1]):.2f}")
        print(f"Yaw: {np.degrees(euler_angles[2]):.2f}")
    else:
        print(f"Unable to calculate extrinsic matrix for Camera {camera_number}")


def rotation_matrix_to_euler_angles(R):
    """
    Converts a rotation matrix to Euler angles.

    Parameters:
        R (numpy.ndarray): 3x3 rotation matrix.

    Returns:
        numpy.ndarray: euler angles (roll, pitch, yaw) in radians.
    """
    
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0

    return np.array([x, y, z])


def reprojection_error_for_camera(camera_number, undistortedFlag=False):
    world_points, image_points, point_ids, _ = get_correspondences(camera_number)
    if world_points is None or image_points is None:
        return None

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)
    if camera_info is None:
        print(f"Camera info for camera {camera_number} not found.")
        return None

    if undistortedFlag:
        image_points = cv2.undistortPoints(
            image_points.reshape(-1, 1, 2),
            camera_info.mtx,
            camera_info.dist,
            P=camera_info.newcameramtx
        ).reshape(-1, 2)
        camera_matrix = np.array(camera_info.newcameramtx, dtype=np.float32)
        distortion_coefficients = None
    else:
        camera_matrix = np.array(camera_info.mtx, dtype=np.float32)
        distortion_coefficients = np.array(camera_info.dist, dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(world_points, image_points, camera_matrix, distortion_coefficients)
    if not ok:
        print(f"solvePnP failed for camera {camera_number}")
        return None

    projected, _ = cv2.projectPoints(world_points, rvec, tvec, camera_matrix, distortion_coefficients)
    projected = projected.reshape(-1, 2)

    errors = np.linalg.norm(projected - image_points, axis=1)
    mean_err = float(errors.mean())
    max_err = float(errors.max())
    rms_err = float(np.sqrt(np.mean(errors ** 2)))
    return {
        "mean": mean_err,
        "max": max_err,
        "rms": rms_err,
        "count": int(len(errors)),
        "errors": errors.tolist(),
        "point_ids": point_ids,
    }


def print_reprojection_errors(undistortedFlag=False):
    for camera_number in VALID_CAMERA_NUMBERS:
        stats = reprojection_error_for_camera(camera_number, undistortedFlag)
        if stats is None:
            continue
        print(
            f"Reprojection error cam {camera_number} "
            f"(n={stats['count']}): mean={stats['mean']:.2f}px "
            f"rms={stats['rms']:.2f}px max={stats['max']:.2f}px"
        )


def print_reprojection_errors_per_point(top_k=10, undistortedFlag=False):
    """
    Print worst per-point reprojection errors for each camera.
    """
    for camera_number in VALID_CAMERA_NUMBERS:
        stats = reprojection_error_for_camera(camera_number, undistortedFlag)
        if stats is None:
            continue
        errors = np.array(stats["errors"], dtype=np.float32)
        point_ids = stats.get("point_ids") or list(range(1, len(errors) + 1))
        if len(errors) == 0:
            continue
        order = np.argsort(-errors)
        print(f"\nPer-point reprojection errors (cam {camera_number}):")
        for i in range(min(top_k, len(order))):
            idx = int(order[i])
            pid = point_ids[idx] if idx < len(point_ids) else None
            print(f"  #{i+1}: ID={pid} err={errors[idx]:.2f}px")

def export_camera_positions(camera_infos, output_path=PATH_CAMERA_POS):
    """
    Exports camera positions and directions to camera_positions.json (preserves field_corners if present).
    """
    if not output_path:
        print("[WARN] export_camera_positions skipped: output_path is empty.")
        return
    if os.path.isdir(output_path):
        print(f"[WARN] export_camera_positions skipped: output_path is a directory: {output_path}")
        return
    payload = {}
    if os.path.exists(output_path):
        try:
            with open(output_path, "r") as f:
                payload = json.load(f)
        except Exception:
            payload = {}

    payload.setdefault("camera_positions", {})
    payload.setdefault("camera_directions", {})

    for cam in camera_infos:
        if cam.extrinsic_matrix is None:
            continue
        if EXPORT_KNOWN_CAMERA_POSITIONS and cam.camera_number in camera_coordinates_real_world:
            pos = list(camera_coordinates_real_world[cam.camera_number])
        else:
            pos = cam.extrinsic_matrix[:3, 3].copy()
            if FLIP_CAMERA_Z_AXIS:
                pos[2] = -pos[2]
            pos = pos.tolist()
        direction = cam.extrinsic_matrix[:3, :3] @ np.array([0.0, 0.0, 1.0])
        if FLIP_CAMERA_Z_AXIS:
            direction = -direction
        direction = direction.tolist()
        payload["camera_positions"][str(cam.camera_number)] = pos
        payload["camera_directions"][str(cam.camera_number)] = direction

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=4)
    print(f"[OK] Exported camera positions to {output_path}")


if __name__ == "__main__":

    #find extrinsic parameter for all cameras
    undistortedFlag = False
    camera_infos = compute_all_extrinsics(undistortedFlag)

    PRINT_MATRICES = True
    PLOT_RESULTS = False
    PLOT_TIMEOUT_SEC = 50.0

    if PRINT_MATRICES:
        print_all_extrinsics()

    print_reprojection_errors(undistortedFlag)
    print_reprojection_errors_per_point(top_k=10, undistortedFlag=undistortedFlag)
    if EXPORT_CAMERA_POSITIONS:
        export_camera_positions(camera_infos, PATH_CAMERA_POS)

    # camera_number = 1
    # plot_camera(camera_number)
    if PLOT_RESULTS:
        plot_all_cameras_with_timeout(PLOT_TIMEOUT_SEC)
    
