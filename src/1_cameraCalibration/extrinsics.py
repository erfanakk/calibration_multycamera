#extrinsics.py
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

RANSAC_REPROJ_ERROR_PX = 10.0
RANSAC_ITERATIONS = 5000
RANSAC_CONFIDENCE = 0.999
COPLANAR_Z_EPS = 1e-6
PLOT_Y_MIN = -2.0
PLOT_Z_MIN = -2.0
PLOT_Z_MAX = 5.0


def solve_pnp_robust(world_points, image_points, camera_matrix, distortion_coefficients):
    def pose_reproj_key(rvec, tvec):
        proj, _ = cv2.projectPoints(world_points, rvec, tvec, camera_matrix, distortion_coefficients)
        proj = proj.reshape(-1, 2)
        clicked = image_points.reshape(-1, 2)
        err = np.linalg.norm(proj - clicked, axis=1)
        return float(np.mean(err)), float(np.max(err))

    if len(world_points) < 6:
        ok, rvec, tvec = cv2.solvePnP(
            world_points, image_points, camera_matrix, distortion_coefficients, flags=cv2.SOLVEPNP_ITERATIVE
        )
        return ok, rvec, tvec, None

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world_points,
        image_points,
        camera_matrix,
        distortion_coefficients,
        useExtrinsicGuess=False,
        iterationsCount=RANSAC_ITERATIONS,
        reprojectionError=RANSAC_REPROJ_ERROR_PX,
        confidence=RANSAC_CONFIDENCE,
        flags=cv2.SOLVEPNP_EPNP,
    )
    candidates = []

    if ok:
        if inliers is not None and len(inliers) >= 6:
            idx = inliers.ravel().astype(int)
            rvec, tvec = cv2.solvePnPRefineLM(
                world_points[idx],
                image_points[idx],
                camera_matrix,
                distortion_coefficients,
                rvec,
                tvec,
            )
        mean_err, max_err = pose_reproj_key(rvec, tvec)
        candidates.append((mean_err, max_err, rvec, tvec, inliers))

    ok_iter, rvec_iter, tvec_iter = cv2.solvePnP(
        world_points, image_points, camera_matrix, distortion_coefficients, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if ok_iter:
        mean_err, max_err = pose_reproj_key(rvec_iter, tvec_iter)
        candidates.append((mean_err, max_err, rvec_iter, tvec_iter, None))

    if not candidates:
        return False, None, None, None

    _, _, best_rvec, best_tvec, best_inliers = min(candidates, key=lambda c: (c[0], c[1]))
    return True, best_rvec, best_tvec, best_inliers


def is_coplanar_world_points(world_points, eps=COPLANAR_Z_EPS):
    if world_points is None or len(world_points) == 0:
        return True
    z = np.asarray(world_points, dtype=np.float64)[:, 2]
    return float(np.max(z) - np.min(z)) <= float(eps)


def parse_known_camera_coordinate(coords):
    raw = coords.get("camera_coordinates", None)
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) < 3:
        return None
    try:
        return np.array([float(raw[0]), float(raw[1]), float(raw[2])], dtype=np.float64)
    except (TypeError, ValueError):
        return None


def parse_xyz(value):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) < 3:
        return None
    try:
        return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=np.float64)
    except (TypeError, ValueError):
        return None


def calculate_extrinsics(camera_number, undistortedFlag=False, return_stats=False):
    """
    Calculates the extrinsic matrix for a specified camera, including rotation matrix and translation vector.

    Parameters:
        camera_number (int): the number of the camera to calculate extrinsics for.
        undistortedFlag (bool): if True, undistorts the image points and later compute extrinsic parameter with new_mtx.

    Returns:
        numpy.ndarray: the 4x4 extrinsic matrix, including rotation matrix and translation vector if calculation is successful;
                      otherwise, None.
    """
    
    pathToRead = PATH_JSON_DISTORTED
    coordinates_by_camera = read_json_file_and_structure_data(pathToRead)

    if str(camera_number) not in coordinates_by_camera:
        print(f"Camera {camera_number} not found in the dataset.")
        return (None, None) if return_stats else None

    known_camera_coordinate = None
    for camera_id, coords in coordinates_by_camera.items():
        if int(camera_id) == camera_number:
            world_points = np.array(coords["world_coordinates"], dtype=np.float32)
            image_points = np.array(coords["image_coordinates"], dtype=np.float32).reshape(-1, 1, 2)
            known_camera_coordinate = parse_known_camera_coordinate(coords)

    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)
    camera_info, _ = take_info_camera(camera_number, camera_infos)

    if camera_info is None:
        print(f"Camera info for camera {camera_number} not found.")
        return (None, None) if return_stats else None

    if len(world_points) < 6:
        print(f"Camera {camera_number}: too few points for solvePnP ({len(world_points)}).")
        return (None, None) if return_stats else None

    if undistortedFlag:
        image_points = cv2.undistortPoints(
            image_points, camera_info.mtx, camera_info.dist, None, camera_info.newcameramtx
        )
        camera_matrix = np.array(camera_info.newcameramtx, dtype=np.float32)
        distortion_coefficients = np.zeros((5, 1), dtype=np.float32)
    else:
        camera_matrix = np.array(camera_info.mtx, dtype=np.float32)
        distortion_coefficients = np.array(camera_info.dist, dtype=np.float32)

    ok, rotation_vector, translation_vector, inliers = solve_pnp_robust(
        world_points, image_points, camera_matrix, distortion_coefficients
    )
    if not ok:
        print(f"Camera {camera_number}: solvePnP failed.")
        return (None, None) if return_stats else None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    inverse_rotation_matrix = np.linalg.inv(rotation_matrix)
    inverse_translation_vector = -np.dot(inverse_rotation_matrix, translation_vector)
    extrinsic_matrix = np.hstack((inverse_rotation_matrix, inverse_translation_vector))
    extrinsic_matrix = np.vstack((extrinsic_matrix, [0, 0, 0, 1]))

    projected, _ = cv2.projectPoints(world_points, rotation_vector, translation_vector, camera_matrix, distortion_coefficients)
    projected = projected.reshape(-1, 2)
    clicked = image_points.reshape(-1, 2)
    err = np.linalg.norm(projected - clicked, axis=1)

    camera_position = inverse_translation_vector.reshape(3)
    stats = {
        "mean_err": float(np.mean(err)),
        "max_err": float(np.max(err)),
        "n_points": int(len(world_points)),
        "n_inliers": int(len(inliers)) if inliers is not None else int(len(world_points)),
        "camera_position": camera_position,
        "known_camera_position": known_camera_coordinate,
        "is_coplanar": bool(is_coplanar_world_points(world_points)),
    }
    if known_camera_coordinate is not None:
        stats["camera_pos_err_vs_known_m"] = float(np.linalg.norm(camera_position - known_camera_coordinate))
    return (extrinsic_matrix, stats) if return_stats else extrinsic_matrix


def compute_all_extrinsics(undistortedFlag=False, verbose=True):
    """
    Compute the extrinsic parameters for all valid cameras and updates them in the calibration file.

    Parameters:
        undistortedFlag (bool): if True, calculates undistorted extrinsics for each camera.
    """
    
    camera_infos = load_pickle(PATH_CALIBRATION_MATRIX)

    for camera_number in VALID_CAMERA_NUMBERS:
        _, pos = take_info_camera(camera_number, camera_infos)
        extrinsic_matrix, stats = calculate_extrinsics(camera_number, undistortedFlag, return_stats=True)
        if extrinsic_matrix is None:
            continue
        camera_infos[pos].extrinsic_matrix = extrinsic_matrix
        if verbose:
            cam_pos = stats["camera_position"]
            known_pos = stats.get("known_camera_position")
            print(
                f"\nCamera {camera_number}: points={stats['n_points']} inliers={stats['n_inliers']} "
                f"mean={stats['mean_err']:.2f}px max={stats['max_err']:.2f}px "
                f"cam_xyz=({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})"
            )
            if known_pos is not None:
                known_err = stats.get("camera_pos_err_vs_known_m", float("nan"))
                print(
                    f"Known mount cam_xyz=({known_pos[0]:.2f}, {known_pos[1]:.2f}, {known_pos[2]:.2f}) "
                    f"| delta={known_err:.2f}m"
                )
            display_extrinsic_matrix(extrinsic_matrix, camera_number)
            if stats.get("is_coplanar", False):
                print(
                    f"[WARN] Camera {camera_number} uses coplanar world points only (all Z~=constant). "
                    "Camera-height sign can be ambiguous. Include non-coplanar points "
                    "(IDs 8, 9, 22, 23) to resolve this."
                )
            if cam_pos[2] < 0:
                if stats.get("is_coplanar", False):
                    print(
                        f"[NOTE] Camera {camera_number} Z is negative ({cam_pos[2]:.2f}m). "
                        "With coplanar points this is typically a mirrored but reprojection-equivalent solution."
                    )
                else:
                    print(
                        f"[NOTE] Camera {camera_number} Z is negative ({cam_pos[2]:.2f}m). "
                        "This can come from axis convention; verify with reprojection overlay."
                    )

    save_pickle(camera_infos, PATH_CALIBRATION_MATRIX)


def plot_3d_data(extrinsic_matrices, camera_numbers=None):
    """
    Plots 3D data of camera positions, world points, and their orientations based on extrinsic matrices.

    Parameters:
        extrinsic_matrices (list or numpy.ndarray): extrinsic matrices of the cameras.
        camera_numbers (list, optional): list of camera numbers corresponding to extrinsic matrices.
                                         If None, uses sequential numbering.
    """
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    data_path = PATH_JSON_UNDISTORTED if os.path.exists(PATH_JSON_UNDISTORTED) else PATH_JSON_DISTORTED
    with open(data_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    camera_pos_fallback = {}
    if os.path.exists(PATH_CAMERA_POS):
        try:
            with open(PATH_CAMERA_POS, 'r', encoding='utf-8') as file:
                pose_data = json.load(file)
            camera_pos_fallback = pose_data.get("camera_positions", {})
            if not isinstance(camera_pos_fallback, dict):
                camera_pos_fallback = {}
        except (OSError, json.JSONDecodeError):
            camera_pos_fallback = {}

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

        direction_vector_size = 5
        camera_direction = extrinsic_matrix[:3, :3] @ np.array([0, 0, direction_vector_size]) + camera_position
        ax.plot([camera_position[0], camera_direction[0]],
                [camera_position[1], camera_direction[1]],
                [camera_position[2], camera_direction[2]],
                c="red", label="Camera Direction" if camera_number == camera_numbers[0] else '')

        ax.text(camera_position[0], camera_position[1], camera_position[2], 
                f'Calc Cam {camera_number}', fontsize=8)

        real_camera_coords = None
        if str(camera_number) in data and isinstance(data[str(camera_number)], dict):
            real_camera_coords = parse_xyz(data[str(camera_number)].get("camera_coordinates"))
        if real_camera_coords is None:
            real_camera_coords = parse_xyz(camera_pos_fallback.get(str(camera_number)))

        if real_camera_coords is not None:
            ax.scatter(*real_camera_coords, color=real_camera_color, s=100, 
                       label='Real Camera Positions' if camera_number == camera_numbers[0] else '')
            ax.text(real_camera_coords[0], real_camera_coords[1], real_camera_coords[2], 
                    f'Real Cam {camera_number}', fontsize=8)
        else:
            print(f"[WARN] No valid real camera coordinates for cam {camera_number} in {data_path} or {PATH_CAMERA_POS}.")

    first_point = True
    for camera_data in data.values():
        for point in camera_data['points']:
            world_coord = point['world_coordinate']
            all_points.append(world_coord)
            ax.scatter(*world_coord, color=points_color, s=50, 
                       label='World Points' if first_point else '')
            first_point = False

    all_points = np.array(all_points)
    center = all_points.mean(axis=0)
    radius = np.max(np.linalg.norm(all_points - center, axis=1))

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(PLOT_Y_MIN, max(PLOT_Y_MIN + 1.0, center[1] + radius))
    ax.set_zlim(PLOT_Z_MIN, PLOT_Z_MAX)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Visualization of Cameras and World Points')
    ax.legend()
    plt.tight_layout()
    plt.show()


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

if __name__ == "__main__":

    #find extrinsic parameter for all cameras
    undistortedFlag = False  # set to True to compute extrinsics with undistorted points, False for distorted points
    compute_all_extrinsics(undistortedFlag)

    # camera_number = 1
    # plot_camera(camera_number)
    # plot_all_cameras()
    
