# utils/config.py
import os

current_path = os.path.dirname(os.path.abspath(__file__))
grandparent_path = os.path.abspath(os.path.join(current_path, os.pardir, os.pardir))

PATH_FRAME_SAMPLES_CALIBRATION = os.path.join(grandparent_path, 'src/data/images/samples_calibration')
PATH_VIDEOS_CALIBRATION = os.path.join(grandparent_path, 'src/data/videos/calibration')
PATH_VIDEOS = os.path.join(grandparent_path, 'src/data/videos')
PATH_CALIBRATION_MATRIX = os.path.join(grandparent_path, 'src/data/calibrationMatrix/calibration.pkl')
PATH_HOMOGRAPHY_MATRIX = os.path.join(grandparent_path, 'src/data/homographyMatrix/homography.pkl')
PATH_JSON_DISTORTED = os.path.join(grandparent_path, 'src/data/json/world_points_all_cameras_distorted.json')
PATH_JSON_UNDISTORTED = os.path.join(grandparent_path, 'src/data/json/world_points_all_cameras_undistorted.json')
PATH_FRAME_DISTORTED = os.path.join(grandparent_path, 'src/data/images/distorted')
PATH_FRAME_UNDISTORTED = os.path.join(grandparent_path, 'src/data/images/undistorted')
PATH_CHESS_CAM1 = os.path.join(grandparent_path, 'src/data/images/chess/cam1')
PATH_CHESS_CAM2 = os.path.join(grandparent_path, 'src/data/images/chess/cam2')
PATH_COURT = os.path.join(grandparent_path, 'src/filed_scaled.png')
PATH_DATASET = os.path.join(grandparent_path, 'src/data/dataset')
PATH_STATIC = os.path.join(grandparent_path, 'src/app/static')
PATH_CSS = os.path.join(grandparent_path, 'src/app/static/css')
PATH_DETECTIONS = os.path.join(grandparent_path, 'src/data/detections')
PATH_DETECTIONS_WINDOW_04 = os.path.join(grandparent_path, 'src/data/detections/detections[windows]')
PATH_DETECTIONS_04 = os.path.join(grandparent_path, 'src/data/detections/detections')
PATH_3D_DETECTIONS_04 = os.path.join(grandparent_path, 'src/data/detections/detections/3D_detections')
PATH_WEIGHT = os.path.join(grandparent_path, 'src/data/weights')
PATH_CAMERA_POS = os.path.join(grandparent_path, 'src/data/camera_positions.json')

VALID_CAMERA_NUMBERS = [1, 2]

YOLO_INPUT_SIZE = 1600

ACTIONS = {
    1: (48, 230),
    2: (1050, 1230),
    3: (1850, 2060),
    4: (2620, 2790),
    5: (3770, 3990)
}
