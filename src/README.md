# Calibration & Multi‑Camera Futsal Pipeline

Tools and scripts for multi‑camera calibration, homography mapping, and 3D ball tracking on a futsal field. The workflow covers intrinsics, manual point selection, extrinsics, homography computation, and a Flask UI for interactive point projection.

## Table of Contents
1. [Project Structure](#project-structure)
2. [Key Files](#key-files)
3. [Setup](#setup)
4. [Calibration Workflow](#calibration-workflow)
5. [Running the App](#running-the-app)
6. [Environment Variables](#environment-variables)
7. [Data & Assets](#data--assets)
8. [Assumptions / Missing Info](#assumptions--missing-info)

## Project Structure
- `1_cameraCalibration/` Intrinsics, extrinsics, and point selection tools.
- `2_MultiViewPoint/` Homography computation and testing utilities.
- `3_3dBallTracking/` 3D tracking, triangulation, and annotation utilities.
- `app/` Flask app for interactive point projection between cameras and court.
- `utils/` Shared utilities and configuration.
- `data/` Calibration outputs, images, videos, detections, and weights.
- `filed_scaled.png` Scaled futsal field reference image.

## Key Files
- `utils/config.py` Central paths and constants.
- `1_cameraCalibration/intrinsics.py` Intrinsic calibration and test utilities.
- `1_cameraCalibration/extrinsics.py` Extrinsics + reprojection error + 3D plot.
- `1_cameraCalibration/selectPoints.py` UI to collect manual points.
- `1_cameraCalibration/utilsCameraCalibration/utilsSelectPoints.py` Futsal geometry, manual points, and field overlay.
- `2_MultiViewPoint/homography.py` Homography computation and testing.
- `app/app.py` Flask server for point projection UI.
- `data/weights/best_det2.pt` YOLO weights (used by the app).

## Setup
No requirements file is included. The code imports these libraries in various scripts:
- Python 3
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- Flask
- PyTorch
- Ultralytics (`YOLO`)
- tqdm

You will also need the data assets referenced in `utils/config.py` (videos, images, calibration outputs).

## Calibration Workflow
Follow this order to reproduce the pipeline. This mirrors the intended run order in the code.

1. **Prepare chessboard images**
   - Place per‑camera chessboard frames in:
     - `data/images/chess/cam1/`
     - `data/images/chess/cam2/`

2. **Run intrinsics**
   - Script: `1_cameraCalibration/intrinsics.py`
   - This computes intrinsic matrices and writes `data/calibrationMatrix/calibration.pkl`.

3. **Update manual points (if needed)**
   - File: `1_cameraCalibration/utilsCameraCalibration/utilsSelectPoints.py`
   - Update `MANUAL_POINTS_JSON` if you add or refine real‑world points.

4. **Check manual points for extrinsics**
   - File: `1_cameraCalibration/extrinsics.py`
   - Verify `MANUAL_POINTS_JSON` entries match your frames before running.

5. **Run extrinsics**
   - Script: `1_cameraCalibration/extrinsics.py`
   - Computes extrinsics and prints reprojection errors.

6. **Run homography**
   - Script: `2_MultiViewPoint/homography.py`
   - Uses manual points when available and writes `data/homographyMatrix/homography.pkl`.

7. **Run the app**
   - Script: `app/app.py`
   - Loads camera frames and court image for interactive point projection.

## Running the App
Start the Flask server:

```bash
python app/app.py
```

Open the UI in your browser, select a source and destination camera, load images, and click to project points between views and onto the court.


Important paths defined in `utils/config.py`:
- `PATH_COURT` points to `filed_scaled.png` (scaled futsal court).
- `PATH_FRAME_DISTORTED` for `cam_*.png` reference frames.
- `PATH_CALIBRATION_MATRIX` stores intrinsics/extrinsics (`calibration.pkl`).
- `PATH_HOMOGRAPHY_MATRIX` stores homographies (`homography.pkl`).
- `PATH_JSON_DISTORTED` is used by some scripts if present.

If you change the court image scale, regenerate court points and re-run homography.


- The field geometry assumes futsal dimensions defined in `utilsSelectPoints.py`.
