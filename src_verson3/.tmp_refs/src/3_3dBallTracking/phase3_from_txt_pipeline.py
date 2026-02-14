import argparse
import csv
import importlib.util
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.abspath(os.path.join(current_path, os.pardir))
sys.path.append(parent_path)

# Compatibility shim for loading pickled CameraInfo objects stored as module "cameraInfo".
camera_info_path = os.path.join(parent_path, "utils", "cameraInfo.py")
if "cameraInfo" not in sys.modules and os.path.exists(camera_info_path):
    spec = importlib.util.spec_from_file_location("cameraInfo", camera_info_path)
    camera_info_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_info_module)
    sys.modules["cameraInfo"] = camera_info_module

from utils.config import PATH_3D_DETECTIONS_04, PATH_CALIBRATION_MATRIX, PATH_DETECTIONS_04, VALID_CAMERA_NUMBERS
from utils.utils import get_projection_matrix, load_pickle, take_info_camera

LOGGER = logging.getLogger("phase3_txt_pipeline")

WORLD_X_BOUNDS = (0.0, 45.0)
WORLD_Y_BOUNDS = (0.0, 25.0)
WORLD_Z_BOUNDS = (0.0, 8.0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end Phase 3 pipeline from TXT detections (raw frame -> undistort -> triangulate -> filter -> smooth)."
    )
    parser.add_argument("--cam1-txt", default=r"data\txtfiles\cam_1_class0_predictions.txt")
    parser.add_argument("--cam2-txt", default=r"data\txtfiles\cam_2_class0_predictions.txt")
    parser.add_argument("--cam1-video", default=r"data\videos\cam_1.mp4")
    parser.add_argument("--cam2-video", default=r"data\videos\cam_2.mp4")
    parser.add_argument("--manual-shift-cam2", type=int, default=10)
    parser.add_argument("--max-shift", type=int, default=300)
    parser.add_argument("--min-overlap", type=int, default=12)
    parser.add_argument("--reproj-threshold-px", type=float, default=35.0)
    parser.add_argument("--bounds-margin-xy", type=float, default=0.0)
    parser.add_argument("--bounds-margin-z", type=float, default=0.0)
    parser.add_argument("--smooth-window", type=int, default=9)
    parser.add_argument("--overlay-samples", type=int, default=12)
    parser.add_argument("--skip-overlays", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def configure_logging(verbose):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def ensure_file(path_obj, label):
    if not path_obj.exists():
        raise FileNotFoundError(f"{label} not found: {path_obj}")
    LOGGER.info("%s: %s", label, path_obj)


def parse_nullable_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_txt_centers(txt_path):
    ensure_file(txt_path, "Detection TXT")
    centers = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            frame_raw = row.get("frame_index", row.get("frame", i))
            frame_num = parse_nullable_float(frame_raw)
            frame_idx = int(round(frame_num)) if frame_num is not None else int(i)

            x1 = parse_nullable_float(row.get("bbox_x1"))
            y1 = parse_nullable_float(row.get("bbox_y1"))
            x2 = parse_nullable_float(row.get("bbox_x2"))
            y2 = parse_nullable_float(row.get("bbox_y2"))

            if None not in (x1, y1, x2, y2):
                center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            else:
                center = None

            centers[frame_idx] = center

    if not centers:
        raise RuntimeError(f"No rows parsed from {txt_path}")

    max_frame = max(centers.keys())
    full_map = {f: centers.get(f, None) for f in range(0, max_frame + 1)}
    detected = sum(1 for p in full_map.values() if p is not None)
    LOGGER.info("Parsed %s | frames=%d | detected=%d", txt_path, len(full_map), detected)
    return full_map


def load_cameras():
    calibration_path = Path(PATH_CALIBRATION_MATRIX)
    ensure_file(calibration_path, "Calibration PKL")
    cameras_info = load_pickle(str(calibration_path))
    cameras = {}
    for cam_id in VALID_CAMERA_NUMBERS:
        info, _ = take_info_camera(cam_id, cameras_info)
        if info is None:
            raise RuntimeError(f"Camera {cam_id} not found in calibration.")
        for attr in ("mtx", "dist", "newcameramtx", "extrinsic_matrix"):
            if getattr(info, attr, None) is None:
                raise RuntimeError(f"Camera {cam_id} missing calibration field: {attr}")
        cameras[cam_id] = info
        LOGGER.info(
            "Camera %d loaded | mtx=%s dist=%s newK=%s extrinsic=%s",
            cam_id,
            np.asarray(info.mtx).shape,
            np.asarray(info.dist).shape,
            np.asarray(info.newcameramtx).shape,
            np.asarray(info.extrinsic_matrix).shape,
        )
    return cameras


def undistort_point(point_xy, camera_info):
    if point_xy is None:
        return None
    pt = np.array([[[float(point_xy[0]), float(point_xy[1])]]], dtype=np.float32)
    und = cv2.undistortPoints(
        pt,
        np.asarray(camera_info.mtx, dtype=np.float64),
        np.asarray(camera_info.dist, dtype=np.float64),
        P=np.asarray(camera_info.newcameramtx, dtype=np.float64),
    ).reshape(-1, 2)[0]
    if not np.all(np.isfinite(und)):
        return None
    return float(und[0]), float(und[1])


def undistort_map(raw_map, camera_info, label):
    out = {f: undistort_point(p, camera_info) for f, p in raw_map.items()}
    detected = sum(1 for p in out.values() if p is not None)
    LOGGER.info("%s undistorted detections=%d", label, detected)
    return out


def save_detection_pkl(camera_number, video_path, und_map):
    out_dir = Path(PATH_DETECTIONS_04)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    out_path = out_dir / f"detections_cam{camera_number}_{stem}_full.pkl"
    frame_end = max(und_map.keys()) if und_map else -1
    payload = {
        "camera_number": camera_number,
        "video_path": str(Path(video_path).resolve()),
        "video_name": Path(video_path).name,
        "frame_range": [0, int(frame_end)],
        "detections": {
            int(f): (int(round(p[0])), int(round(p[1]))) if p is not None else None for f, p in und_map.items()
        },
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    LOGGER.info("Saved detections PKL camera %d: %s", camera_number, out_path)
    return out_path


def triangulate_point(P1, P2, p1, p2):
    p1v = np.asarray(p1, dtype=np.float64).reshape(2, 1)
    p2v = np.asarray(p2, dtype=np.float64).reshape(2, 1)
    Xh = cv2.triangulatePoints(P1, P2, p1v, p2v).reshape(-1)
    if Xh.shape[0] != 4 or abs(float(Xh[3])) < 1e-12:
        return None
    X = Xh[:3] / Xh[3]
    if not np.all(np.isfinite(X)):
        return None
    return X.astype(np.float64)


def project_point(P, X):
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
    uvw = P @ Xh
    if abs(float(uvw[2])) < 1e-12 or not np.all(np.isfinite(uvw)):
        return None
    return np.array([uvw[0] / uvw[2], uvw[1] / uvw[2]], dtype=np.float64)


def reproj_err(P, X, detected_uv):
    proj = project_point(P, X)
    if proj is None:
        return float("inf")
    d = np.asarray(detected_uv, dtype=np.float64).reshape(-1)[:2]
    return float(np.linalg.norm(proj - d))


def in_world_bounds(X, margin_xy, margin_z):
    x, y, z = float(X[0]), float(X[1]), float(X[2])
    return (
        WORLD_X_BOUNDS[0] - margin_xy <= x <= WORLD_X_BOUNDS[1] + margin_xy
        and WORLD_Y_BOUNDS[0] - margin_xy <= y <= WORLD_Y_BOUNDS[1] + margin_xy
        and WORLD_Z_BOUNDS[0] - margin_z <= z <= WORLD_Z_BOUNDS[1] + margin_z
    )


def estimate_shift(cam1_map, cam2_map, P1, P2, max_shift, min_overlap, reproj_threshold_px, margin_xy, margin_z):
    v1 = sorted([f for f, p in cam1_map.items() if p is not None])
    v2 = set([f for f, p in cam2_map.items() if p is not None])
    if not v1 or not v2:
        LOGGER.warning("Shift estimation fallback to 0 (missing detections).")
        return 0

    best_shift = 0
    best_score = (-1, -1.0, -1, 0)
    for shift in range(-int(max_shift), int(max_shift) + 1):
        overlap = [f for f in v1 if (f - shift) in v2]
        if len(overlap) < int(min_overlap):
            continue

        kept = 0
        tri_n = 0
        for f in overlap:
            p1 = cam1_map[f]
            p2 = cam2_map[f - shift]
            X = triangulate_point(P1, P2, p1, p2)
            if X is None:
                continue
            tri_n += 1
            e1 = reproj_err(P1, X, p1)
            e2 = reproj_err(P2, X, p2)
            if in_world_bounds(X, margin_xy, margin_z) and e1 <= reproj_threshold_px and e2 <= reproj_threshold_px:
                kept += 1
        if tri_n == 0:
            continue

        ratio = kept / float(tri_n)
        score = (kept, ratio, len(overlap), -abs(shift))
        if score > best_score:
            best_score = score
            best_shift = shift

    LOGGER.info("Estimated cam2 shift=%d", best_shift)
    return int(best_shift)


def triangulate_and_filter(cam1_map, cam2_map, shift_cam2, P1, P2, reproj_threshold_px, margin_xy, margin_z):
    shifted_cam2 = {f + shift_cam2 for f, p in cam2_map.items() if p is not None}
    common = sorted(set(cam1_map.keys()).intersection(shifted_cam2))
    if not common:
        raise RuntimeError("No overlapping timeline frames between cam1 and cam2.")
    start, end = common[0], common[-1]
    points_all = {f: [] for f in range(start, end + 1)}
    points_kept = {f: [] for f in range(start, end + 1)}

    stats = {
        "frame_start": int(start),
        "frame_end": int(end),
        "timeline_frames": int(end - start + 1),
        "paired_2d": 0,
        "triangulated": 0,
        "kept": 0,
        "reject_bounds": 0,
        "reject_reprojection": 0,
    }
    errs_kept = []
    for f in range(start, end + 1):
        p1 = cam1_map.get(f)
        p2 = cam2_map.get(f - shift_cam2)
        if p1 is None or p2 is None:
            continue
        stats["paired_2d"] += 1

        X = triangulate_point(P1, P2, p1, p2)
        if X is None:
            continue
        stats["triangulated"] += 1
        points_all[f].append(X.astype(np.float32))

        e1 = reproj_err(P1, X, p1)
        e2 = reproj_err(P2, X, p2)
        if not in_world_bounds(X, margin_xy, margin_z):
            stats["reject_bounds"] += 1
            continue
        if e1 > reproj_threshold_px or e2 > reproj_threshold_px:
            stats["reject_reprojection"] += 1
            continue

        points_kept[f].append(X.astype(np.float32))
        stats["kept"] += 1
        errs_kept.extend([e1, e2])

    stats["kept_mean_reproj_px"] = float(np.mean(errs_kept)) if errs_kept else None
    stats["kept_median_reproj_px"] = float(np.median(errs_kept)) if errs_kept else None
    LOGGER.info(
        "Triangulation stats | paired=%d triangulated=%d kept=%d bounds_reject=%d reproj_reject=%d",
        stats["paired_2d"],
        stats["triangulated"],
        stats["kept"],
        stats["reject_bounds"],
        stats["reject_reprojection"],
    )
    return points_all, points_kept, stats


def extract_points(points_map):
    frames, xyz = [], []
    for f in sorted(points_map.keys()):
        vals = points_map.get(f, [])
        if not vals:
            continue
        p = np.asarray(vals[0], dtype=np.float64).reshape(-1)
        if p.size >= 3 and np.all(np.isfinite(p[:3])):
            frames.append(int(f))
            xyz.append(p[:3])
    if not frames:
        return np.array([], dtype=int), np.zeros((0, 3), dtype=np.float64)
    return np.asarray(frames, dtype=int), np.asarray(xyz, dtype=np.float64)


def moving_average(values, window):
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def smooth_points(points_kept, smooth_window):
    frames, xyz = extract_points(points_kept)
    if len(frames) < 3:
        LOGGER.warning("Skipping smoothing: only %d valid points.", len(frames))
        return {}

    all_frames = np.arange(frames[0], frames[-1] + 1, dtype=int)
    x = np.interp(all_frames, frames, xyz[:, 0])
    y = np.interp(all_frames, frames, xyz[:, 1])
    z = np.interp(all_frames, frames, xyz[:, 2])
    x = moving_average(x, smooth_window)
    y = moving_average(y, smooth_window)
    z = moving_average(z, smooth_window)

    smoothed = {
        int(f): [np.array([xx, yy, zz], dtype=np.float32)] for f, xx, yy, zz in zip(all_frames, x, y, z)
    }
    LOGGER.info("Smoothed trajectory points=%d", len(smoothed))
    return smoothed


def save_points(points_map, path_obj, label):
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(path_obj, "wb") as f:
        pickle.dump(points_map, f)
    LOGGER.info("Saved %s: %s", label, path_obj)


def save_smoothed_csv(smoothed, csv_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "x", "y", "z"])
        for frame_idx in sorted(smoothed.keys()):
            p = np.asarray(smoothed[frame_idx][0], dtype=np.float64).reshape(-1)
            writer.writerow([frame_idx, f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])
    LOGGER.info("Saved smoothed CSV: %s", csv_path)


def save_plots(points_map, out_dir, prefix):
    frames, xyz = extract_points(points_map)
    if len(frames) == 0:
        LOGGER.warning("Skipping plots for %s: no points.", prefix)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xyz[:, 0], xyz[:, 1], color="tab:blue", linewidth=2)
    ax.scatter(xyz[:, 0], xyz[:, 1], s=10, color="tab:cyan")
    ax.set_xlim(-1, 46)
    ax.set_ylim(-1, 26)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"{prefix} top view (X,Y)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_top_view.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(frames, xyz[:, 2], color="tab:green", linewidth=2)
    ax.scatter(frames, xyz[:, 2], s=10, color="tab:olive")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Z")
    ax.set_title(f"{prefix} Z over time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_z_over_time.png", dpi=160)
    plt.close(fig)
    LOGGER.info("Saved plots for %s in %s", prefix, out_dir)


def undistorted_to_raw(point_uv, camera_info):
    if point_uv is None:
        return None
    u, v = float(point_uv[0]), float(point_uv[1])
    k_new = np.asarray(camera_info.newcameramtx, dtype=np.float64)
    k = np.asarray(camera_info.mtx, dtype=np.float64)
    dist = np.asarray(camera_info.dist, dtype=np.float64)
    if k_new.shape != (3, 3) or k.shape != (3, 3):
        return None
    x_n = (u - k_new[0, 2]) / k_new[0, 0]
    y_n = (v - k_new[1, 2]) / k_new[1, 1]
    point_camera = np.array([[x_n, y_n, 1.0]], dtype=np.float32)
    projected, _ = cv2.projectPoints(
        point_camera,
        np.zeros((3, 1), dtype=np.float32),
        np.zeros((3, 1), dtype=np.float32),
        k,
        dist,
    )
    px, py = projected.reshape(-1, 2)[0]
    if not np.isfinite(px) or not np.isfinite(py):
        return None
    return float(px), float(py)


def pick_sample_frames(points_map, n_samples):
    valid = [f for f, vals in points_map.items() if vals]
    valid = sorted(set(valid))
    if not valid:
        return []
    if len(valid) <= n_samples:
        return valid
    idx = np.linspace(0, len(valid) - 1, n_samples).astype(int)
    return [valid[i] for i in idx]


def save_reprojection_overlays(
    out_dir,
    sample_timeline_frames,
    points_kept,
    cam1_raw,
    cam2_raw,
    cam1_video,
    cam2_video,
    shift_cam2,
    P1,
    P2,
    cam1_info,
    cam2_info,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap1 = cv2.VideoCapture(str(cam1_video))
    cap2 = cv2.VideoCapture(str(cam2_video))
    if not cap1.isOpened() or not cap2.isOpened():
        if cap1.isOpened():
            cap1.release()
        if cap2.isOpened():
            cap2.release()
        LOGGER.warning("Skipping overlays: failed to open one of the videos.")
        return 0

    saved = 0
    for t in sample_timeline_frames:
        lst = points_kept.get(t, [])
        if not lst:
            continue
        X = np.asarray(lst[0], dtype=np.float64).reshape(-1)[:3]

        f1 = int(t)
        f2 = int(t - shift_cam2)
        if f2 < 0:
            continue

        cap1.set(cv2.CAP_PROP_POS_FRAMES, f1)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, f2)
        ok1, img1 = cap1.read()
        ok2, img2 = cap2.read()
        if not ok1 or not ok2:
            continue

        p1_det = cam1_raw.get(f1)
        p2_det = cam2_raw.get(f2)
        p1_proj_raw = undistorted_to_raw(project_point(P1, X), cam1_info)
        p2_proj_raw = undistorted_to_raw(project_point(P2, X), cam2_info)

        if p1_det is not None:
            cv2.circle(img1, (int(round(p1_det[0])), int(round(p1_det[1]))), 7, (0, 0, 255), -1)
        if p1_proj_raw is not None:
            cv2.drawMarker(
                img1,
                (int(round(p1_proj_raw[0])), int(round(p1_proj_raw[1]))),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                18,
                2,
            )
        if p1_det is not None and p1_proj_raw is not None:
            err = np.linalg.norm(np.asarray(p1_det) - np.asarray(p1_proj_raw))
            cv2.putText(img1, f"err={err:.1f}px", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        if p2_det is not None:
            cv2.circle(img2, (int(round(p2_det[0])), int(round(p2_det[1]))), 7, (0, 0, 255), -1)
        if p2_proj_raw is not None:
            cv2.drawMarker(
                img2,
                (int(round(p2_proj_raw[0])), int(round(p2_proj_raw[1]))),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                18,
                2,
            )
        if p2_det is not None and p2_proj_raw is not None:
            err = np.linalg.norm(np.asarray(p2_det) - np.asarray(p2_proj_raw))
            cv2.putText(img2, f"err={err:.1f}px", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        cv2.putText(
            img1,
            f"timeline={t} cam1_frame={f1}",
            (20, img1.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            img2,
            f"timeline={t} cam2_frame={f2}",
            (20, img2.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        out1 = out_dir / f"cam1_timeline_{t:04d}_frame_{f1:04d}.jpg"
        out2 = out_dir / f"cam2_timeline_{t:04d}_frame_{f2:04d}.jpg"
        cv2.imwrite(str(out1), img1)
        cv2.imwrite(str(out2), img2)
        saved += 2

    cap1.release()
    cap2.release()
    LOGGER.info("Saved reprojection overlays: %d image(s) -> %s", saved, out_dir)
    return saved


def main():
    args = parse_args()
    configure_logging(args.verbose)

    cam1_txt = Path(args.cam1_txt)
    cam2_txt = Path(args.cam2_txt)
    cam1_video = Path(args.cam1_video)
    cam2_video = Path(args.cam2_video)

    ensure_file(cam1_video, "Camera 1 video")
    ensure_file(cam2_video, "Camera 2 video")
    cameras = load_cameras()

    cam1_raw = read_txt_centers(cam1_txt)
    cam2_raw = read_txt_centers(cam2_txt)
    cam1_und = undistort_map(cam1_raw, cameras[1], "Cam1")
    cam2_und = undistort_map(cam2_raw, cameras[2], "Cam2")

    det_pkl_1 = save_detection_pkl(1, cam1_video, cam1_und)
    det_pkl_2 = save_detection_pkl(2, cam2_video, cam2_und)

    P1 = np.asarray(get_projection_matrix(cameras[1]), dtype=np.float64)
    P2 = np.asarray(get_projection_matrix(cameras[2]), dtype=np.float64)
    LOGGER.info("Projection matrices ready | P1=%s P2=%s", P1.shape, P2.shape)

    if args.manual_shift_cam2 is not None:
        shift_cam2 = int(args.manual_shift_cam2)
        LOGGER.info("Using manual shift cam2=%d", shift_cam2)
    else:
        shift_cam2 = estimate_shift(
            cam1_und,
            cam2_und,
            P1,
            P2,
            args.max_shift,
            args.min_overlap,
            args.reproj_threshold_px,
            args.bounds_margin_xy,
            args.bounds_margin_z,
        )

    points_all, points_kept, tri_stats = triangulate_and_filter(
        cam1_und,
        cam2_und,
        shift_cam2,
        P1,
        P2,
        args.reproj_threshold_px,
        args.bounds_margin_xy,
        args.bounds_margin_z,
    )
    points_smoothed = smooth_points(points_kept, args.smooth_window)

    out_3d_dir = Path(PATH_3D_DETECTIONS_04)
    out_3d_dir.mkdir(parents=True, exist_ok=True)
    named = f"cam_1_vs_cam_2_shift_{shift_cam2:+d}".replace("+", "p").replace("-", "m")
    pkl_all = out_3d_dir / f"points_3d_full_{named}_unfiltered.pkl"
    pkl_named = out_3d_dir / f"points_3d_full_{named}.pkl"
    pkl_latest = out_3d_dir / "points_3d_full_video.pkl"
    pkl_smooth = out_3d_dir / "points_3d_full_video_smoothed.pkl"
    csv_smooth = out_3d_dir / "points_3d_full_video_smoothed.csv"
    report_path = out_3d_dir / "phase3_report_from_txt.json"

    save_points(points_all, pkl_all, "3D unfiltered")
    save_points(points_kept, pkl_named, "3D filtered (named)")
    save_points(points_kept, pkl_latest, "3D filtered (latest)")
    if points_smoothed:
        save_points(points_smoothed, pkl_smooth, "3D smoothed")
        save_smoothed_csv(points_smoothed, csv_smooth)

    debug_dir = out_3d_dir / "phase3_debug"
    save_plots(points_kept, debug_dir, "filtered")
    if points_smoothed:
        save_plots(points_smoothed, debug_dir, "smoothed")

    overlay_dir = debug_dir / "reprojection_overlays"
    overlay_saved = 0
    if args.skip_overlays:
        LOGGER.info("Skipping reprojection overlays (--skip-overlays).")
    else:
        sample_frames = pick_sample_frames(points_kept, args.overlay_samples)
        overlay_saved = save_reprojection_overlays(
            overlay_dir,
            sample_frames,
            points_kept,
            cam1_raw,
            cam2_raw,
            cam1_video,
            cam2_video,
            shift_cam2,
            P1,
            P2,
            cameras[1],
            cameras[2],
        )

    report = {
        "inputs": {
            "cam1_txt": str(cam1_txt),
            "cam2_txt": str(cam2_txt),
            "cam1_video": str(cam1_video),
            "cam2_video": str(cam2_video),
            "calibration_pkl": str(Path(PATH_CALIBRATION_MATRIX)),
        },
        "outputs": {
            "detections_cam1_pkl": str(det_pkl_1),
            "detections_cam2_pkl": str(det_pkl_2),
            "points_3d_unfiltered_pkl": str(pkl_all),
            "points_3d_filtered_named_pkl": str(pkl_named),
            "points_3d_filtered_latest_pkl": str(pkl_latest),
            "points_3d_smoothed_pkl": str(pkl_smooth) if points_smoothed else None,
            "points_3d_smoothed_csv": str(csv_smooth) if points_smoothed else None,
            "debug_plot_dir": str(debug_dir),
            "reprojection_overlay_dir": str(overlay_dir) if overlay_saved > 0 else None,
        },
        "settings": {
            "manual_shift_cam2": args.manual_shift_cam2,
            "used_shift_cam2": int(shift_cam2),
            "max_shift": int(args.max_shift),
            "min_overlap": int(args.min_overlap),
            "reproj_threshold_px": float(args.reproj_threshold_px),
            "bounds": {
                "x": list(WORLD_X_BOUNDS),
                "y": list(WORLD_Y_BOUNDS),
                "z": list(WORLD_Z_BOUNDS),
                "margin_xy": float(args.bounds_margin_xy),
                "margin_z": float(args.bounds_margin_z),
            },
            "smooth_window": int(args.smooth_window),
            "overlay_samples": int(args.overlay_samples),
        },
        "summary": tri_stats,
        "overlay_saved_images": int(overlay_saved),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    LOGGER.info("Saved report: %s", report_path)

    LOGGER.info(
        "Done | shift_cam2=%d | kept_3d_points=%d | smoothed_points=%d",
        shift_cam2,
        tri_stats.get("kept", 0),
        len(points_smoothed),
    )


if __name__ == "__main__":
    main()
