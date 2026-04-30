"""
Run the current best ball court-fusion sequence after saveDetections.py.

This script intentionally does not run detection, calibration, homography
generation, or video rendering. It runs:
1) optional trackBallDetections2D.py
2) ball_motion_fusion.py
3) smoothBallMotionFusion.py
4) optional diagnoseHybridBallMotionFusion.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_RAW_JSONL = "data/videos/ball_2d_map_fusion/ball_motion_fused_ownership.jsonl"
DEFAULT_RAW_REPORT = "data/videos/ball_2d_map_fusion/ball_motion_fused_ownership_report.json"
DEFAULT_SMOOTHED_JSONL = "data/videos/ball_2d_map_fusion/ball_motion_fused_smoothed.jsonl"
DEFAULT_SMOOTHED_REPORT = "data/videos/ball_2d_map_fusion/ball_motion_fused_smoothed_report.json"
DEFAULT_DIAG_JSON = "data/videos/ball_2d_map_fusion/smoothed_jitter_diagnosis_report.json"
DEFAULT_DIAG_TXT = "data/videos/ball_2d_map_fusion/smoothed_jitter_diagnosis_summary.txt"
DEFAULT_RANGE_RAW_JSONL = "data/videos/ball_2d_map_fusion/ball_range_ownership_fused.jsonl"
DEFAULT_RANGE_RAW_REPORT = "data/videos/ball_2d_map_fusion/ball_range_ownership_fused_report.json"
DEFAULT_RANGE_SMOOTHED_JSONL = "data/videos/ball_2d_map_fusion/ball_range_ownership_smoothed.jsonl"
DEFAULT_RANGE_SMOOTHED_REPORT = "data/videos/ball_2d_map_fusion/ball_range_ownership_smoothed_report.json"
DEFAULT_RANGE_DIAG_JSON = "data/videos/ball_2d_map_fusion/range_ownership_jitter_diagnosis_report.json"
DEFAULT_RANGE_DIAG_TXT = "data/videos/ball_2d_map_fusion/range_ownership_jitter_diagnosis_summary.txt"
DEFAULT_RANGE_DECISION_DEBUG_JSONL = "data/videos/ball_2d_map_fusion/range_ownership_decision_debug.jsonl"
DEFAULT_RANGE_LOGIC_DIAG_JSON = "data/videos/ball_2d_map_fusion/range_ownership_logic_diagnosis_report.json"
DEFAULT_RANGE_LOGIC_DIAG_TXT = "data/videos/ball_2d_map_fusion/range_ownership_logic_diagnosis_summary.txt"
DEFAULT_RANGE_SWEEP_DIR = "data/videos/ball_2d_map_fusion/range_ownership_sweeps"
DEFAULT_CAM1_TRACK_2D = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam1.jsonl"
DEFAULT_CAM2_TRACK_2D = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam2.jsonl"
DEFAULT_TRACK_2D_REPORT = "data/videos/ball_2d_map_fusion/ball_tracks_2d_report.json"
DEFAULT_CAM1_COURT_TRACK = "data/videos/ball_2d_map_fusion/ball_court_track_cam1.jsonl"
DEFAULT_CAM2_COURT_TRACK = "data/videos/ball_2d_map_fusion/ball_court_track_cam2.jsonl"
DEFAULT_COURT_TRACK_REPORT = "data/videos/ball_2d_map_fusion/ball_court_track_report.json"
DEFAULT_VIEWER_OUTPUT = "data/videos/annotated_3d/fused_cam1_cam2_ball_authoritative.mp4"
DEFAULT_RANGE_VIEWER_OUTPUT = "data/videos/annotated_3d/fused_cam1_cam2_ball_range_ownership.mp4"


def log(message: str) -> None:
    print(f"[BEST-BALL-FUSION] {message}", flush=True)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def import_fusion_module(root: Path) -> Any:
    fusion_path = root / "3_3dBallTracking" / "ball_motion_fusion.py"
    spec = importlib.util.spec_from_file_location("ball_motion_fusion_runner_import", fusion_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {fusion_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def validate_detection_inputs(root: Path, cam1_detections: str, cam2_detections: str) -> tuple[str, str]:
    if cam1_detections:
        path = root / cam1_detections if not Path(cam1_detections).is_absolute() else Path(cam1_detections)
        if not path.exists():
            raise FileNotFoundError(f"cam1 detection PKL not found: {path}")
    if cam2_detections:
        path = root / cam2_detections if not Path(cam2_detections).is_absolute() else Path(cam2_detections)
        if not path.exists():
            raise FileNotFoundError(f"cam2 detection PKL not found: {path}")

    if cam1_detections and cam2_detections:
        return cam1_detections, cam2_detections

    module = import_fusion_module(root)
    cam1_path = cam1_detections or module.find_latest_detection_file(1)
    cam2_path = cam2_detections or module.find_latest_detection_file(2)
    if not cam1_path:
        raise FileNotFoundError("No cam1 detection PKL found. Run saveDetections.py for cam1 first.")
    if not cam2_path:
        raise FileNotFoundError("No cam2 detection PKL found. Run saveDetections.py for cam2 first.")
    log(f"cam1 detection input: {cam1_path}")
    log(f"cam2 detection input: {cam2_path}")
    return str(cam1_path), str(cam2_path)


def run_command(command: List[str], root: Path) -> None:
    log("running: " + " ".join(shlex.quote(part) for part in command))
    subprocess.run(command, cwd=str(root), check=True)


def append_if_value(command: List[str], flag: str, value: Any) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_viewer_command(
    smoothed_jsonl: str,
    authoritative_viewer_hint: int = 1,
    output_path: str = DEFAULT_VIEWER_OUTPUT,
) -> str:
    authoritative_line = "  --authoritative-fusion-map 1 `\n" if bool(int(authoritative_viewer_hint)) else ""
    return (
        "python 3_3dBallTracking/viewBall2D3DVideo.py `\n"
        "  --mode fused `\n"
        f"  --fusion-map-jsonl {smoothed_jsonl} `\n"
        "  --use-fusion-map-for-court 1 `\n"
        f"{authoritative_line}"
        "  --draw-court-debug-candidates 0 `\n"
        f"  --output {output_path}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run best current ball fusion and smoothing sequence.")
    parser.add_argument("--fusion-mode", choices=["motion_3d", "range_ownership"], default="range_ownership")
    parser.add_argument("--cam1-detections", default="")
    parser.add_argument("--cam2-detections", default="")
    parser.add_argument("--raw-output-jsonl", default=DEFAULT_RAW_JSONL)
    parser.add_argument("--raw-output-report", default=DEFAULT_RAW_REPORT)
    parser.add_argument("--smoothed-output-jsonl", default=DEFAULT_SMOOTHED_JSONL)
    parser.add_argument("--smoothed-output-report", default=DEFAULT_SMOOTHED_REPORT)
    parser.add_argument("--preset", choices=["balanced", "stable", "strict"], default="stable")
    parser.add_argument("--run-diagnosis", type=int, default=1)
    parser.add_argument("--diagnosis-output-json", default=DEFAULT_DIAG_JSON)
    parser.add_argument("--diagnosis-output-txt", default=DEFAULT_DIAG_TXT)
    parser.add_argument("--run-2d-tracker", type=int, default=1)
    parser.add_argument("--max-2d-prediction-gap", type=int, default=5)
    parser.add_argument("--cam1-track-2d", default=DEFAULT_CAM1_TRACK_2D)
    parser.add_argument("--cam2-track-2d", default=DEFAULT_CAM2_TRACK_2D)
    parser.add_argument("--track-2d-report", default=DEFAULT_TRACK_2D_REPORT)
    parser.add_argument("--air-use-raw-detections-only", type=int, default=1)
    parser.add_argument("--real-observations-only", type=int, default=1)
    parser.add_argument("--allow-predicted-2d-as-measurement", type=int, default=0)
    parser.add_argument("--allow-predicted-final-output", type=int, default=0)
    parser.add_argument("--allow-mono-ray-transition-output", type=int, default=0)
    parser.add_argument("--transition-require-real-anchor", type=int, default=1)
    parser.add_argument("--hide-weak-transition-rows", type=int, default=1)
    parser.add_argument("--prefer-ground-homography-over-mono-ray", type=int, default=1)
    parser.add_argument("--mono-ray-ground-override-max-step-px", type=float, default=120.0)
    parser.add_argument("--mono-ray-ground-override-margin-px", type=float, default=180.0)
    parser.add_argument("--authoritative-viewer-hint", type=int, default=1)

    # Range ownership fusion parameters.
    parser.add_argument("--cam1-side", choices=["left", "right"], default="right")
    parser.add_argument("--cam2-side", choices=["left", "right"], default="left")
    parser.add_argument("--ownership-split-m", type=float, default=25.0)
    parser.add_argument("--ownership-overlap-m", type=float, default=10.0)
    parser.add_argument("--ownership-hysteresis-m", type=float, default=1.0)
    parser.add_argument("--agreement-threshold-m", type=float, default=1.5)
    parser.add_argument("--range-max-step-px", type=float, default=130.0)
    parser.add_argument("--range-max-gap-frames", type=int, default=12)
    parser.add_argument("--range-court-width-m", type=float, default=45.0)
    parser.add_argument("--range-court-height-m", type=float, default=25.5)
    parser.add_argument("--allow-nonowner-temporal-fallback", type=int, default=1)
    parser.add_argument("--nonowner-max-step-px", type=float, default=110.0)
    parser.add_argument("--allow-short-gap-track-as-candidate", type=int, default=1)
    parser.add_argument("--allow-short-gap-track-as-final", type=int, default=1)
    parser.add_argument("--short-gap-max-age", type=int, default=2)
    parser.add_argument("--short-gap-max-step-px", type=float, default=50.0)
    parser.add_argument("--range-debug", type=int, default=1)
    parser.add_argument("--range-decision-debug-jsonl", default=DEFAULT_RANGE_DECISION_DEBUG_JSONL)
    parser.add_argument("--range-run-logic-diagnosis", type=int, default=1)
    parser.add_argument("--range-logic-diagnosis-output-json", default=DEFAULT_RANGE_LOGIC_DIAG_JSON)
    parser.add_argument("--range-logic-diagnosis-output-txt", default=DEFAULT_RANGE_LOGIC_DIAG_TXT)
    parser.add_argument("--run-range-sweep", type=int, default=0)
    parser.add_argument("--range-sweep-output-dir", default=DEFAULT_RANGE_SWEEP_DIR)
    parser.add_argument("--range-sweep-search-mode", choices=["grid", "coarse_to_fine", "random"], default="coarse_to_fine")
    parser.add_argument("--range-sweep-max-runs", type=int, default=80)
    parser.add_argument("--range-sweep-top-k-refine", type=int, default=8)
    parser.add_argument("--range-sweep-seed", type=int, default=13)
    parser.add_argument("--run-court-map-tracker", type=int, default=1)
    parser.add_argument("--cam1-court-track", default=DEFAULT_CAM1_COURT_TRACK)
    parser.add_argument("--cam2-court-track", default=DEFAULT_CAM2_COURT_TRACK)
    parser.add_argument("--court-track-report", default=DEFAULT_COURT_TRACK_REPORT)
    parser.add_argument("--allow-short-gap-court-track", type=int, default=1)
    parser.add_argument("--allow-short-gap-court-anchor", type=int, default=0)
    parser.add_argument("--max-court-step-px", type=float, default=120.0)
    parser.add_argument("--max-court-gap-fill-frames", type=int, default=8)
    parser.add_argument("--court-smooth-half", type=int, default=3)
    parser.add_argument("--court-smooth-sigma", type=float, default=1.2)
    parser.add_argument("--prefer-court-track", type=int, default=1)
    parser.add_argument("--use-homography-disagreement-state", type=int, default=1)
    parser.add_argument("--ground-agreement-m", type=float, default=2.0)
    parser.add_argument("--air-disagreement-m", type=float, default=4.0)
    parser.add_argument("--air-enter-frames", type=int, default=2)
    parser.add_argument("--ground-enter-frames", type=int, default=3)
    parser.add_argument("--air-policy", choices=["hide", "stereo_3d", "video_trail_interpolate", "hybrid", "hybrid_weighted", "hold_short", "stereo_or_hide", "interpolate_only"], default="hybrid_weighted")
    parser.add_argument("--air-stereo-max-reproj-px", type=float, default=10.0)
    parser.add_argument("--air-max-step-px", type=float, default=140.0)
    parser.add_argument("--air-max-gap-fill-frames", type=int, default=8)
    parser.add_argument("--air-allow-mono-video-hold", type=int, default=1)
    parser.add_argument("--air-mono-hold-max-frames", type=int, default=3)
    parser.add_argument("--air-mono-hold-max-step-px", type=float, default=70.0)
    parser.add_argument("--air-mono-min-confidence", type=float, default=0.45)
    parser.add_argument("--air-interpolate-max-gap-frames", type=int, default=10)
    parser.add_argument("--air-interpolate-require-bracketed", type=int, default=1)
    parser.add_argument("--ground-policy", choices=["ownership", "closest_to_previous", "best_candidate", "hybrid", "weighted"], default="weighted")
    parser.add_argument("--ownership-weight", type=float, default=0.35)
    parser.add_argument("--continuity-weight", type=float, default=0.35)
    parser.add_argument("--source-quality-weight", type=float, default=0.15)
    parser.add_argument("--confidence-weight", type=float, default=0.10)
    parser.add_argument("--agreement-weight", type=float, default=0.05)
    parser.add_argument("--step-penalty-weight", type=float, default=0.35)
    parser.add_argument("--weighted-max-step-px", type=float, default=130.0)
    parser.add_argument("--weighted-min-score", type=float, default=0.35)

    # Smoother hyperparameters. Defaults match the optimized range-ownership profile.
    parser.add_argument("--window-half-frames", type=int, default=None)
    parser.add_argument("--min-window-observations", type=int, default=None)
    parser.add_argument("--outlier-distance-px", type=float, default=None)
    parser.add_argument("--max-gap-fill-frames", type=int, default=25)
    parser.add_argument("--final-smooth-half", type=int, default=9)
    parser.add_argument("--final-smooth-sigma", type=float, default=None)
    parser.add_argument("--include-predicted-as-weak", type=int, default=None)
    parser.add_argument("--include-ground-motion-fallback-as-weak", type=int, default=None)
    parser.add_argument("--max-display-gap-fill-frames", type=int, default=10)
    parser.add_argument("--hide-long-gap-fill", type=int, default=None)
    parser.add_argument("--hide-low-confidence-smoothed", type=int, default=None)
    parser.add_argument("--min-smoothed-display-confidence", type=float, default=None)
    parser.add_argument("--min-observation-confidence", type=float, default=None)
    parser.add_argument("--min-medium-observation-confidence", type=float, default=None)
    parser.add_argument("--preserve-air-motion", type=int, default=None)
    parser.add_argument("--adaptive-smoothing", type=int, default=0)
    parser.add_argument("--ground-final-smooth-half", type=int, default=3)
    parser.add_argument("--ground-final-smooth-sigma", type=float, default=1.2)
    parser.add_argument("--air-final-smooth-half", type=int, default=5)
    parser.add_argument("--air-final-smooth-sigma", type=float, default=2.0)
    parser.add_argument("--max-ground-smoothing-displacement-px", type=float, default=15.0)
    parser.add_argument("--max-air-smoothing-displacement-px", type=float, default=25.0)

    parser.add_argument("--fusion-extra-args", default="", help="Extra raw-fusion CLI args, parsed with shlex.")
    parser.add_argument("--smoother-extra-args", default="", help="Extra smoother CLI args, parsed with shlex.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = repo_root()
    if args.fusion_mode == "range_ownership":
        if args.raw_output_jsonl == DEFAULT_RAW_JSONL:
            args.raw_output_jsonl = DEFAULT_RANGE_RAW_JSONL
        if args.raw_output_report == DEFAULT_RAW_REPORT:
            args.raw_output_report = DEFAULT_RANGE_RAW_REPORT
        if args.smoothed_output_jsonl == DEFAULT_SMOOTHED_JSONL:
            args.smoothed_output_jsonl = DEFAULT_RANGE_SMOOTHED_JSONL
        if args.smoothed_output_report == DEFAULT_SMOOTHED_REPORT:
            args.smoothed_output_report = DEFAULT_RANGE_SMOOTHED_REPORT
        if args.diagnosis_output_json == DEFAULT_DIAG_JSON:
            args.diagnosis_output_json = DEFAULT_RANGE_DIAG_JSON
        if args.diagnosis_output_txt == DEFAULT_DIAG_TXT:
            args.diagnosis_output_txt = DEFAULT_RANGE_DIAG_TXT
    selected_preset = args.preset or ("stable" if args.fusion_mode == "range_ownership" else "strict")
    cam1_detection_path, cam2_detection_path = validate_detection_inputs(root, args.cam1_detections, args.cam2_detections)

    if bool(int(args.run_2d_tracker)):
        track_cmd = [
            sys.executable,
            "3_3dBallTracking/trackBallDetections2D.py",
            "--cam1-detections",
            cam1_detection_path,
            "--cam2-detections",
            cam2_detection_path,
            "--cam1-output-jsonl",
            args.cam1_track_2d,
            "--cam2-output-jsonl",
            args.cam2_track_2d,
            "--output-report",
            args.track_2d_report,
            "--max-prediction-gap",
            str(args.max_2d_prediction_gap),
        ]
        run_command(track_cmd, root)

    if args.fusion_mode == "range_ownership" and bool(int(args.run_court_map_tracker)):
        court_track_cmd = [
            sys.executable,
            "3_3dBallTracking/trackPerCameraCourtMap.py",
            "--cam",
            "both",
            "--cam1-detections",
            cam1_detection_path,
            "--cam2-detections",
            cam2_detection_path,
            "--cam1-output-jsonl",
            args.cam1_court_track,
            "--cam2-output-jsonl",
            args.cam2_court_track,
            "--output-report",
            args.court_track_report,
            "--court-width-m",
            str(args.range_court_width_m),
            "--court-height-m",
            str(args.range_court_height_m),
            "--allow-short-gap-court-track",
            str(args.allow_short_gap_court_track),
            "--allow-short-gap-court-anchor",
            str(args.allow_short_gap_court_anchor),
            "--max-court-step-px",
            str(args.max_court_step_px),
            "--max-court-gap-fill-frames",
            str(args.max_court_gap_fill_frames),
            "--court-smooth-half",
            str(args.court_smooth_half),
            "--court-smooth-sigma",
            str(args.court_smooth_sigma),
            "--video-trail-len",
            "10",
        ]
        if bool(int(args.run_2d_tracker)):
            court_track_cmd.extend(
                [
                    "--cam1-track-2d",
                    args.cam1_track_2d,
                    "--cam2-track-2d",
                    args.cam2_track_2d,
                ]
            )
        run_command(court_track_cmd, root)

    if args.fusion_mode == "range_ownership":
        raw_cmd = [
            sys.executable,
            "3_3dBallTracking/ball_range_ownership_fusion.py",
            "--output-jsonl",
            args.raw_output_jsonl,
            "--output-report",
            args.raw_output_report,
            "--cam1-detections",
            cam1_detection_path,
            "--cam2-detections",
            cam2_detection_path,
            "--cam1-court-track",
            args.cam1_court_track,
            "--cam2-court-track",
            args.cam2_court_track,
            "--prefer-court-track",
            str(args.prefer_court_track),
            "--cam1-side",
            args.cam1_side,
            "--cam2-side",
            args.cam2_side,
            "--ownership-overlap-m",
            str(args.ownership_overlap_m),
            "--ownership-hysteresis-m",
            str(args.ownership_hysteresis_m),
            "--agreement-threshold-m",
            str(args.agreement_threshold_m),
            "--max-step-px",
            str(args.range_max_step_px),
            "--max-gap-frames",
            str(args.range_max_gap_frames),
            "--allow-nonowner-temporal-fallback",
            str(args.allow_nonowner_temporal_fallback),
            "--nonowner-max-step-px",
            str(args.nonowner_max_step_px if args.nonowner_max_step_px is not None else args.range_max_step_px),
            "--court-width-m",
            str(args.range_court_width_m),
            "--court-height-m",
            str(args.range_court_height_m),
            "--use-2d-track",
            "1" if bool(int(args.run_2d_tracker)) else "0",
            "--allow-short-gap-track-as-candidate",
            str(args.allow_short_gap_track_as_candidate),
            "--allow-short-gap-track-as-final",
            str(args.allow_short_gap_track_as_final),
            "--short-gap-max-age",
            str(args.short_gap_max_age),
            "--short-gap-max-step-px",
            str(args.short_gap_max_step_px),
            "--use-homography-disagreement-state",
            str(args.use_homography_disagreement_state),
            "--ground-agreement-m",
            str(args.ground_agreement_m),
            "--air-disagreement-m",
            str(args.air_disagreement_m),
            "--air-enter-frames",
            str(args.air_enter_frames),
            "--ground-enter-frames",
            str(args.ground_enter_frames),
            "--air-policy",
            args.air_policy,
            "--air-stereo-max-reproj-px",
            str(args.air_stereo_max_reproj_px),
            "--air-max-step-px",
            str(args.air_max_step_px),
            "--air-max-gap-fill-frames",
            str(args.air_max_gap_fill_frames),
            "--air-allow-mono-video-hold",
            str(args.air_allow_mono_video_hold),
            "--air-mono-hold-max-frames",
            str(args.air_mono_hold_max_frames),
            "--air-mono-hold-max-step-px",
            str(args.air_mono_hold_max_step_px),
            "--air-mono-min-confidence",
            str(args.air_mono_min_confidence),
            "--air-interpolate-max-gap-frames",
            str(args.air_interpolate_max_gap_frames),
            "--air-interpolate-require-bracketed",
            str(args.air_interpolate_require_bracketed),
            "--ground-policy",
            args.ground_policy,
            "--ownership-weight",
            str(args.ownership_weight),
            "--continuity-weight",
            str(args.continuity_weight),
            "--source-quality-weight",
            str(args.source_quality_weight),
            "--confidence-weight",
            str(args.confidence_weight),
            "--agreement-weight",
            str(args.agreement_weight),
            "--step-penalty-weight",
            str(args.step_penalty_weight),
            "--weighted-max-step-px",
            str(args.weighted_max_step_px),
            "--weighted-min-score",
            str(args.weighted_min_score),
        ]
        if args.ownership_split_m is not None:
            raw_cmd.extend(["--ownership-split-m", str(args.ownership_split_m)])
        if bool(int(args.run_2d_tracker)):
            raw_cmd.extend(
                [
                    "--cam1-track-2d",
                    args.cam1_track_2d,
                    "--cam2-track-2d",
                    args.cam2_track_2d,
                ]
            )
        if bool(int(args.range_debug)):
            raw_cmd.extend(
                [
                    "--debug-range-decisions",
                    "1",
                    "--debug-output-jsonl",
                    args.range_decision_debug_jsonl,
                ]
            )
    else:
        raw_cmd = [
            sys.executable,
            "3_3dBallTracking/ball_motion_fusion.py",
            "--output-jsonl",
            args.raw_output_jsonl,
            "--output-report",
            args.raw_output_report,
            "--air-use-raw-detections-only",
            str(args.air_use_raw_detections_only),
            "--real-observations-only",
            str(args.real_observations_only),
            "--allow-predicted-2d-as-measurement",
            str(args.allow_predicted_2d_as_measurement),
            "--allow-predicted-final-output",
            str(args.allow_predicted_final_output),
            "--allow-mono-ray-transition-output",
            str(args.allow_mono_ray_transition_output),
            "--transition-require-real-anchor",
            str(args.transition_require_real_anchor),
            "--hide-weak-transition-rows",
            str(args.hide_weak_transition_rows),
            "--prefer-ground-homography-over-mono-ray",
            str(args.prefer_ground_homography_over_mono_ray),
            "--mono-ray-ground-override-max-step-px",
            str(args.mono_ray_ground_override_max_step_px),
            "--mono-ray-ground-override-margin-px",
            str(args.mono_ray_ground_override_margin_px),
        ]
        if args.cam1_detections:
            raw_cmd.extend(["--cam1-detections", args.cam1_detections])
        if args.cam2_detections:
            raw_cmd.extend(["--cam2-detections", args.cam2_detections])
        if bool(int(args.run_2d_tracker)):
            raw_cmd.extend(
                [
                    "--cam1-track-2d",
                    args.cam1_track_2d,
                    "--cam2-track-2d",
                    args.cam2_track_2d,
                    "--prefer-track-2d",
                    "1",
                ]
            )
    if args.fusion_extra_args.strip():
        raw_cmd.extend(shlex.split(args.fusion_extra_args))
    run_command(raw_cmd, root)

    smooth_cmd = [
        sys.executable,
        "3_3dBallTracking/smoothBallMotionFusion.py",
        "--input-jsonl",
        args.raw_output_jsonl,
        "--output-jsonl",
        args.smoothed_output_jsonl,
        "--output-report",
        args.smoothed_output_report,
        "--preset",
        selected_preset,
    ]
    append_if_value(smooth_cmd, "--window-half-frames", args.window_half_frames)
    append_if_value(smooth_cmd, "--min-window-observations", args.min_window_observations)
    append_if_value(smooth_cmd, "--outlier-distance-px", args.outlier_distance_px)
    append_if_value(smooth_cmd, "--max-gap-fill-frames", args.max_gap_fill_frames)
    append_if_value(smooth_cmd, "--final-smooth-half", args.final_smooth_half)
    append_if_value(smooth_cmd, "--final-smooth-sigma", args.final_smooth_sigma)
    append_if_value(smooth_cmd, "--include-predicted-as-weak", args.include_predicted_as_weak)
    append_if_value(smooth_cmd, "--include-ground-motion-fallback-as-weak", args.include_ground_motion_fallback_as_weak)
    append_if_value(smooth_cmd, "--max-display-gap-fill-frames", args.max_display_gap_fill_frames)
    append_if_value(smooth_cmd, "--hide-long-gap-fill", args.hide_long_gap_fill)
    append_if_value(smooth_cmd, "--hide-low-confidence-smoothed", args.hide_low_confidence_smoothed)
    append_if_value(smooth_cmd, "--min-smoothed-display-confidence", args.min_smoothed_display_confidence)
    append_if_value(smooth_cmd, "--min-observation-confidence", args.min_observation_confidence)
    append_if_value(smooth_cmd, "--min-medium-observation-confidence", args.min_medium_observation_confidence)
    append_if_value(smooth_cmd, "--preserve-air-motion", args.preserve_air_motion)
    append_if_value(smooth_cmd, "--adaptive-smoothing", args.adaptive_smoothing)
    append_if_value(smooth_cmd, "--ground-final-smooth-half", args.ground_final_smooth_half)
    append_if_value(smooth_cmd, "--ground-final-smooth-sigma", args.ground_final_smooth_sigma)
    append_if_value(smooth_cmd, "--air-final-smooth-half", args.air_final_smooth_half)
    append_if_value(smooth_cmd, "--air-final-smooth-sigma", args.air_final_smooth_sigma)
    append_if_value(smooth_cmd, "--max-ground-smoothing-displacement-px", args.max_ground_smoothing_displacement_px)
    append_if_value(smooth_cmd, "--max-air-smoothing-displacement-px", args.max_air_smoothing_displacement_px)
    if args.smoother_extra_args.strip():
        smooth_cmd.extend(shlex.split(args.smoother_extra_args))
    run_command(smooth_cmd, root)

    diagnosis_json = ""
    if bool(int(args.run_diagnosis)):
        diag_cmd = [
            sys.executable,
            "3_3dBallTracking/diagnoseHybridBallMotionFusion.py",
            "--jsonl",
            args.smoothed_output_jsonl,
            "--report",
            args.smoothed_output_report,
            "--output-json",
            args.diagnosis_output_json,
            "--output-txt",
            args.diagnosis_output_txt,
        ]
        run_command(diag_cmd, root)
        diagnosis_json = args.diagnosis_output_json

    range_logic_json = ""
    if args.fusion_mode == "range_ownership" and bool(int(args.range_run_logic_diagnosis)):
        logic_cmd = [
            sys.executable,
            "3_3dBallTracking/diagnoseRangeOwnershipFusion.py",
            "--fusion-jsonl",
            args.raw_output_jsonl,
            "--fusion-report",
            args.raw_output_report,
            "--decision-debug-jsonl",
            args.range_decision_debug_jsonl,
            "--output-json",
            args.range_logic_diagnosis_output_json,
            "--output-txt",
            args.range_logic_diagnosis_output_txt,
        ]
        run_command(logic_cmd, root)
        range_logic_json = args.range_logic_diagnosis_output_json

    range_sweep_json = ""
    range_sweep_txt = ""
    if args.fusion_mode == "range_ownership" and bool(int(args.run_range_sweep)):
        sweep_cmd = [
            sys.executable,
            "3_3dBallTracking/sweepRangeOwnershipParams.py",
            "--search-mode",
            args.range_sweep_search_mode,
            "--max-runs",
            str(args.range_sweep_max_runs),
            "--top-k-refine",
            str(args.range_sweep_top_k_refine),
            "--seed",
            str(args.range_sweep_seed),
            "--output-dir",
            args.range_sweep_output_dir,
            "--cam1-track-2d",
            args.cam1_track_2d,
            "--cam2-track-2d",
            args.cam2_track_2d,
            "--cam1-side",
            args.cam1_side,
            "--cam2-side",
            args.cam2_side,
            "--court-width-m",
            str(args.range_court_width_m),
            "--court-height-m",
            str(args.range_court_height_m),
            "--max-gap-frames",
            str(args.range_max_gap_frames),
        ]
        if args.ownership_split_m is not None:
            sweep_cmd.extend(["--ownership-split-m", str(args.ownership_split_m)])
        run_command(sweep_cmd, root)
        range_sweep_json = str(Path(args.range_sweep_output_dir) / "range_ownership_sweep_results.json")
        range_sweep_txt = str(Path(args.range_sweep_output_dir) / "range_ownership_sweep_summary.txt")

    raw_report = load_json_if_exists(root / args.raw_output_report)
    smoothed_report = load_json_if_exists(root / args.smoothed_output_report)
    track_report = load_json_if_exists(root / args.track_2d_report) if bool(int(args.run_2d_tracker)) else {}
    court_track_report = load_json_if_exists(root / args.court_track_report) if args.fusion_mode == "range_ownership" and bool(int(args.run_court_map_tracker)) else {}
    cam1_report_path = raw_report.get("inputs", {}).get("cam1_detections", "")
    cam2_report_path = raw_report.get("inputs", {}).get("cam2_detections", "")

    print()
    print("Best fusion complete.")
    if cam1_report_path:
        print(f"Cam1 detections:\n  {cam1_report_path}")
    if cam2_report_path:
        print(f"Cam2 detections:\n  {cam2_report_path}")
    if track_report:
        print(f"2D tracks:\n  {args.cam1_track_2d}\n  {args.cam2_track_2d}")
        print(f"2D track report:\n  {args.track_2d_report}")
    if court_track_report:
        print(f"Court-map tracks:\n  {args.cam1_court_track}\n  {args.cam2_court_track}")
        print(f"Court-map track report:\n  {args.court_track_report}")
    print(f"Raw fusion:\n  {args.raw_output_jsonl}")
    print(f"Raw report:\n  {args.raw_output_report}")
    print(f"Smoothed fusion:\n  {args.smoothed_output_jsonl}")
    print(f"Smoothed report:\n  {args.smoothed_output_report}")
    if diagnosis_json:
        print(f"Diagnosis:\n  {diagnosis_json}\n  {args.diagnosis_output_txt}")
    if args.fusion_mode == "range_ownership" and bool(int(args.range_debug)):
        print(f"Range decision debug:\n  {args.range_decision_debug_jsonl}")
    if range_logic_json:
        print(f"Range logic diagnosis:\n  {range_logic_json}\n  {args.range_logic_diagnosis_output_txt}")
    if range_sweep_json:
        print(f"Range sweep:\n  {range_sweep_json}\n  {range_sweep_txt}")
    if smoothed_report:
        print(f"Step stats after smoothing:\n  {smoothed_report.get('step_stats_after')}")
        print(f"Visible step stats after smoothing:\n  {smoothed_report.get('visible_step_stats_after')}")
        print(f"Trusted display count:\n  {smoothed_report.get('trusted_display_count_after')}")
    if args.fusion_mode == "range_ownership" and raw_report:
        homography = raw_report.get("homography_disagreement", {})
        print(
            "Air recovery:\n"
            f"  air_frames={homography.get('air_or_parallax_frames')} "
            f"hidden={raw_report.get('air_parallax_hidden_count')} "
            f"stereo={raw_report.get('air_stereo_3d_used')} "
            f"video_interp={raw_report.get('air_video_trail_interpolated_count')} "
            f"mono_hold={raw_report.get('air_mono_hold_used')} "
            f"homography_misuse={raw_report.get('homography_air_misuse_count')}"
        )
        print(
            "Ground policy:\n"
            f"  policy={raw_report.get('ground_policy')} "
            f"owner_used={raw_report.get('owner_policy_used_count')} "
            f"closest_used={raw_report.get('closest_previous_used_count')} "
            f"best_used={raw_report.get('best_candidate_used_count')} "
            f"ownership_vs_closest_disagreements={raw_report.get('ownership_disagreed_with_closest_previous_count')}"
        )
        if raw_report.get("weighted_ground_policy"):
            print(f"Weighted ground policy:\n  {raw_report.get('weighted_ground_policy')}")
        if raw_report.get("air_recovery_weighted"):
            print(f"Weighted air recovery:\n  {raw_report.get('air_recovery_weighted')}")
    if smoothed_report.get("adaptive_smoothing"):
        print(f"Adaptive smoothing:\n  {smoothed_report.get('adaptive_smoothing')}")
    print("Use this in viewer:")
    viewer_output = DEFAULT_RANGE_VIEWER_OUTPUT if args.fusion_mode == "range_ownership" else DEFAULT_VIEWER_OUTPUT
    print(build_viewer_command(args.smoothed_output_jsonl, args.authoritative_viewer_hint, viewer_output))


if __name__ == "__main__":
    main()
