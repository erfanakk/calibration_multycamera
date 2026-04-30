"""Hyperparameter sweep for range ownership ball fusion.

The sweep is metrics-only: it runs range ownership fusion and smoothing for
bounded configs, then ranks coverage/stability tradeoffs. It does not render
video, run detection, or touch calibration.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_OUTPUT_DIR = "data/videos/ball_2d_map_fusion/range_ownership_sweeps"
DEFAULT_CAM1_TRACK = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam1.jsonl"
DEFAULT_CAM2_TRACK = "data/videos/ball_2d_map_fusion/ball_tracks_2d_cam2.jsonl"
RESULTS_JSON = "range_ownership_sweep_results.json"
SUMMARY_TXT = "range_ownership_sweep_summary.txt"


PARAM_VALUES: Dict[str, List[Any]] = {
    "ownership_split_m": [20.0, 21.0, 22.0, 22.5, 23.0, 24.0, 25.0],
    "ownership_overlap_m": [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
    "ownership_hysteresis_m": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
    "agreement_threshold_m": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
    "range_max_step_px": [70.0, 90.0, 110.0, 130.0, 150.0, 180.0],
    "allow_nonowner_temporal_fallback": [0, 1],
    "nonowner_max_step_px": [70.0, 90.0, 110.0, 130.0, 150.0],
    "allow_short_gap_track_as_final": [0],
    "short_gap_max_age": [1, 2, 3],
    "short_gap_max_step_px": [40.0, 60.0, 80.0],
    "smoother_preset": ["stable", "strict"],
    "max_gap_fill_frames": [10, 15, 20, 25],
    "max_display_gap_fill_frames": [6, 8, 12],
    "final_smooth_half": [5, 7, 9],
    "ground_policy": ["hybrid", "weighted"],
    "ownership_weight": [0.2, 0.35, 0.5],
    "continuity_weight": [0.25, 0.35, 0.5],
    "weighted_min_score": [0.25, 0.35, 0.45],
    "air_policy": ["hybrid", "hybrid_weighted"],
    "air_allow_mono_video_hold": [0, 1],
    "air_mono_hold_max_frames": [2, 3],
    "air_mono_hold_max_step_px": [50.0, 70.0],
    "adaptive_smoothing": [0, 1],
    "ground_final_smooth_half": [2, 3, 5],
    "max_ground_smoothing_displacement_px": [10.0, 15.0, 25.0],
}


PRIORITY_VALUES: Dict[str, List[Any]] = {
    "ownership_split_m": [22.5, 22.0, 23.0, 21.0, 24.0, 20.0, 25.0],
    "ownership_overlap_m": [3.0, 4.0, 2.0, 5.0, 6.0, 8.0, 10.0],
    "ownership_hysteresis_m": [1.0, 0.5, 0.0, 1.5, 2.0, 3.0, 4.0],
    "agreement_threshold_m": [1.5, 2.0, 1.0, 2.5, 3.0, 4.0],
    "range_max_step_px": [130.0, 110.0, 90.0, 150.0, 70.0, 180.0],
    "allow_nonowner_temporal_fallback": [1, 0],
    "nonowner_max_step_px": [130.0, 110.0, 90.0, 150.0, 70.0],
    "allow_short_gap_track_as_final": [0],
    "short_gap_max_age": [2, 1, 3],
    "short_gap_max_step_px": [60.0, 40.0, 80.0],
    "smoother_preset": ["stable", "strict"],
    "max_gap_fill_frames": [25, 20, 15, 10],
    "max_display_gap_fill_frames": [12, 8, 6],
    "final_smooth_half": [7, 5, 9],
    "ground_policy": ["weighted", "hybrid"],
    "ownership_weight": [0.35, 0.2, 0.5],
    "continuity_weight": [0.35, 0.5, 0.25],
    "weighted_min_score": [0.35, 0.25, 0.45],
    "air_policy": ["hybrid_weighted", "hybrid"],
    "air_allow_mono_video_hold": [1, 0],
    "air_mono_hold_max_frames": [3, 2],
    "air_mono_hold_max_step_px": [70.0, 50.0],
    "adaptive_smoothing": [1, 0],
    "ground_final_smooth_half": [3, 2, 5],
    "max_ground_smoothing_displacement_px": [15.0, 10.0, 25.0],
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def number(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def mean(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pos = (float(pct) / 100.0) * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    frac = pos - lo
    return float(clean[lo] * (1.0 - frac) + clean[hi] * frac)


def repo_path(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                row["frame_idx"] = int(row.get("frame_idx"))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            rows.append(row)
    rows.sort(key=lambda row: int(row["frame_idx"]))
    return rows


def parse_point(value: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def point_distance(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def ground_raw_to_smoothed_lag(raw_jsonl: Path, smooth_jsonl: Path) -> Dict[str, Optional[float]]:
    raw_by_frame = {int(row["frame_idx"]): row for row in load_jsonl(raw_jsonl)}
    smooth_by_frame = {int(row["frame_idx"]): row for row in load_jsonl(smooth_jsonl)}
    values: List[float] = []
    for frame_idx, raw in raw_by_frame.items():
        smooth = smooth_by_frame.get(frame_idx)
        if not smooth:
            continue
        mode = str(smooth.get("physical_mode") or raw.get("physical_mode") or raw.get("mode") or "")
        if mode != "ground":
            continue
        if not raw.get("trusted_for_display") or not smooth.get("trusted_for_display"):
            continue
        distance = point_distance(parse_point(raw.get("ball_court_px")), parse_point(smooth.get("ball_court_px")))
        if distance is not None:
            values.append(float(distance))
    return {"mean": mean(values), "p95": percentile(values, 95.0)}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_command(command: Sequence[str], root: Path, timeout_s: int) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(root),
            text=True,
            capture_output=True,
            check=False,
            timeout=int(timeout_s),
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": int(completed.returncode),
            "runtime_sec": float(time.perf_counter() - started),
            "stdout_tail": completed.stdout[-1500:],
            "stderr_tail": completed.stderr[-1500:],
            "command": " ".join(shlex.quote(part) for part in command),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": None,
            "runtime_sec": float(time.perf_counter() - started),
            "stdout_tail": (exc.stdout or "")[-1500:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-1500:] if isinstance(exc.stderr, str) else "",
            "command": " ".join(shlex.quote(part) for part in command),
            "error": f"timeout_after_{timeout_s}s",
        }


def base_config(args: argparse.Namespace) -> Dict[str, Any]:
    split = float(args.ownership_split_m) if args.ownership_split_m is not None else float(args.court_width_m) * 0.5
    return {
        "ownership_split_m": split,
        "ownership_overlap_m": 4.0,
        "ownership_hysteresis_m": 2.0,
        "agreement_threshold_m": 2.0,
        "range_max_step_px": 90.0,
        "allow_nonowner_temporal_fallback": 1,
        "nonowner_max_step_px": 90.0,
        "allow_short_gap_track_as_final": 0,
        "short_gap_max_age": 2,
        "short_gap_max_step_px": 60.0,
        "smoother_preset": "stable",
        "max_gap_fill_frames": 25,
        "max_display_gap_fill_frames": 12,
        "final_smooth_half": 7,
        "ground_policy": "weighted",
        "ownership_weight": 0.35,
        "continuity_weight": 0.35,
        "weighted_min_score": 0.35,
        "air_policy": "hybrid_weighted",
        "air_allow_mono_video_hold": 1,
        "air_mono_hold_max_frames": 3,
        "air_mono_hold_max_step_px": 70.0,
        "adaptive_smoothing": 1,
        "ground_final_smooth_half": 3,
        "max_ground_smoothing_displacement_px": 15.0,
    }


def normalized_config(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    out = dict(base_config(args))
    out.update(config)
    if int(out.get("allow_nonowner_temporal_fallback", 1)) == 0:
        out["nonowner_max_step_px"] = float(out.get("nonowner_max_step_px", out["range_max_step_px"]))
    if int(out.get("allow_short_gap_track_as_final", 0)) == 0:
        out["short_gap_max_age"] = int(out.get("short_gap_max_age", 2))
        out["short_gap_max_step_px"] = float(out.get("short_gap_max_step_px", 60.0))
    out["ownership_split_m"] = float(out["ownership_split_m"])
    out["ownership_overlap_m"] = float(out["ownership_overlap_m"])
    out["ownership_hysteresis_m"] = float(out["ownership_hysteresis_m"])
    out["agreement_threshold_m"] = float(out["agreement_threshold_m"])
    out["range_max_step_px"] = float(out["range_max_step_px"])
    out["allow_nonowner_temporal_fallback"] = int(out["allow_nonowner_temporal_fallback"])
    out["nonowner_max_step_px"] = float(out["nonowner_max_step_px"])
    out["allow_short_gap_track_as_final"] = int(out["allow_short_gap_track_as_final"])
    out["short_gap_max_age"] = int(out["short_gap_max_age"])
    out["short_gap_max_step_px"] = float(out["short_gap_max_step_px"])
    out["max_gap_fill_frames"] = int(out["max_gap_fill_frames"])
    out["max_display_gap_fill_frames"] = int(out["max_display_gap_fill_frames"])
    out["final_smooth_half"] = int(out["final_smooth_half"])
    out["smoother_preset"] = str(out["smoother_preset"])
    out["ground_policy"] = str(out["ground_policy"])
    out["ownership_weight"] = float(out["ownership_weight"])
    out["continuity_weight"] = float(out["continuity_weight"])
    out["weighted_min_score"] = float(out["weighted_min_score"])
    out["air_policy"] = str(out["air_policy"])
    out["air_allow_mono_video_hold"] = int(out["air_allow_mono_video_hold"])
    out["air_mono_hold_max_frames"] = int(out["air_mono_hold_max_frames"])
    out["air_mono_hold_max_step_px"] = float(out["air_mono_hold_max_step_px"])
    out["adaptive_smoothing"] = int(out["adaptive_smoothing"])
    out["ground_final_smooth_half"] = int(out["ground_final_smooth_half"])
    out["max_ground_smoothing_displacement_px"] = float(out["max_ground_smoothing_displacement_px"])
    return out


def config_key(config: Dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def unique_configs(configs: Iterable[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for config in configs:
        normalized = normalized_config(config, args)
        key = config_key(normalized)
        if key in seen:
            continue
        seen.add(key)
        out.append(normalized)
    return out


def risky_short_gap_values(args: argparse.Namespace) -> List[int]:
    return [0, 1] if bool(int(args.include_risky_short_gap)) else [0]


def priority_seed_configs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    base = base_config(args)
    prior_best = dict(base)
    prior_best.update(
        {
            "ownership_overlap_m": 3.0,
            "ownership_hysteresis_m": 1.0,
            "agreement_threshold_m": 1.5,
            "range_max_step_px": 130.0,
            "nonowner_max_step_px": 130.0,
            "ground_policy": "weighted",
            "air_policy": "hybrid_weighted",
            "air_allow_mono_video_hold": 1,
            "adaptive_smoothing": 1,
            "ground_final_smooth_half": 3,
        }
    )
    configs: List[Dict[str, Any]] = [base, prior_best]

    for key, values in PRIORITY_VALUES.items():
        if key == "allow_short_gap_track_as_final":
            values = risky_short_gap_values(args)
        for value in values:
            candidate = dict(prior_best if key in {"ownership_overlap_m", "ownership_hysteresis_m", "range_max_step_px"} else base)
            candidate[key] = value
            if key == "range_max_step_px" and "nonowner_max_step_px" not in candidate:
                candidate["nonowner_max_step_px"] = value
            configs.append(candidate)

    for split, overlap, hysteresis, max_step in itertools.product(
        PRIORITY_VALUES["ownership_split_m"][:5],
        PRIORITY_VALUES["ownership_overlap_m"][:5],
        PRIORITY_VALUES["ownership_hysteresis_m"][:5],
        PRIORITY_VALUES["range_max_step_px"][:4],
    ):
        candidate = dict(prior_best)
        candidate.update(
            {
                "ownership_split_m": split,
                "ownership_overlap_m": overlap,
                "ownership_hysteresis_m": hysteresis,
                "range_max_step_px": max_step,
                "nonowner_max_step_px": max_step,
            }
        )
        configs.append(candidate)

    return unique_configs(configs, args)


def grid_configs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    configs = priority_seed_configs(args)
    values = dict(PRIORITY_VALUES)
    values["allow_short_gap_track_as_final"] = risky_short_gap_values(args)
    for combo in itertools.product(
        values["ownership_split_m"],
        values["ownership_overlap_m"],
        values["ownership_hysteresis_m"],
        values["agreement_threshold_m"],
        values["range_max_step_px"],
        values["allow_nonowner_temporal_fallback"],
        values["nonowner_max_step_px"],
        values["allow_short_gap_track_as_final"],
        values["short_gap_max_age"],
        values["short_gap_max_step_px"],
        values["smoother_preset"],
        values["max_gap_fill_frames"],
        values["max_display_gap_fill_frames"],
        values["final_smooth_half"],
    ):
        (
            split,
            overlap,
            hysteresis,
            agreement,
            max_step,
            fallback,
            nonowner_step,
            short_gap_final,
            short_gap_age,
            short_gap_step,
            preset,
            gap_fill,
            display_gap,
            smooth_half,
        ) = combo
        configs.append(
            {
                "ownership_split_m": split,
                "ownership_overlap_m": overlap,
                "ownership_hysteresis_m": hysteresis,
                "agreement_threshold_m": agreement,
                "range_max_step_px": max_step,
                "allow_nonowner_temporal_fallback": fallback,
                "nonowner_max_step_px": nonowner_step,
                "allow_short_gap_track_as_final": short_gap_final,
                "short_gap_max_age": short_gap_age,
                "short_gap_max_step_px": short_gap_step,
                "smoother_preset": preset,
                "max_gap_fill_frames": gap_fill,
                "max_display_gap_fill_frames": display_gap,
                "final_smooth_half": smooth_half,
            }
        )
    return unique_configs(configs, args)


def random_configs(args: argparse.Namespace, count: int) -> List[Dict[str, Any]]:
    rng = random.Random(int(args.seed))
    configs = priority_seed_configs(args)[: min(4, count)]
    values = dict(PARAM_VALUES)
    values["allow_short_gap_track_as_final"] = risky_short_gap_values(args)
    while len(configs) < count:
        max_step = rng.choice(values["range_max_step_px"])
        fallback = rng.choice(values["allow_nonowner_temporal_fallback"])
        configs.append(
            {
                "ownership_split_m": rng.choice(values["ownership_split_m"]),
                "ownership_overlap_m": rng.choice(values["ownership_overlap_m"]),
                "ownership_hysteresis_m": rng.choice(values["ownership_hysteresis_m"]),
                "agreement_threshold_m": rng.choice(values["agreement_threshold_m"]),
                "range_max_step_px": max_step,
                "allow_nonowner_temporal_fallback": fallback,
                "nonowner_max_step_px": rng.choice(values["nonowner_max_step_px"]) if fallback else max_step,
                "allow_short_gap_track_as_final": rng.choice(values["allow_short_gap_track_as_final"]),
                "short_gap_max_age": rng.choice(values["short_gap_max_age"]),
                "short_gap_max_step_px": rng.choice(values["short_gap_max_step_px"]),
                "smoother_preset": rng.choice(values["smoother_preset"]),
                "max_gap_fill_frames": rng.choice(values["max_gap_fill_frames"]),
                "max_display_gap_fill_frames": rng.choice(values["max_display_gap_fill_frames"]),
                "final_smooth_half": rng.choice(values["final_smooth_half"]),
                "ground_policy": rng.choice(values["ground_policy"]),
                "ownership_weight": rng.choice(values["ownership_weight"]),
                "continuity_weight": rng.choice(values["continuity_weight"]),
                "weighted_min_score": rng.choice(values["weighted_min_score"]),
                "air_policy": rng.choice(values["air_policy"]),
                "air_allow_mono_video_hold": rng.choice(values["air_allow_mono_video_hold"]),
                "air_mono_hold_max_frames": rng.choice(values["air_mono_hold_max_frames"]),
                "air_mono_hold_max_step_px": rng.choice(values["air_mono_hold_max_step_px"]),
                "adaptive_smoothing": rng.choice(values["adaptive_smoothing"]),
                "ground_final_smooth_half": rng.choice(values["ground_final_smooth_half"]),
                "max_ground_smoothing_displacement_px": rng.choice(values["max_ground_smoothing_displacement_px"]),
            }
        )
    return unique_configs(configs, args)[:count]


def neighbor_values(key: str, current: Any, args: argparse.Namespace) -> List[Any]:
    values = list(PARAM_VALUES[key])
    if key == "allow_short_gap_track_as_final":
        values = risky_short_gap_values(args)
    if current not in values:
        values.append(current)
        values = sorted(values) if not isinstance(current, str) else values
    idx = values.index(current)
    selected = [current]
    if idx > 0:
        selected.append(values[idx - 1])
    if idx + 1 < len(values):
        selected.append(values[idx + 1])
    return selected


def refine_configs(top_results: Sequence[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = []
    refine_keys = [
        "ownership_split_m",
        "ownership_overlap_m",
        "ownership_hysteresis_m",
        "agreement_threshold_m",
        "range_max_step_px",
        "allow_nonowner_temporal_fallback",
        "nonowner_max_step_px",
        "smoother_preset",
        "max_gap_fill_frames",
        "max_display_gap_fill_frames",
        "final_smooth_half",
        "ground_policy",
        "ownership_weight",
        "continuity_weight",
        "weighted_min_score",
        "air_policy",
        "air_allow_mono_video_hold",
        "air_mono_hold_max_frames",
        "air_mono_hold_max_step_px",
        "adaptive_smoothing",
        "ground_final_smooth_half",
        "max_ground_smoothing_displacement_px",
    ]
    if bool(int(args.include_risky_short_gap)):
        refine_keys.extend(["allow_short_gap_track_as_final", "short_gap_max_age", "short_gap_max_step_px"])

    for result in top_results:
        base = normalized_config(result.get("config", {}), args)
        configs.append(base)
        for key in refine_keys:
            for value in neighbor_values(key, base[key], args):
                candidate = dict(base)
                candidate[key] = value
                if key == "range_max_step_px" and base["nonowner_max_step_px"] == base["range_max_step_px"]:
                    candidate["nonowner_max_step_px"] = value
                configs.append(candidate)
        for split in neighbor_values("ownership_split_m", base["ownership_split_m"], args):
            for overlap in neighbor_values("ownership_overlap_m", base["ownership_overlap_m"], args):
                for hysteresis in neighbor_values("ownership_hysteresis_m", base["ownership_hysteresis_m"], args):
                    candidate = dict(base)
                    candidate.update(
                        {
                            "ownership_split_m": split,
                            "ownership_overlap_m": overlap,
                            "ownership_hysteresis_m": hysteresis,
                        }
                    )
                    configs.append(candidate)
    return unique_configs(configs, args)


def scores(raw: Dict[str, Any], smoothed: Dict[str, Any]) -> Dict[str, Any]:
    visible = int(smoothed.get("visible", 0))
    air_visible = int(raw.get("air_visible", 0))
    air_hidden = int(raw.get("air_hidden", 0))
    gt80 = int(smoothed.get("gt80", 0))
    gt120 = int(smoothed.get("gt120", 0))
    p95 = number(smoothed.get("p95_step_px"), 999.0)
    max_step = number(smoothed.get("max_step_px"), 999.0)
    mean_ground_lag = number(smoothed.get("mean_ground_smoothing_displacement_px"), 0.0)
    owner_switch_count = int(raw.get("owner_switch_count", 0))
    candidate_step_rejected = int(raw.get("candidate_step_rejected", 0))
    primary = (
        visible
        + 2 * air_visible
        - 1500 * gt80
        - 3000 * gt120
        - 10 * max(0.0, p95 - 30.0)
        - 5 * mean_ground_lag
        - 3 * air_hidden
        - int(smoothed.get("hidden", 0))
    )
    visual_coverage = primary
    conservative = (
        visible
        - 3000 * gt80
        - 6000 * gt120
        - 50 * max(0.0, p95 - 20.0)
        - 30 * max(0.0, max_step - 50.0)
        - 2 * owner_switch_count
        - candidate_step_rejected
    )
    coverage = visible + 2 * air_visible - 1000 * gt80 - 2500 * gt120 - 10 * max(0.0, p95 - 30.0) - 2 * air_hidden
    ground_not_over_smoothed = (
        visible
        - 1000 * gt80
        - 2000 * gt120
        - 15 * mean_ground_lag
        - 10 * max(0.0, p95 - 25.0)
    )
    air_recovery = air_visible * 3 + visible - 1200 * gt80 - 2400 * gt120 - 4 * air_hidden
    return {
        "primary": float(primary),
        "visual_coverage": float(visual_coverage),
        "conservative": float(conservative),
        "coverage": float(coverage),
        "ground_not_over_smoothed": float(ground_not_over_smoothed),
        "air_recovery": float(air_recovery),
    }


def passes_constraints(result: Dict[str, Any], args: argparse.Namespace) -> bool:
    if result.get("status") != "ok":
        return False
    smoothed = result.get("smoothed", {})
    if bool(int(args.require_gt80_zero)) and int(smoothed.get("gt80", 0)) > 0:
        return False
    if int(smoothed.get("visible", 0)) < int(args.min_visible):
        return False
    if number(smoothed.get("p95_step_px"), 999.0) > float(args.max_p95_step_px):
        return False
    if number(smoothed.get("max_step_px"), 999.0) > float(args.max_max_step_px):
        return False
    return True


def rank_results(results: Sequence[Dict[str, Any]], score_name: str, args: argparse.Namespace) -> List[Dict[str, Any]]:
    def key(result: Dict[str, Any]) -> Tuple[int, float]:
        return (1 if passes_constraints(result, args) else 0, float(result.get("scores", {}).get(score_name, -999999.0)))

    return sorted((r for r in results if r.get("status") == "ok"), key=key, reverse=True)


def run_one(run_id: int, config: Dict[str, Any], args: argparse.Namespace, root: Path, output_dir: Path) -> Dict[str, Any]:
    started = time.perf_counter()
    cfg = normalized_config(config, args)
    run_dir = output_dir / f"run_{run_id:03d}" if bool(int(args.keep_run_files)) else output_dir / "_scratch"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = run_dir / "ball_range_ownership_fused.jsonl"
    raw_report = run_dir / "ball_range_ownership_fused_report.json"
    smooth_jsonl = run_dir / "ball_range_ownership_smoothed.jsonl"
    smooth_report = run_dir / "ball_range_ownership_smoothed_report.json"
    diag_json = run_dir / "range_ownership_jitter_diagnosis_report.json"
    diag_txt = run_dir / "range_ownership_jitter_diagnosis_summary.txt"

    fusion_cmd = [
        sys.executable,
        "3_3dBallTracking/ball_range_ownership_fusion.py",
        "--output-jsonl",
        str(raw_jsonl),
        "--output-report",
        str(raw_report),
        "--cam1-track-2d",
        args.cam1_track_2d,
        "--cam2-track-2d",
        args.cam2_track_2d,
        "--use-2d-track",
        "1",
        "--cam1-side",
        args.cam1_side,
        "--cam2-side",
        args.cam2_side,
        "--ownership-split-m",
        str(cfg["ownership_split_m"]),
        "--ownership-overlap-m",
        str(cfg["ownership_overlap_m"]),
        "--ownership-hysteresis-m",
        str(cfg["ownership_hysteresis_m"]),
        "--agreement-threshold-m",
        str(cfg["agreement_threshold_m"]),
        "--max-step-px",
        str(cfg["range_max_step_px"]),
        "--max-gap-frames",
        str(args.max_gap_frames),
        "--allow-nonowner-temporal-fallback",
        str(cfg["allow_nonowner_temporal_fallback"]),
        "--nonowner-max-step-px",
        str(cfg["nonowner_max_step_px"]),
        "--court-width-m",
        str(args.court_width_m),
        "--court-height-m",
        str(args.court_height_m),
        "--allow-short-gap-track-as-candidate",
        "1",
        "--allow-short-gap-track-as-final",
        str(cfg["allow_short_gap_track_as_final"]),
        "--short-gap-max-age",
        str(cfg["short_gap_max_age"]),
        "--short-gap-max-step-px",
        str(cfg["short_gap_max_step_px"]),
        "--ground-policy",
        str(cfg["ground_policy"]),
        "--ownership-weight",
        str(cfg["ownership_weight"]),
        "--continuity-weight",
        str(cfg["continuity_weight"]),
        "--weighted-min-score",
        str(cfg["weighted_min_score"]),
        "--air-policy",
        str(cfg["air_policy"]),
        "--air-allow-mono-video-hold",
        str(cfg["air_allow_mono_video_hold"]),
        "--air-mono-hold-max-frames",
        str(cfg["air_mono_hold_max_frames"]),
        "--air-mono-hold-max-step-px",
        str(cfg["air_mono_hold_max_step_px"]),
        "--air-stereo-max-reproj-px",
        "10.0",
        "--air-max-step-px",
        "140.0",
    ]

    smooth_cmd = [
        sys.executable,
        "3_3dBallTracking/smoothBallMotionFusion.py",
        "--input-jsonl",
        str(raw_jsonl),
        "--output-jsonl",
        str(smooth_jsonl),
        "--output-report",
        str(smooth_report),
        "--preset",
        str(cfg["smoother_preset"]),
        "--max-gap-fill-frames",
        str(cfg["max_gap_fill_frames"]),
        "--max-display-gap-fill-frames",
        str(cfg["max_display_gap_fill_frames"]),
        "--final-smooth-half",
        str(cfg["final_smooth_half"]),
        "--adaptive-smoothing",
        str(cfg["adaptive_smoothing"]),
        "--ground-final-smooth-half",
        str(cfg["ground_final_smooth_half"]),
        "--max-ground-smoothing-displacement-px",
        str(cfg["max_ground_smoothing_displacement_px"]),
    ]

    commands = []
    for command in (fusion_cmd, smooth_cmd):
        outcome = run_command(command, root, args.command_timeout_s)
        commands.append(outcome)
        if not outcome["ok"]:
            return {
                "run_id": int(run_id),
                "config": cfg,
                "raw": {},
                "smoothed": {},
                "scores": {"primary": -999999.0, "visual_coverage": -999999.0, "conservative": -999999.0, "coverage": -999999.0, "ground_not_over_smoothed": -999999.0, "air_recovery": -999999.0},
                "status": "failed",
                "runtime_sec": float(time.perf_counter() - started),
                "failure": outcome.get("error") or outcome.get("stderr_tail") or "subprocess_failed",
                "commands": commands,
            }

    if bool(int(args.run_diagnosis_per_run)):
        diag_cmd = [
            sys.executable,
            "3_3dBallTracking/diagnoseHybridBallMotionFusion.py",
            "--jsonl",
            str(smooth_jsonl),
            "--report",
            str(smooth_report),
            "--output-json",
            str(diag_json),
            "--output-txt",
            str(diag_txt),
        ]
        outcome = run_command(diag_cmd, root, args.command_timeout_s)
        commands.append(outcome)
        if not outcome["ok"]:
            return {
                "run_id": int(run_id),
                "config": cfg,
                "raw": {},
                "smoothed": {},
                "scores": {"primary": -999999.0, "visual_coverage": -999999.0, "conservative": -999999.0, "coverage": -999999.0, "ground_not_over_smoothed": -999999.0, "air_recovery": -999999.0},
                "status": "failed",
                "runtime_sec": float(time.perf_counter() - started),
                "failure": outcome.get("error") or outcome.get("stderr_tail") or "diagnosis_failed",
                "commands": commands,
            }

    raw_report_blob = load_json(raw_report)
    smooth_report_blob = load_json(smooth_report)
    ground_lag = ground_raw_to_smoothed_lag(raw_jsonl, smooth_jsonl)
    raw_steps = raw_report_blob.get("step_stats_px", {})
    smooth_steps = smooth_report_blob.get("visible_step_stats_after") or smooth_report_blob.get("step_stats_after") or {}
    visible = int(smooth_report_blob.get("trusted_display_count_after") or raw_report_blob.get("trusted_display_count") or 0)
    frames = int(smooth_report_blob.get("frames") or raw_report_blob.get("debug_summary", {}).get("visible_count", 0) + raw_report_blob.get("debug_summary", {}).get("hidden_count", 0) or 1250)
    raw = {
        "visible": int(raw_report_blob.get("trusted_display_count") or 0),
        "hidden": int(raw_report_blob.get("hidden_count") or 0),
        "max_step_px": number(raw_steps.get("max_px")),
        "gt50": int(raw_steps.get("gt_50") or 0),
        "gt80": int(raw_steps.get("gt_80") or 0),
        "gt120": int(raw_steps.get("gt_120") or 0),
        "owner_counts": raw_report_blob.get("owner_counts", {}),
        "hidden_reason_counts": raw_report_blob.get("debug_summary", {}).get("hidden_reason_counts", {}),
        "owner_switch_count": int(raw_report_blob.get("debug_summary", {}).get("owner_switch_count") or 0),
        "candidate_step_rejected": int(raw_report_blob.get("step_gate", {}).get("candidate_step_rejected") or raw_report_blob.get("candidate_step_rejected") or 0),
        "overlap_blend_used": int(raw_report_blob.get("overlap_blend_used") or 0),
        "nonowner_fallback_used": int(raw_report_blob.get("nonowner_fallback_used") or 0),
        "short_gap_final_used": int(raw_report_blob.get("short_gap_final_used") or 0),
        "air_visible": int(
            raw_report_blob.get("air_stereo_3d_used", 0)
            + raw_report_blob.get("air_video_trail_interpolated_count", 0)
            + raw_report_blob.get("air_mono_hold_used", 0)
        ),
        "air_hidden": int(raw_report_blob.get("air_parallax_hidden_count") or 0),
        "weighted_ground_policy": raw_report_blob.get("weighted_ground_policy", {}),
        "air_recovery_weighted": raw_report_blob.get("air_recovery_weighted", {}),
    }
    smoothed = {
        "visible": int(visible),
        "hidden": int(max(0, frames - visible)),
        "median_step_px": number(smooth_steps.get("median_px")),
        "p90_step_px": number(smooth_steps.get("p90_px")),
        "p95_step_px": number(smooth_steps.get("p95_px")),
        "max_step_px": number(smooth_steps.get("max_px")),
        "gt50": int(smooth_steps.get("gt_50") or 0),
        "gt80": int(smooth_steps.get("gt_80") or 0),
        "gt120": int(smooth_steps.get("gt_120") or 0),
        "gap_filled": int(smooth_report_blob.get("gap_filled_frames") or 0),
        "long_gap_hidden": int(smooth_report_blob.get("hidden_long_gap_count") or smooth_report_blob.get("long_gap_hidden_frames") or 0),
        "mean_ground_smoothing_displacement_px": number(
            ground_lag.get("mean"),
            number(smooth_report_blob.get("adaptive_smoothing", {}).get("mean_ground_displacement_px"), 0.0),
        ),
        "p95_ground_smoothing_displacement_px": number(
            ground_lag.get("p95"),
            number(smooth_report_blob.get("adaptive_smoothing", {}).get("p95_ground_displacement_px"), 0.0),
        ),
        "adaptive_smoothing": smooth_report_blob.get("adaptive_smoothing", {}),
    }
    return {
        "run_id": int(run_id),
        "config": cfg,
        "raw": raw,
        "smoothed": smoothed,
        "scores": scores(raw, smoothed),
        "status": "ok",
        "runtime_sec": float(time.perf_counter() - started),
        "failure": "",
        "paths": {
            "raw_jsonl": str(raw_jsonl),
            "raw_report": str(raw_report),
            "smoothed_jsonl": str(smooth_jsonl),
            "smoothed_report": str(smooth_report),
            "diagnosis_json": str(diag_json) if bool(int(args.run_diagnosis_per_run)) else "",
            "diagnosis_txt": str(diag_txt) if bool(int(args.run_diagnosis_per_run)) else "",
        },
        "commands": commands,
    }


def slim_result(result: Dict[str, Any], rank: int, score_name: str) -> Dict[str, Any]:
    return {
        "rank": int(rank),
        "run_id": result.get("run_id"),
        "score_name": score_name,
        "score": result.get("scores", {}).get(score_name),
        "config": result.get("config", {}),
        "raw": result.get("raw", {}),
        "smoothed": result.get("smoothed", {}),
        "scores": result.get("scores", {}),
        "runtime_sec": result.get("runtime_sec"),
    }


def sensitivity(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in results if r.get("status") == "ok"]
    out: Dict[str, Any] = {}
    if not ok:
        return out
    for param in base_config(argparse.Namespace(ownership_split_m=None, court_width_m=45.0)).keys():
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for result in ok:
            value = result.get("config", {}).get(param)
            grouped[str(value)].append(result)
        values_out: Dict[str, Any] = {}
        best_value = None
        best_score = -float("inf")
        for value, items in grouped.items():
            visible_values = [float(item.get("smoothed", {}).get("visible", 0)) for item in items]
            hidden_values = [float(item.get("smoothed", {}).get("hidden", 0)) for item in items]
            p95_values = [number(item.get("smoothed", {}).get("p95_step_px"), 999.0) for item in items]
            max_values = [number(item.get("smoothed", {}).get("max_step_px"), 999.0) for item in items]
            primary_values = [number(item.get("scores", {}).get("primary"), -999999.0) for item in items]
            avg_primary = mean(primary_values)
            if avg_primary is not None and avg_primary > best_score:
                best_score = avg_primary
                best_value = value
            values_out[value] = {
                "runs": int(len(items)),
                "mean_visible": mean(visible_values),
                "mean_hidden": mean(hidden_values),
                "mean_p95_step_px": mean(p95_values),
                "mean_max_step_px": mean(max_values),
                "mean_primary_score": avg_primary,
                "best_visible": int(max(visible_values)) if visible_values else None,
                "best_primary_score": max(primary_values) if primary_values else None,
            }
        out[param] = {
            "values": values_out,
            "best_value_by_mean_primary_score": best_value,
        }
    return out


def recommended_command(config: Dict[str, Any]) -> str:
    if not config:
        return ""
    return (
        "python 3_3dBallTracking/runBestBallFusion.py `\n"
        "  --fusion-mode range_ownership `\n"
        f"  --ownership-split-m {config['ownership_split_m']} `\n"
        f"  --ownership-overlap-m {config['ownership_overlap_m']} `\n"
        f"  --ownership-hysteresis-m {config['ownership_hysteresis_m']} `\n"
        f"  --agreement-threshold-m {config['agreement_threshold_m']} `\n"
        f"  --range-max-step-px {config['range_max_step_px']} `\n"
        f"  --allow-nonowner-temporal-fallback {config['allow_nonowner_temporal_fallback']} `\n"
        f"  --nonowner-max-step-px {config['nonowner_max_step_px']} `\n"
        f"  --allow-short-gap-track-as-final {config['allow_short_gap_track_as_final']} `\n"
        f"  --short-gap-max-age {config['short_gap_max_age']} `\n"
        f"  --short-gap-max-step-px {config['short_gap_max_step_px']} `\n"
        f"  --ground-policy {config['ground_policy']} `\n"
        f"  --ownership-weight {config['ownership_weight']} `\n"
        f"  --continuity-weight {config['continuity_weight']} `\n"
        f"  --weighted-min-score {config['weighted_min_score']} `\n"
        f"  --air-policy {config['air_policy']} `\n"
        f"  --air-allow-mono-video-hold {config['air_allow_mono_video_hold']} `\n"
        f"  --air-mono-hold-max-frames {config['air_mono_hold_max_frames']} `\n"
        f"  --air-mono-hold-max-step-px {config['air_mono_hold_max_step_px']} `\n"
        f"  --preset {config['smoother_preset']} `\n"
        f"  --max-gap-fill-frames {config['max_gap_fill_frames']} `\n"
        f"  --max-display-gap-fill-frames {config['max_display_gap_fill_frames']} `\n"
        f"  --final-smooth-half {config['final_smooth_half']} `\n"
        f"  --adaptive-smoothing {config['adaptive_smoothing']} `\n"
        f"  --ground-final-smooth-half {config['ground_final_smooth_half']} `\n"
        f"  --max-ground-smoothing-displacement-px {config['max_ground_smoothing_displacement_px']} `\n"
        "  --range-debug 1 `\n"
        "  --range-run-logic-diagnosis 1 `\n"
        "  --run-diagnosis 1"
    )


def build_payload(results: Sequence[Dict[str, Any]], args: argparse.Namespace, runtime_sec: float) -> Dict[str, Any]:
    primary = rank_results(results, "primary", args)
    conservative = rank_results(results, "conservative", args)
    coverage = rank_results(results, "coverage", args)
    ground_not_over_smoothed = rank_results(results, "ground_not_over_smoothed", args)
    air_recovery = rank_results(results, "air_recovery", args)
    best_safe = primary[0] if primary and passes_constraints(primary[0], args) else None
    best_coverage = coverage[0] if coverage else None
    best_command_config = (best_safe or best_coverage or {}).get("config", {})
    payload = {
        "search_mode": str(args.search_mode),
        "seed": int(args.seed),
        "runs_attempted": int(len(results)),
        "runs_completed": int(sum(1 for r in results if r.get("status") == "ok")),
        "runtime_sec": float(runtime_sec),
        "constraints": {
            "min_visible": int(args.min_visible),
            "require_gt80_zero": bool(int(args.require_gt80_zero)),
            "max_p95_step_px": float(args.max_p95_step_px),
            "max_max_step_px": float(args.max_max_step_px),
        },
        "score_formulas": {
            "primary": "visible + 2*air_visible - 1500*gt80 - 3000*gt120 - 10*max(0,p95-30) - 5*mean_ground_lag - 3*air_hidden - hidden",
            "conservative": "visible - 3000*gt80 - 6000*gt120 - 50*max(0,p95-20) - 30*max(0,max_step-50)",
            "coverage": "visible + 2*air_visible - 1000*gt80 - 2500*gt120 - 10*max(0,p95-30) - 2*air_hidden",
            "ground_not_over_smoothed": "visible - 1000*gt80 - 2000*gt120 - 15*mean_ground_lag - 10*max(0,p95-25)",
            "air_recovery": "3*air_visible + visible - 1200*gt80 - 2400*gt120 - 4*air_hidden",
        },
        "top_primary_configs": [slim_result(r, i + 1, "primary") for i, r in enumerate(primary[:10])],
        "top_conservative_configs": [slim_result(r, i + 1, "conservative") for i, r in enumerate(conservative[:10])],
        "top_coverage_configs": [slim_result(r, i + 1, "coverage") for i, r in enumerate(coverage[:10])],
        "top_ground_not_over_smoothed_configs": [slim_result(r, i + 1, "ground_not_over_smoothed") for i, r in enumerate(ground_not_over_smoothed[:10])],
        "top_air_recovery_configs": [slim_result(r, i + 1, "air_recovery") for i, r in enumerate(air_recovery[:10])],
        "top_configs": [slim_result(r, i + 1, "primary") for i, r in enumerate(primary[:10])],
        "parameter_sensitivity": sensitivity(results),
        "best_safe_config": slim_result(best_safe, 1, "primary") if best_safe is not None else None,
        "best_coverage_config": slim_result(best_coverage, 1, "coverage") if best_coverage is not None else None,
        "recommended_next_command": recommended_command(best_command_config),
        "results": list(results),
    }
    return payload


def write_summary(path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "Range Ownership Hyperparameter Sweep",
        "",
        f"Search mode: {payload.get('search_mode')} seed={payload.get('seed')}",
        f"Runs attempted: {payload.get('runs_attempted')} completed: {payload.get('runs_completed')} runtime={payload.get('runtime_sec'):.2f}s",
        "",
    ]
    for title, key in (
        ("Top 10 Primary Configs", "top_primary_configs"),
        ("Top 10 Conservative Configs", "top_conservative_configs"),
        ("Top 10 Coverage Configs", "top_coverage_configs"),
        ("Top 10 Ground Not Over-Smoothed Configs", "top_ground_not_over_smoothed_configs"),
        ("Top 10 Air Recovery Configs", "top_air_recovery_configs"),
    ):
        lines.append(title + ":")
        for item in payload.get(key, []):
            cfg = item.get("config", {})
            smoothed = item.get("smoothed", {})
            raw = item.get("raw", {})
            lines.append(
                "  "
                f"#{item.get('rank')} score={item.get('score'):.2f} visible={smoothed.get('visible')} "
                f"hidden={smoothed.get('hidden')} p95={smoothed.get('p95_step_px')} max={smoothed.get('max_step_px')} "
                f">80={smoothed.get('gt80')} split={cfg.get('ownership_split_m')} overlap={cfg.get('ownership_overlap_m')} "
                f"hyst={cfg.get('ownership_hysteresis_m')} agree={cfg.get('agreement_threshold_m')} "
                f"max_step={cfg.get('range_max_step_px')} nonowner={cfg.get('allow_nonowner_temporal_fallback')}/"
                f"{cfg.get('nonowner_max_step_px')} switches={raw.get('owner_switch_count')} "
                f"air_visible={raw.get('air_visible')} air_hidden={raw.get('air_hidden')} "
                f"ground_policy={cfg.get('ground_policy')} air_policy={cfg.get('air_policy')} "
                f"adaptive={cfg.get('adaptive_smoothing')} ground_lag={smoothed.get('mean_ground_smoothing_displacement_px')} "
                f"step_reject={raw.get('candidate_step_rejected')} fallback_used={raw.get('nonowner_fallback_used')}"
            )
        lines.append("")

    lines.append("Parameter Sensitivity:")
    for param, blob in payload.get("parameter_sensitivity", {}).items():
        lines.append(f"  {param}: best_by_mean_primary={blob.get('best_value_by_mean_primary_score')}")
        values = blob.get("values", {})
        for value, stats in sorted(values.items(), key=lambda kv: str(kv[0])):
            lines.append(
                f"    {value}: runs={stats.get('runs')} avg_visible={stats.get('mean_visible')} "
                f"avg_p95={stats.get('mean_p95_step_px')} avg_max={stats.get('mean_max_step_px')} "
                f"avg_primary={stats.get('mean_primary_score')}"
            )
    lines.extend(["", "Recommended next command:", payload.get("recommended_next_command") or ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_configs(
    configs: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    root: Path,
    output_dir: Path,
    results: List[Dict[str, Any]],
    seen: set[str],
) -> None:
    for config in configs:
        if len(results) >= int(args.max_runs):
            return
        normalized = normalized_config(config, args)
        key = config_key(normalized)
        if key in seen:
            continue
        seen.add(key)
        result = run_one(len(results), normalized, args, root, output_dir)
        result["passes_constraints"] = passes_constraints(result, args)
        results.append(result)
        smoothed = result.get("smoothed", {})
        print(
            f"[RANGE-SWEEP] run {len(results)}/{args.max_runs} status={result.get('status')} "
            f"visible={smoothed.get('visible')} p95={smoothed.get('p95_step_px')} "
            f"max={smoothed.get('max_step_px')} gt80={smoothed.get('gt80')} "
            f"primary={result.get('scores', {}).get('primary')}",
            flush=True,
        )
        if result.get("status") != "ok" and bool(int(args.fail_fast)):
            return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep range ownership fusion parameters.")
    parser.add_argument("--search-mode", choices=["grid", "coarse_to_fine", "random"], default="coarse_to_fine")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-runs", type=int, default=80)
    parser.add_argument("--top-k-refine", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--keep-run-files", type=int, default=0)
    parser.add_argument("--fail-fast", type=int, default=0)
    parser.add_argument("--min-visible", type=int, default=650)
    parser.add_argument("--require-gt80-zero", type=int, default=1)
    parser.add_argument("--max-p95-step-px", type=float, default=25.0)
    parser.add_argument("--max-max-step-px", type=float, default=80.0)
    parser.add_argument("--include-risky-short-gap", type=int, default=0)
    parser.add_argument("--run-diagnosis-per-run", type=int, default=0)
    parser.add_argument("--command-timeout-s", type=int, default=30)
    parser.add_argument("--cam1-track-2d", default=DEFAULT_CAM1_TRACK)
    parser.add_argument("--cam2-track-2d", default=DEFAULT_CAM2_TRACK)
    parser.add_argument("--cam1-side", choices=["left", "right"], default="right")
    parser.add_argument("--cam2-side", choices=["left", "right"], default="left")
    parser.add_argument("--ownership-split-m", type=float, default=None)
    parser.add_argument("--court-width-m", type=float, default=45.0)
    parser.add_argument("--court-height-m", type=float, default=25.5)
    parser.add_argument("--max-gap-frames", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = repo_root()
    output_dir = repo_path(args.output_dir, root)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()

    if args.search_mode == "grid":
        run_configs(grid_configs(args), args, root, output_dir, results, seen)
    elif args.search_mode == "random":
        run_configs(random_configs(args, int(args.max_runs)), args, root, output_dir, results, seen)
    else:
        coarse_budget = min(int(args.max_runs), max(12, int(math.ceil(float(args.max_runs) * 0.6))))
        run_configs(priority_seed_configs(args)[:coarse_budget], args, root, output_dir, results, seen)
        ranked = rank_results(results, "primary", args)
        refine_source = ranked[: int(args.top_k_refine)]
        if refine_source and len(results) < int(args.max_runs):
            run_configs(refine_configs(refine_source, args), args, root, output_dir, results, seen)
        if len(results) < int(args.max_runs):
            run_configs(random_configs(args, int(args.max_runs) - len(results) + 8), args, root, output_dir, results, seen)

    runtime = time.perf_counter() - started
    payload = build_payload(results, args, runtime)
    write_json(output_dir / RESULTS_JSON, payload)
    write_summary(output_dir / SUMMARY_TXT, payload)
    print(f"[RANGE-SWEEP] wrote {output_dir / RESULTS_JSON}")
    print(f"[RANGE-SWEEP] wrote {output_dir / SUMMARY_TXT}")


if __name__ == "__main__":
    main()
