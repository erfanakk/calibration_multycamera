from __future__ import annotations

import importlib.util
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FUSION_DIR = ROOT / 'data' / 'videos' / 'ball_2d_map_fusion'
OUT_JSON = FUSION_DIR / 'fusion_diagnosis_report.json'
OUT_TXT = FUSION_DIR / 'fusion_diagnosis_summary.txt'
FUSION_JSONL = FUSION_DIR / 'ball_2d_map_fused.jsonl'
FUSION_REPORT = FUSION_DIR / 'ball_2d_map_fused_report.json'
ANNOT_REPORT = FUSION_DIR / 'ball_2d_map_fusion_annotated_report.json'
VIEWER_FILE = ROOT / '3_3dBallTracking' / 'viewBall2D3DVideo.py'
FUSION_FILE = ROOT / '3_3dBallTracking' / 'ball_2d_fusion_map.py'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

fusion = load_module(FUSION_FILE, 'diag_fusion')
viewer = load_module(VIEWER_FILE, 'diag_viewer')


def finite_point(v):
    p = fusion.parse_point_2d(v)
    if p is None:
        return None
    if not np.all(np.isfinite(np.asarray(p, dtype=float))):
        return None
    return (float(p[0]), float(p[1]))


def load_json(path):
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {}


def load_rows(path):
    rows = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def longest_run(frames, predicate):
    best = {'start': None, 'end': None, 'length': 0}
    cur_start = None
    cur_len = 0
    prev = None
    for f in frames:
        ok = predicate(f)
        if ok and (prev is None or f == prev + 1) and cur_start is not None:
            cur_len += 1
        elif ok:
            cur_start = f
            cur_len = 1
        else:
            cur_start = None
            cur_len = 0
        if cur_len > best['length']:
            best = {'start': cur_start, 'end': f, 'length': cur_len}
        prev = f
    return best


def pct(values, q):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def dist(a, b):
    if a is None or b is None:
        return None
    return float(math.hypot(float(a[0])-float(b[0]), float(a[1])-float(b[1])))

fusion_report = load_json(FUSION_REPORT)
annot_report = load_json(ANNOT_REPORT)
rows = load_rows(FUSION_JSONL)
row_by_frame = {int(r['frame_idx']): r for r in rows if 'frame_idx' in r}

cam1_map, cam1_path = fusion.load_detection_map(1, None)
cam2_map, cam2_path = fusion.load_detection_map(2, None)
all_frames = list(range(min(set(cam1_map) | set(cam2_map)), max(set(cam1_map) | set(cam2_map)) + 1))
cam1_valid = {f for f, p in cam1_map.items() if p is not None}
cam2_valid = {f for f, p in cam2_map.items() if p is not None}

coverage = {
    'total_frames_union_span': len(all_frames),
    'cam1_frames': len(cam1_map),
    'cam2_frames': len(cam2_map),
    'valid_cam1_detections': len(cam1_valid),
    'valid_cam2_detections': len(cam2_valid),
    'both_cameras_valid_same_frame': len(cam1_valid & cam2_valid),
    'cam1_only_frames': len(cam1_valid - cam2_valid),
    'cam2_only_frames': len(cam2_valid - cam1_valid),
    'neither_camera_frames': sum(1 for f in all_frames if f not in cam1_valid and f not in cam2_valid),
    'longest_missing_run_cam1': longest_run(all_frames, lambda f: f not in cam1_valid),
    'longest_missing_run_cam2': longest_run(all_frames, lambda f: f not in cam2_valid),
    'longest_neither_camera_run': longest_run(all_frames, lambda f: f not in cam1_valid and f not in cam2_valid),
}

# shift diagnostics recompute with richer stats
court_shape = fusion.court_shape_from_image()
hinfos = fusion.load_homography_infos()
h1 = fusion.get_homography_matrix(hinfos, 1, 0)
h2 = fusion.get_homography_matrix(hinfos, 2, 0)
shift_records = []
for shift in range(-40, 41):
    vals = []
    pairs = 0
    for f in sorted(cam1_valid):
        if f - shift not in cam2_valid:
            continue
        pairs += 1
        o1 = fusion.build_obs('cam1', f, cam1_map.get(f), h1, court_shape, 1.0)
        o2 = fusion.build_obs('cam2', f-shift, cam2_map.get(f-shift), h2, court_shape, 1.0)
        if o1.valid and o2.valid:
            d = fusion.distance_m(o1.field_m, o2.field_m)
            if d is not None:
                vals.append(d)
    shift_records.append({'shift': shift, 'overlap_count': pairs, 'valid_projected_pairs': len(vals), 'inliers_le_2m': sum(d <= 2.0 for d in vals), 'median_agreement_m': pct(vals, 50), 'p90_agreement_m': pct(vals, 90)})
shift_top = sorted(shift_records, key=lambda r: (r['inliers_le_2m'], -(r['median_agreement_m'] if r['median_agreement_m'] is not None else 999), r['overlap_count'], -abs(r['shift'])), reverse=True)[:10]

agreements = []
for r in rows:
    c1 = finite_point(r.get('cam1_court_px'))
    c2 = finite_point(r.get('cam2_court_px'))
    if c1 and c2:
        am = r.get('agreement_m')
        agreements.append({'frame_idx': int(r['frame_idx']), 'agreement_px': dist(c1,c2), 'agreement_m': float(am) if isinstance(am,(int,float)) else None, 'source': r.get('source'), 'reason': r.get('reason'), 'confidence': r.get('confidence'), 'cam1_court_px': c1, 'cam2_court_px': c2, 'ball_court_px': finite_point(r.get('ball_court_px'))})
ag_m = [a['agreement_m'] for a in agreements if a['agreement_m'] is not None]
ag_px = [a['agreement_px'] for a in agreements if a['agreement_px'] is not None]
worst_ag = sorted(agreements, key=lambda a: a['agreement_m'] if a['agreement_m'] is not None else -1, reverse=True)[:20]

jumps = []
prev = None
prev_frame = None
prev_src = None
for r in rows:
    cur = finite_point(r.get('ball_court_px'))
    if cur is not None and prev is not None:
        step_px = dist(prev, cur)
        fm = r.get('ball_field_m'); pfm = row_by_frame[prev_frame].get('ball_field_m') if prev_frame in row_by_frame else None
        step_m = dist(finite_point(pfm), finite_point(fm))
        jumps.append({'frame_idx': int(r['frame_idx']), 'prev_frame_idx': prev_frame, 'step_px': step_px, 'step_m': step_m, 'prev_source': prev_src, 'source': r.get('source'), 'source_transition': f'{prev_src}->{r.get("source")}', 'prev_point': prev, 'current_point': cur, 'after_missing_frames': int(r['frame_idx']) - int(prev_frame) - 1, 'reason': r.get('reason')})
    if cur is not None:
        prev, prev_frame, prev_src = cur, int(r['frame_idx']), r.get('source')
steps = [j['step_px'] for j in jumps]
worst_jumps = sorted(jumps, key=lambda j: j['step_px'] or 0, reverse=True)[:30]

# fallback diagnostics for 300 frame default start=0
fallback_frames = []
for f in range(300):
    r = row_by_frame.get(f)
    p = finite_point(r.get('ball_court_px')) if isinstance(r, dict) else None
    if p is None:
        reason = 'fusion row missing' if r is None else 'fusion row present but ball_court_px missing'
        fallback_frames.append({'frame_idx': f, 'why': reason, 'source': r.get('source') if r else None, 'reason': r.get('reason') if r else None, 'has_cam1_court_px': bool(finite_point(r.get('cam1_court_px'))) if r else False, 'has_cam2_court_px': bool(finite_point(r.get('cam2_court_px'))) if r else False})

# coordinates
court_path = fusion.find_court_reference_image()
coord = {
    'fusion_court_shape_hw': list(court_shape) if court_shape else None,
    'fusion_court_image': court_path,
    'viewer_COURT_X_RANGE': list(viewer.COURT_X_RANGE),
    'viewer_COURT_Y_RANGE': list(viewer.COURT_Y_RANGE),
    'fusion_COURT_X_RANGE_M': list(fusion.COURT_X_RANGE_M),
    'fusion_COURT_Y_RANGE_M': list(fusion.COURT_Y_RANGE_M),
    'viewer_COURT_VIEW_Y_FLIP': bool(viewer.COURT_VIEW_Y_FLIP),
    'viewer_FLIP_COURT_Y_AXIS': bool(viewer.FLIP_COURT_Y_AXIS),
    'same_metric_ranges': list(viewer.COURT_X_RANGE)==list(fusion.COURT_X_RANGE_M) and list(viewer.COURT_Y_RANGE)==list(fusion.COURT_Y_RANGE_M),
    'roundtrip_samples': []
}
for pt in [(0,0),(45,25.5),(22.5,12.75),(10,5)]:
    px = fusion.metric_to_court_px(pt, court_shape)
    back = fusion.court_px_to_metric(px, court_shape)
    vpx = viewer.metric_xy_to_court_pixel(pt, court_shape)
    coord['roundtrip_samples'].append({'metric': pt, 'fusion_px': px, 'fusion_back_m': back, 'viewer_px': vpx})

source_counts = Counter(r.get('source') for r in rows)
transition_counts = Counter(j['source_transition'] for j in jumps)
large_jumps = [j for j in jumps if (j['step_px'] or 0) > 80]

samples = {'stable_blend': [], 'single_cam1': [], 'single_cam2': [], 'disagreement': [], 'missing': [], 'largest_jumps': []}
def sample_rows(filter_fn, n=10):
    return [summarize_frame(int(r['frame_idx'])) for r in rows if filter_fn(r)][:n]
def summarize_frame(f):
    r = row_by_frame.get(f, {})
    return {'frame_idx': f, 'cam1_raw': finite_point(cam1_map.get(f)), 'cam2_raw_same_frame': finite_point(cam2_map.get(f)), 'cam1_court_px': finite_point(r.get('cam1_court_px')) if r else None, 'cam2_court_px': finite_point(r.get('cam2_court_px')) if r else None, 'agreement_m': r.get('agreement_m') if r else None, 'fusion_output': finite_point(r.get('ball_court_px')) if r else None, 'source': r.get('source') if r else None, 'reason': r.get('reason') if r else None, 'confidence': r.get('confidence') if r else None}
samples['stable_blend'] = sample_rows(lambda r: r.get('source')=='map_blend_cam1_cam2')
samples['single_cam1'] = sample_rows(lambda r: r.get('source')=='map_single_cam1')
samples['single_cam2'] = sample_rows(lambda r: r.get('source')=='map_single_cam2')
samples['disagreement'] = sample_rows(lambda r: 'disagreement' in str(r.get('source')))
samples['missing'] = sample_rows(lambda r: r.get('source')=='missing')
samples['largest_jumps'] = [summarize_frame(j['frame_idx']) | {'step_px': j['step_px'], 'prev_frame_idx': j['prev_frame_idx'], 'source_transition': j['source_transition']} for j in worst_jumps[:10]]

report = {
    'inputs': {'cam1_detection_file': cam1_path, 'cam2_detection_file': cam2_path, 'fusion_jsonl': str(FUSION_JSONL), 'fusion_report': str(FUSION_REPORT), 'annotation_report': str(ANNOT_REPORT), 'viewer_file': str(VIEWER_FILE)},
    'fusion_schema_and_rules': {'row_fields': sorted(rows[0].keys()) if rows else [], 'source_counts': dict(source_counts), 'missing_rule': 'neither camera has a valid projected in-bounds court observation', 'blend_rule': 'both cameras valid and agreement_m <= agreement_gate_m', 'disagreement_rule': 'both valid but agreement_m > gate; choose camera closer to previous fused metric state', 'step_clamped_rule': 'fused metric step exceeds max_step_m; reason is suffixed with step_clamped'},
    'detection_coverage': coverage,
    'shift_diagnostics': {'selected_cam2_shift': fusion_report.get('cam2_shift'), 'top_candidate_shifts': shift_top, 'is_shift_0_best_by_current_score': bool(shift_top and shift_top[0]['shift']==0)},
    'agreement_diagnostics': {'frames_with_both_projected': len(agreements), 'agreement_median_m': pct(ag_m,50), 'agreement_p75_m': pct(ag_m,75), 'agreement_p90_m': pct(ag_m,90), 'agreement_p95_m': pct(ag_m,95), 'agreement_max_m': max(ag_m) if ag_m else None, 'agreement_px_median': pct(ag_px,50), 'agreement_px_p90': pct(ag_px,90), 'frames_over_2m_gate': sum(a['agreement_m'] is not None and a['agreement_m']>2.0 for a in agreements), 'top_20_worst_frames': worst_ag},
    'jump_diagnostics': {'median_step_px': pct(steps,50), 'p90_step_px': pct(steps,90), 'p95_step_px': pct(steps,95), 'max_step_px': max(steps) if steps else None, 'top_30_largest_jumps': worst_jumps, 'transition_counts_largest_jumps': dict(Counter(j['source_transition'] for j in worst_jumps)), 'large_jumps_over_80px_count': len(large_jumps), 'large_jumps_after_missing_frames': sum(j['after_missing_frames']>0 for j in large_jumps), 'large_jumps_cam_source_switches': sum(('cam1' in j['prev_source'] and 'cam2' in j['source']) or ('cam2' in j['prev_source'] and 'cam1' in j['source']) for j in large_jumps), 'large_jumps_disagreement_sources': sum('disagreement' in j['source'] or 'disagreement' in j['prev_source'] for j in large_jumps), 'source_transition_counts_all': dict(transition_counts)},
    'fallback_diagnostics': {'first_300_fallback_count': len(fallback_frames), 'first_300_fusion_used_count': 300-len(fallback_frames), 'fallback_reasons': dict(Counter(f['why'] for f in fallback_frames)), 'fallback_source_counts': dict(Counter(f['source'] for f in fallback_frames)), 'fallback_frames': fallback_frames[:150]},
    'coordinate_convention_diagnostics': coord,
    'sampled_frames': samples,
    'worst_frames': worst_ag[:10] + worst_jumps[:10],
    'suspected_root_causes_ranked': [
        {'rank': 1, 'hypothesis': 'C/G: fusion JSONL has many missing ball_court_px rows, so viewer mixes fusion output with legacy 3D/homography fallback.', 'evidence': f"first 300 fallback frames={len(fallback_frames)}; fusion missing source count={source_counts.get('missing',0)}; fallback is caused by present rows with null ball_court_px, not path/index mismatch", 'counter_evidence': 'When fusion rows are present with ball_court_px, viewer uses them directly.', 'confidence': 'high', 'what_would_confirm_it': 'Disable fallback in a diagnostic-only render or mark fallback frames visually and the discontinuities align with fallback intervals.', 'what_would_falsify_it': 'Zig-zag persists on a render restricted to non-missing fusion rows only.'},
        {'rank': 2, 'hypothesis': 'A/D: cam1 and cam2 homography projections often disagree, and source switching/single-camera segments create jumps.', 'evidence': f"both-projected frames={len(agreements)}, over 2m gate={sum(a['agreement_m'] is not None and a['agreement_m']>2.0 for a in agreements)}, p90 agreement={pct(ag_m,90)}m; large jumps on source switches={sum(('cam1' in j['prev_source'] and 'cam2' in j['source']) or ('cam2' in j['prev_source'] and 'cam1' in j['source']) for j in large_jumps)}", 'counter_evidence': 'The fusion step clamp and smoothing reduce but do not eliminate discontinuity.', 'confidence': 'high', 'what_would_confirm_it': 'Overlay cam1_court_px and cam2_court_px on the same bad frames; they land far apart despite good video detections.', 'what_would_falsify_it': 'Worst jumps occur without source changes and with small cam1/cam2 agreement.'},
        {'rank': 3, 'hypothesis': 'H: single-camera homography of an airborne ball is not physically a ground-plane position, so good video tracking can project to unstable court-map points.', 'evidence': 'Fusion projects the 2D ball centroid through a ground-plane homography; any ball height/parallax appears as court displacement. Single-camera and disagreement sources dominate many non-blend frames.', 'counter_evidence': 'Stable blend frames exist when both cameras agree.', 'confidence': 'medium', 'what_would_confirm_it': 'Bad projected points correlate with ball height/arcs or camera perspective extremes.', 'what_would_falsify_it': 'Bad jumps occur for ground-contact frames with accurate homography and low inter-camera disagreement.'},
        {'rank': 4, 'hypothesis': 'B: cam2 frame shift is wrong.', 'evidence': f"selected shift={fusion_report.get('cam2_shift')}; top shift by recomputed score={shift_top[0] if shift_top else None}", 'counter_evidence': f"shift 0 best by current score={bool(shift_top and shift_top[0]['shift']==0)}", 'confidence': 'low' if (shift_top and shift_top[0]['shift']==0) else 'medium', 'what_would_confirm_it': 'A nonzero shift has clearly better inlier count and lower agreement percentiles.', 'what_would_falsify_it': 'Shift 0 remains top under independent visual/event alignment.'},
        {'rank': 5, 'hypothesis': 'E/F: field/court coordinate conversion or Y-flip mismatch.', 'evidence': f"metric ranges same={coord['same_metric_ranges']}; fusion/viewer use same image shape; viewer COURT_VIEW_Y_FLIP={coord['viewer_COURT_VIEW_Y_FLIP']}", 'counter_evidence': 'Fusion JSONL stores court pixels directly and viewer uses ball_court_px directly for fused frames, so metric conversion/Y flip is not on the primary fused court path.', 'confidence': 'low', 'what_would_confirm_it': 'Roundtrip or manual field corner tests show inverted/misaligned court pixels.', 'what_would_falsify_it': 'Court pixel overlays of homography calibration points match the court image.'}
    ],
    'recommended_next_investigation': ['Inspect top worst agreement and jump frames in the annotated debug video with cam1/cam2 candidate dots enabled.', 'Run a diagnostic render that labels fallback frames distinctly without changing fusion behavior.', 'Separate analysis of ground-contact vs airborne ball frames before deciding whether 2D homography fusion is suitable.']
}

OUT_JSON.write_text(json.dumps(report, indent=2), encoding='utf-8')
summary = []
summary.append('Fusion diagnosis summary')
summary.append(f"Detection coverage: cam1 valid {coverage['valid_cam1_detections']}, cam2 valid {coverage['valid_cam2_detections']}, both same-frame {coverage['both_cameras_valid_same_frame']}, neither {coverage['neither_camera_frames']}")
summary.append(f"Shift: selected {report['shift_diagnostics']['selected_cam2_shift']}, best top {shift_top[0] if shift_top else None}")
summary.append(f"Agreement: median {report['agreement_diagnostics']['agreement_median_m']}, p90 {report['agreement_diagnostics']['agreement_p90_m']}, over gate {report['agreement_diagnostics']['frames_over_2m_gate']}")
summary.append(f"Jumps: median px {report['jump_diagnostics']['median_step_px']}, p95 px {report['jump_diagnostics']['p95_step_px']}, max px {report['jump_diagnostics']['max_step_px']}")
summary.append(f"First 300 fallback: {len(fallback_frames)}; reasons {report['fallback_diagnostics']['fallback_reasons']}")
summary.append('Top jumps:')
for j in worst_jumps[:10]:
    summary.append(json.dumps(j))
OUT_TXT.write_text('\n'.join(summary), encoding='utf-8')
print(f'wrote {OUT_JSON}')
print(f'wrote {OUT_TXT}')
