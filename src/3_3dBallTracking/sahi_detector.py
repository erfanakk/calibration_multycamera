from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import time


TILE_PRESETS: Dict[str, Dict[str, object]] = {
    "2x1": {"grid": (2, 1), "overlap": 0.05, "imgsz": 640},
    "1x2": {"grid": (1, 2), "overlap": 0.05, "imgsz": 640},
    "2x2": {"grid": (2, 2), "overlap": 0.05, "imgsz": 640},
    "2x2-hd": {"grid": (2, 2), "overlap": 0.05, "imgsz": 960},
    "3x2": {"grid": (3, 2), "overlap": 0.05, "imgsz": 640},
}


def _compute_grid_tiles(
    image_width: int,
    image_height: int,
    grid: Tuple[int, int],
    overlap: float,
) -> List[Tuple[int, int, int, int]]:
    cols, rows = grid
    tile_w = int(image_width / cols * (1.0 + overlap))
    tile_h = int(image_height / rows * (1.0 + overlap))
    tile_w = min(tile_w, image_width)
    tile_h = min(tile_h, image_height)

    stride_x = (image_width - tile_w) / max(1, cols - 1) if cols > 1 else 0.0
    stride_y = (image_height - tile_h) / max(1, rows - 1) if rows > 1 else 0.0

    tiles: List[Tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            x1 = int(c * stride_x)
            y1 = int(r * stride_y)
            x2 = min(x1 + tile_w, image_width)
            y2 = min(y1 + tile_h, image_height)
            tiles.append((x1, y1, x2, y2))
    return tiles


def _compute_tiles(
    image_width: int,
    image_height: int,
    tile_size: int,
    overlap_ratio: float,
) -> List[Tuple[int, int, int, int]]:
    stride = int(tile_size * (1.0 - overlap_ratio))
    tiles: List[Tuple[int, int, int, int]] = []

    y = 0
    while y < image_height:
        y2 = min(y + tile_size, image_height)
        if y2 - y < tile_size * 0.5 and y > 0:
            y = max(0, image_height - tile_size)
            y2 = image_height

        x = 0
        while x < image_width:
            x2 = min(x + tile_size, image_width)
            if x2 - x < tile_size * 0.5 and x > 0:
                x = max(0, image_width - tile_size)
                x2 = image_width

            tiles.append((x, y, x2, y2))

            if x2 >= image_width:
                break
            x += stride

        if y2 >= image_height:
            break
        y += stride

    tiles = sorted(set(tiles))
    return tiles


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.array([], dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


class SAHIDetector:
    """Local SAHI-style tiled detector with per-class NMS merging."""

    def __init__(
        self,
        model,
        *,
        tile_size: int = 1920,
        overlap_ratio: float = 0.05,
        imgsz: int = 640,
        conf: float = 0.25,
        nms_iou: float = 0.5,
        full_frame_imgsz: Optional[int] = None,
        grid: Optional[Tuple[int, int]] = None,
        preset: Optional[str] = None,
        max_batch_size: int = 32,
    ) -> None:
        if preset:
            if preset not in TILE_PRESETS:
                raise ValueError(f"Unknown SAHI preset '{preset}'. Available: {list(TILE_PRESETS.keys())}")
            preset_cfg = TILE_PRESETS[preset]
            grid = preset_cfg["grid"]  # type: ignore[assignment]
            overlap_ratio = float(preset_cfg["overlap"])
            imgsz = int(preset_cfg["imgsz"])

        self.model = model
        self.tile_size = int(tile_size)
        self.overlap_ratio = float(overlap_ratio)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self.full_frame_imgsz = None if full_frame_imgsz is None else int(full_frame_imgsz)
        self.grid = grid
        self.max_batch_size = max(1, int(max_batch_size))
        self._tiles_cache: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = {}
        self.preset = preset
        self._stats: Dict[str, float] = {
            "tile_cache_build_sec": 0.0,
            "tile_predict_sec": 0.0,
            "full_frame_predict_sec": 0.0,
            "merge_sec": 0.0,
            "frames": 0.0,
            "tile_images": 0.0,
            "predict_calls": 0.0,
        }

    def _get_tiles(self, width: int, height: int) -> List[Tuple[int, int, int, int]]:
        key = (width, height)
        if key not in self._tiles_cache:
            t0 = time.perf_counter()
            if self.grid is not None:
                self._tiles_cache[key] = _compute_grid_tiles(
                    image_width=width,
                    image_height=height,
                    grid=self.grid,
                    overlap=self.overlap_ratio,
                )
            else:
                self._tiles_cache[key] = _compute_tiles(
                    image_width=width,
                    image_height=height,
                    tile_size=self.tile_size,
                    overlap_ratio=self.overlap_ratio,
                )
            tiles = self._tiles_cache[key]
            tile_ws = [max(0, int(x2 - x1)) for (x1, _, x2, _) in tiles]
            tile_hs = [max(0, int(y2 - y1)) for (_, y1, _, y2) in tiles]
            unique_sizes = sorted(set(zip(tile_ws, tile_hs)))
            sample_tiles = tiles[: min(4, len(tiles))]
            coverage = 0.0
            if width > 0 and height > 0 and tile_ws and tile_hs:
                mean_tile_area = float(np.mean(np.asarray(tile_ws, dtype=np.float32) * np.asarray(tile_hs, dtype=np.float32)))
                frame_area = float(width * height)
                coverage = mean_tile_area / frame_area
            print(
                f"[SAHI] frame={width}x{height} tiles={len(tiles)} "
                f"preset={self.preset or 'none'} grid={self.grid} tile_size={self.tile_size} "
                f"overlap={self.overlap_ratio:.3f} tile_imgsz={self.imgsz} conf={self.conf:.3f}"
            )
            print(
                f"[SAHI][Tiles] frame={width}x{height} "
                f"tile_w[min/avg/max]={min(tile_ws) if tile_ws else 0}/"
                f"{(sum(tile_ws) / max(1, len(tile_ws))):.1f}/"
                f"{max(tile_ws) if tile_ws else 0} "
                f"tile_h[min/avg/max]={min(tile_hs) if tile_hs else 0}/"
                f"{(sum(tile_hs) / max(1, len(tile_hs))):.1f}/"
                f"{max(tile_hs) if tile_hs else 0} "
                f"unique_sizes={unique_sizes} "
                f"mean_tile_area_ratio={coverage:.3f} "
                f"sample_tiles={sample_tiles}"
            )
            self._stats["tile_cache_build_sec"] += time.perf_counter() - t0
        return self._tiles_cache[key]

    def _predict_in_batches(self, images: List[np.ndarray], imgsz: int):
        if not images:
            return []
        t0 = time.perf_counter()
        outputs = []
        with torch.no_grad():
            for i in range(0, len(images), self.max_batch_size):
                batch = images[i : i + self.max_batch_size]
                batch_outputs = self.model.predict(
                    batch,
                    imgsz=int(imgsz),
                    conf=self.conf,
                    verbose=False,
                )
                outputs.extend(batch_outputs)
        self._stats["predict_calls"] += 1.0
        return outputs, time.perf_counter() - t0

    def detect_batch(self, frames: List[np.ndarray]) -> List[Dict[str, np.ndarray]]:
        if not frames:
            return []

        self._stats["frames"] += float(len(frames))
        h, w = frames[0].shape[:2]
        tiles = self._get_tiles(w, h)

        tile_images: List[np.ndarray] = []
        tile_meta: List[Tuple[int, int, int]] = []
        for frame_idx, frame in enumerate(frames):
            for (x1, y1, x2, y2) in tiles:
                tile_images.append(frame[y1:y2, x1:x2])
                tile_meta.append((frame_idx, x1, y1))

        self._stats["tile_images"] += float(len(tile_images))
        tile_results, tile_elapsed = self._predict_in_batches(tile_images, self.imgsz)
        self._stats["tile_predict_sec"] += tile_elapsed

        per_frame = [
            {"boxes": [], "scores": [], "classes": []}
            for _ in range(len(frames))
        ]

        for result, (frame_idx, offset_x, offset_y) in zip(tile_results, tile_meta):
            if len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            boxes[:, 0] += offset_x
            boxes[:, 1] += offset_y
            boxes[:, 2] += offset_x
            boxes[:, 3] += offset_y
            per_frame[frame_idx]["boxes"].append(boxes)
            per_frame[frame_idx]["scores"].append(result.boxes.conf.cpu().numpy())
            per_frame[frame_idx]["classes"].append(result.boxes.cls.cpu().numpy().astype(np.int32, copy=False))

        if self.full_frame_imgsz is not None and self.full_frame_imgsz > 0:
            full_results, full_elapsed = self._predict_in_batches(frames, self.full_frame_imgsz)
            self._stats["full_frame_predict_sec"] += full_elapsed
            for frame_idx, result in enumerate(full_results):
                if len(result.boxes) == 0:
                    continue
                per_frame[frame_idx]["boxes"].append(result.boxes.xyxy.cpu().numpy())
                per_frame[frame_idx]["scores"].append(result.boxes.conf.cpu().numpy())
                per_frame[frame_idx]["classes"].append(result.boxes.cls.cpu().numpy().astype(np.int32, copy=False))

        merged_outputs: List[Dict[str, np.ndarray]] = []
        merge_t0 = time.perf_counter()
        for data in per_frame:
            if not data["boxes"]:
                merged_outputs.append(
                    {
                        "xyxy": np.empty((0, 4), dtype=np.float32),
                        "conf": np.empty((0,), dtype=np.float32),
                        "cls": np.empty((0,), dtype=np.float32),
                    }
                )
                continue

            boxes = np.concatenate(data["boxes"], axis=0).astype(np.float32, copy=False)
            scores = np.concatenate(data["scores"], axis=0).astype(np.float32, copy=False)
            classes = np.concatenate(data["classes"], axis=0).astype(np.int32, copy=False)

            kept_boxes: List[np.ndarray] = []
            kept_scores: List[np.ndarray] = []
            kept_classes: List[np.ndarray] = []
            for cls_id in np.unique(classes):
                cls_mask = classes == cls_id
                cls_boxes = boxes[cls_mask]
                cls_scores = scores[cls_mask]
                keep = _nms_boxes(cls_boxes, cls_scores, self.nms_iou)
                if keep.size == 0:
                    continue
                kept_boxes.append(cls_boxes[keep])
                kept_scores.append(cls_scores[keep])
                kept_classes.append(np.full((keep.size,), int(cls_id), dtype=np.float32))

            if kept_boxes:
                out_boxes = np.concatenate(kept_boxes, axis=0).astype(np.float32, copy=False)
                out_scores = np.concatenate(kept_scores, axis=0).astype(np.float32, copy=False)
                out_classes = np.concatenate(kept_classes, axis=0).astype(np.float32, copy=False)
            else:
                out_boxes = np.empty((0, 4), dtype=np.float32)
                out_scores = np.empty((0,), dtype=np.float32)
                out_classes = np.empty((0,), dtype=np.float32)

            merged_outputs.append(
                {
                    "xyxy": out_boxes,
                    "conf": out_scores,
                    "cls": out_classes,
                }
            )

        self._stats["merge_sec"] += time.perf_counter() - merge_t0
        return merged_outputs

    def get_stats(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self._stats.items()}
