import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "modified_key.jsonl"
WINDOW_NAME = "Keypoint Editor"
CAM1_LABEL = "CAM1"
CAM2_LABEL = "CAM2"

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


def load_keypoint_record() -> Dict:
    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "points_image_cam1": copy.deepcopy(MANUAL_POINTS_JSON["cam1"]),
        "points_image_cam2": copy.deepcopy(MANUAL_POINTS_JSON["cam2"]),
        "points_field": copy.deepcopy(MANUAL_POINTS_JSON["field"]),
    }


def read_first_frame(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise IOError(f"Cannot read first frame from: {video_path}")
    return frame


def serialize_record(record: Dict) -> str:
    return json.dumps(record, ensure_ascii=True)


def scale_to_fit(frame: np.ndarray, max_width: int, max_height: int) -> Tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame.copy(), 1.0

    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resized = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


class CameraEditor:
    def __init__(
        self,
        window_name: str,
        frame: np.ndarray,
        points: Dict[str, List[int]],
        max_width: int,
        max_height: int,
        color: Tuple[int, int, int],
        camera_label: str,
    ) -> None:
        self.window_name = window_name
        self.camera_label = camera_label
        self.original_frame = frame
        self.display_frame, self.scale = scale_to_fit(frame, max_width=max_width, max_height=max_height)
        self.points = points
        self.original_points = copy.deepcopy(points)
        self.color = color
        self.selected_id = self._first_keypoint_id()
        self.dragging_id: Optional[str] = None
        self.last_mouse = (0, 0)
        self.id_buffer = ""

    def _sorted_ids(self) -> List[str]:
        return sorted(self.points.keys(), key=lambda key: int(key) if str(key).isdigit() else str(key))

    def _first_keypoint_id(self) -> Optional[str]:
        ids = self._sorted_ids()
        return ids[0] if ids else None

    def next_keypoint(self, step: int) -> None:
        ids = self._sorted_ids()
        if not ids:
            return
        if self.selected_id not in ids:
            self.selected_id = ids[0]
            return
        index = ids.index(self.selected_id)
        self.selected_id = ids[(index + step) % len(ids)]

    def select_id_from_buffer(self) -> None:
        if not self.id_buffer:
            return
        if self.id_buffer in self.points:
            self.selected_id = self.id_buffer
        self.id_buffer = ""

    def reset_selected(self) -> None:
        if self.selected_id is None:
            return
        self.points[self.selected_id] = list(self.original_points[self.selected_id])

    def mark_selected_missing(self) -> None:
        if self.selected_id is None:
            return
        self.points[self.selected_id] = [-1, -1]

    def _point_to_display(self, point: List[int]) -> Tuple[int, int]:
        return int(round(point[0] * self.scale)), int(round(point[1] * self.scale))

    def _display_to_point(self, x: int, y: int) -> List[int]:
        px = int(round(x / self.scale))
        py = int(round(y / self.scale))
        h, w = self.original_frame.shape[:2]
        px = int(np.clip(px, 0, max(0, w - 1)))
        py = int(np.clip(py, 0, max(0, h - 1)))
        return [px, py]

    def _find_nearest_keypoint(self, x: int, y: int, max_distance: float = 32.0) -> Optional[str]:
        nearest_id = None
        nearest_distance = float("inf")
        for key, point in self.points.items():
            if point[0] < 0 or point[1] < 0:
                continue
            dx, dy = self._point_to_display(point)
            distance = float(np.hypot(dx - x, dy - y))
            if distance < nearest_distance and distance <= max_distance:
                nearest_id = key
                nearest_distance = distance
        return nearest_id

    def handle_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        self.last_mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            picked_id = self._find_nearest_keypoint(x, y)
            if picked_id is not None:
                self.selected_id = picked_id
                self.dragging_id = picked_id
            elif self.selected_id is not None:
                self.points[self.selected_id] = self._display_to_point(x, y)
                self.dragging_id = self.selected_id
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging_id is not None:
            self.points[self.dragging_id] = self._display_to_point(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging_id is not None:
                self.points[self.dragging_id] = self._display_to_point(x, y)
            self.dragging_id = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            picked_id = self._find_nearest_keypoint(x, y)
            if picked_id is not None:
                self.selected_id = picked_id
                self.points[picked_id] = [-1, -1]

    def draw(self, is_active: bool) -> np.ndarray:
        canvas = self.display_frame.copy()

        for key in self._sorted_ids():
            point = self.points[key]
            if point[0] < 0 or point[1] < 0:
                continue
            x, y = self._point_to_display(point)
            radius = 8 if key == self.selected_id else 5
            thickness = -1 if key == self.selected_id else 2
            circle_color = (0, 255, 255) if key == self.selected_id else self.color
            cv2.circle(canvas, (x, y), radius, circle_color, thickness, lineType=cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(key),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                circle_color,
                2,
                cv2.LINE_AA,
            )

        status_lines = [
            f"{self.window_name} - {self.camera_label}{' [ACTIVE]' if is_active else ''}",
            f"Selected: {self.selected_id or '-'}",
            "Drag point with left mouse",
            "Right click near point: mark missing",
            "tab switch camera  n/p next-prev",
            "Enter select typed id",
            "m missing  r reset  s save  q quit",
        ]
        if self.id_buffer:
            status_lines.append(f"Typed id: {self.id_buffer}")

        y = 24
        for line in status_lines:
            cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24

        return canvas


def save_record(output_path: Path, record: Dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_record(record) + "\n", encoding="utf-8")


def build_output_record(base_record: Dict, cam1_points: Dict[str, List[int]], cam2_points: Dict[str, List[int]]) -> Dict:
    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "points_image_cam1": cam1_points,
        "points_image_cam2": cam2_points,
        "points_field": copy.deepcopy(base_record["points_field"]),
    }


def run_editor(
    cam1_video: Path,
    cam2_video: Path,
    output_path: Path,
    max_width: int,
    max_height: int,
) -> None:
    base_record = load_keypoint_record()
    cam1_points = copy.deepcopy(base_record["points_image_cam1"])
    cam2_points = copy.deepcopy(base_record["points_image_cam2"])

    frame1 = read_first_frame(cam1_video)
    frame2 = read_first_frame(cam2_video)

    cam1_editor = CameraEditor(WINDOW_NAME, frame1, cam1_points, max_width, max_height, (0, 0, 255), CAM1_LABEL)
    cam2_editor = CameraEditor(WINDOW_NAME, frame2, cam2_points, max_width, max_height, (0, 255, 0), CAM2_LABEL)

    editors = {
        CAM1_LABEL: cam1_editor,
        CAM2_LABEL: cam2_editor,
    }
    active_camera = CAM1_LABEL

    def mouse_handler(event: int, x: int, y: int, flags: int, param) -> None:
        editors[active_camera].handle_mouse(event, x, y, flags, param)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, mouse_handler)

    while True:
        active_editor = editors[active_camera]
        cv2.imshow(WINDOW_NAME, active_editor.draw(is_active=True))

        visible_window = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        if visible_window < 1:
            break

        key = cv2.waitKeyEx(20)
        if key == -1:
            continue

        active = editors[active_camera]

        if key in (ord("q"), 27):
            break
        if key == ord("\t"):
            active_camera = CAM2_LABEL if active_camera == CAM1_LABEL else CAM1_LABEL
            continue
        if key in (ord("n"), 2555904):
            active.next_keypoint(1)
            continue
        if key in (ord("p"), 2424832):
            active.next_keypoint(-1)
            continue
        if key in (ord("m"), ord("d")):
            active.mark_selected_missing()
            continue
        if key == ord("r"):
            active.reset_selected()
            continue
        if key in (13, 10):
            active.select_id_from_buffer()
            continue
        if key in (8, 127):
            active.id_buffer = active.id_buffer[:-1]
            continue
        if ord("0") <= key <= ord("9"):
            active.id_buffer += chr(key)
            continue
        if key == ord("s"):
            output_record = build_output_record(base_record, cam1_editor.points, cam2_editor.points)
            save_record(output_path, output_record)
            print(f"Saved modified keypoints to: {output_path}")
            break

    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Modify in-code manual keypoints on the first frame of two videos and save to modified_key.jsonl."
    )
    parser.add_argument(
        "--cam1",
        default=r"data\videos\cam1.mp4",
        help="Path to camera 1 video.",
    )
    parser.add_argument(
        "--cam2",
        default=r"data\videos\cam2.mp4",
        help="Path to camera 2 video.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSONL path for the modified record.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1600,
        help="Maximum window width per camera view.",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=900,
        help="Maximum window height per camera view.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_editor(
        cam1_video=Path(args.cam1),
        cam2_video=Path(args.cam2),
        output_path=Path(args.output),
        max_width=args.max_width,
        max_height=args.max_height,
    )


if __name__ == "__main__":
    main()
