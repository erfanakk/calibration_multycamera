import os
import cv2
import argparse
import numpy as np


# -------- Default point sets --------
CAM1 = {
    1: (1083, 201), 2: (844, 319), 3: (1005, 306), 4: (698, 474), 5: (394, 668),
    6: (319, 636), 7: (674, 408), 8: (646, 303), 9: (443, 418), 10: (476, 529),
    11: (84, 812), 12: (258, 1116), 13: (1191, 492), 14: (1921, 148), 15: (3632, 366),
    16: (3609, 559), 17: (2841, 384), 18: (2509, 660), 19: (1889, 1186), 20: (3310, 1657),
    21: (3481, 1134), 22: (3527, 723), 23: (3583, 426), 24: (3575, 752), 25: (-1, -1),
}

CAM2 = {
    1: (-1, -1), 2: (3283, 1823), 3: (1789, 1222), 4: (2521, 817), 5: (2893, 614),
    6: (3668, 820), 7: (3508, 1326), 8: (3602, 871), 9: (3669, 639), 10: (3620, 989),
    11: (3705, 670), 12: (2007, 338), 13: (1225, 550), 14: (208, 979), 15: (112, 710),
    16: (366, 587), 17: (431, 616), 18: (759, 487), 19: (1080, 378), 20: (923, 375),
    21: (749, 434), 22: (738, 319), 23: (522, 396), 24: (539, 515), 25: (1179, 299),
}

COURT = {
    1: (131, 125), 2: (132, 271), 3: (264, 271), 4: (262, 434), 5: (264, 620),
    6: (132, 621), 7: (132, 346), 8: (44, 346), 9: (44, 519), 10: (133, 518),
    11: (132, 760), 12: (647, 759), 13: (648, 409), 14: (647, 123), 15: (1197, 124),
    16: (1198, 264), 17: (1065, 264), 18: (1063, 414), 19: (1066, 616), 20: (1197, 616),
    21: (1196, 519), 22: (1290, 520), 23: (1288, 349), 24: (1198, 346), 25: (1197, 761),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive point refinement editor")
    parser.add_argument(
        "--image",
        default=r"data\images\distorted\cam_1.jpg",
        help="Path to image to annotate/refine",
    )
    parser.add_argument(
        "--set",
        default="cam1",
        choices=["cam1", "cam2", "court"],
        help="Default point set",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output .txt path for refined points (default auto-generated near this script)",
    )
    parser.add_argument("--maxw", type=int, default=1600, help="Max display width")
    parser.add_argument("--maxh", type=int, default=900, help="Max display height")
    return parser.parse_args()


def get_default_points(name):
    if name == "cam1":
        return dict(CAM1)
    if name == "cam2":
        return dict(CAM2)
    return dict(COURT)


def choose_scale(width, height, maxw, maxh):
    s1 = maxw / float(width)
    s2 = maxh / float(height)
    return min(1.0, s1, s2)


def save_points_txt(points_dict, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ids = sorted(points_dict.keys())

    lines = ["{"]
    row = []
    for i, pid in enumerate(ids, start=1):
        x, y = points_dict[pid]
        row.append(f"{pid}:({int(x)},{int(y)})")
        if len(row) == 5 or i == len(ids):
            lines.append("    " + ", ".join(row) + ("," if i != len(ids) else ""))
            row = []
    lines.append("}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


class PointEditor:
    def __init__(self, image, points, scale):
        self.original = image
        self.points = points
        self.scale = scale
        self.win = "Point Refinement Editor"
        self.selected_id = None
        self.dragging = False
        self.changed = True
        self.cached = None
        self.pick_radius_disp = 25
        self.last_valid = {pid: p for pid, p in points.items() if p[0] >= 0 and p[1] >= 0}
        if self.scale < 1.0:
            h, w = self.original.shape[:2]
            self.display_base = cv2.resize(
                self.original,
                (int(round(w * self.scale)), int(round(h * self.scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self.display_base = self.original.copy()

    def to_original(self, x_disp, y_disp):
        return int(round(x_disp / self.scale)), int(round(y_disp / self.scale))

    def to_display(self, x, y):
        return int(round(x * self.scale)), int(round(y * self.scale))

    def nearest_point_id(self, xo, yo):
        best_id = None
        best_dist = 1e18
        for pid, (x, y) in self.points.items():
            if x < 0 or y < 0:
                continue
            d = (x - xo) * (x - xo) + (y - yo) * (y - yo)
            if d < best_dist:
                best_dist = d
                best_id = pid
        if best_id is None:
            return None
        max_d2 = (self.pick_radius_disp / self.scale) ** 2
        if best_dist > max_d2:
            return None
        return best_id

    def set_point(self, pid, x, y):
        self.points[pid] = (int(x), int(y))
        self.last_valid[pid] = (int(x), int(y))
        self.changed = True

    def toggle_missing(self, pid):
        x, y = self.points[pid]
        if x >= 0 and y >= 0:
            self.points[pid] = (-1, -1)
        else:
            self.points[pid] = self.last_valid.get(pid, (0, 0))
        self.changed = True

    def on_mouse(self, event, x_disp, y_disp, flags, param):
        xo, yo = self.to_original(x_disp, y_disp)

        if event == cv2.EVENT_LBUTTONDOWN:
            pid = self.nearest_point_id(xo, yo)
            if pid is not None:
                self.selected_id = pid
                self.dragging = True
                self.set_point(pid, xo, yo)
            elif self.selected_id is not None:
                # Place selected point anywhere if no nearby point was clicked.
                self.set_point(self.selected_id, xo, yo)

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging and self.selected_id is not None:
            self.set_point(self.selected_id, xo, yo)

        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False

        elif event == cv2.EVENT_RBUTTONDOWN:
            pid = self.nearest_point_id(xo, yo)
            if pid is not None:
                self.selected_id = pid
                self.toggle_missing(pid)

    def render(self):
        if not self.changed and self.cached is not None:
            return self.cached

        vis = self.display_base.copy()

        # Draw points
        for pid in sorted(self.points.keys()):
            x, y = self.points[pid]
            if x < 0 or y < 0:
                continue
            xd, yd = self.to_display(x, y)
            color = (0, 255, 0) if pid != self.selected_id else (0, 255, 255)
            cv2.circle(vis, (xd, yd), 7, color, -1)
            cv2.putText(
                vis,
                str(pid),
                (xd + 8, yd - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        missing = [pid for pid, (x, y) in self.points.items() if x < 0 or y < 0]
        info = [
            "Left-drag: move nearest point | Left-click empty: place selected point",
            "Right-click point: toggle missing(-1,-1) | n/p: next/prev point",
            "Arrow keys: fine move selected point | m: toggle selected missing",
            "s: save and exit | q: quit without save",
            f"Selected ID: {self.selected_id} | Missing IDs: {missing}",
        ]
        y0 = 24
        for line in info:
            cv2.putText(vis, line, (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, line, (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            y0 += 24

        self.cached = vis
        self.changed = False
        return vis

    def select_next(self, step):
        ids = sorted(self.points.keys())
        if not ids:
            return
        if self.selected_id is None:
            self.selected_id = ids[0]
        else:
            idx = ids.index(self.selected_id)
            self.selected_id = ids[(idx + step) % len(ids)]
        self.changed = True

    def move_selected(self, dx, dy):
        if self.selected_id is None:
            return
        x, y = self.points[self.selected_id]
        if x < 0 or y < 0:
            x, y = self.last_valid.get(self.selected_id, (0, 0))
        self.set_point(self.selected_id, x + dx, y + dy)


def main():
    args = parse_args()
    image_path = os.path.abspath(args.image)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    h, w = image.shape[:2]
    scale = choose_scale(w, h, args.maxw, args.maxh)

    default_points = get_default_points(args.set)
    editor = PointEditor(image=image, points=default_points, scale=scale)
    editor.selected_id = sorted(default_points.keys())[0] if default_points else None

    cv2.namedWindow(editor.win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(editor.win, editor.on_mouse)

    save_requested = False
    while True:
        vis = editor.render()
        cv2.imshow(editor.win, vis)
        key = cv2.waitKeyEx(16)

        if key == ord("q"):
            break
        if key == ord("s"):
            save_requested = True
            break
        if key == ord("n"):
            editor.select_next(+1)
        if key == ord("p"):
            editor.select_next(-1)
        if key == ord("m") and editor.selected_id is not None:
            editor.toggle_missing(editor.selected_id)

        # Arrow keys on Windows OpenCV: left=2424832, up=2490368, right=2555904, down=2621440
        if key == 81:   # left (fallback)
            editor.move_selected(-1, 0)
        if key == 82:   # up (fallback)
            editor.move_selected(0, -1)
        if key == 83:   # right (fallback)
            editor.move_selected(1, 0)
        if key == 84:   # down (fallback)
            editor.move_selected(0, 1)

        if key == 2424832:
            editor.move_selected(-1, 0)
        elif key == 2490368:
            editor.move_selected(0, -1)
        elif key == 2555904:
            editor.move_selected(1, 0)
        elif key == 2621440:
            editor.move_selected(0, 1)

    cv2.destroyAllWindows()

    if not save_requested:
        print("No save requested. Exiting without writing output.")
        return

    if args.out is None:
        out_name = f"refined_points_{args.set}.txt"
        out_path = os.path.join(os.path.dirname(__file__), out_name)
    else:
        out_path = os.path.abspath(args.out)

    save_points_txt(editor.points, out_path)
    print(f"Saved refined points to: {out_path}")
    print("Refined dictionary:")
    print("{")
    for pid in sorted(editor.points.keys()):
        x, y = editor.points[pid]
        print(f"    {pid}:({x},{y}),")
    print("}")


if __name__ == "__main__":
    main()
