# utilsSelectPoints.py
import cv2
import json
import numpy as np
import os
import sys

"""
Futsal version of utilsSelectPoints.py

Assumptions:
- World coordinate system is on the field plane (Z=0):
    X: along field length (left -> right)
    Y: along field width  (top  -> bottom)
    Z: up
- Field dimensions (meters):
    length = 44
    width  = 23.3
    penalty depth = 6.7
    penalty width = 11.8
    goal box width = 4.5
    goal box depth = unknown (set to 0.0 by default)
- This file keeps the SAME interface as the original repo:
    points: dict[(px,py) -> status]  (used only for UI guidance overlay)
    worldPoints: dict[(X,Y,Z) -> (u,v)] placeholders for clicked image points
"""

# =========================
# 1) FIELD GEOMETRY (meters)
# =========================
FIELD_L = 42.0
FIELD_W = 23.3

PEN_D = 6.7                # penalty depth into the field
PEN_W = 11.7               # penalty width along Y (span on goal line)
GOAL_D = 0.0               # goal box depth into the field (unknown -> set to 0.0)
GOAL_W = 4.5               # goal box width along Y (centered)

MID_X = FIELD_L / 2.0
MID_Y = FIELD_W / 2.0

# Penalty area top/bottom Y bounds based on measured width.
PEN_Y_TOP = (FIELD_W - PEN_W) / 2.0
PEN_Y_BOT = PEN_Y_TOP + PEN_W

# Goal box is centered on the goal line:
GOAL_Y_TOP = (FIELD_W - GOAL_W) / 2.0
GOAL_Y_BOT = GOAL_Y_TOP + GOAL_W


REMOVED_POINT_IDS = set()
# Goal-top points. Used for 3D extrinsics only; excluded from floor homography.
GOAL_TOP_HEIGHT_M = 2.1

# Edges to draw for annotation preview (point ids)
ANNOTATION_EDGE_PAIRS = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 11),
    (2, 7), (7, 10), (10, 6),
    (1, 14), (14, 15),
    (14, 13), (13, 12),
    (11, 12), (12, 25),
    (15, 16), (16, 24), (24, 21), (21, 20), (20, 25),
    (16, 17), (17, 18), (18, 19), (19, 20),
]



MANUAL_POINTS_JSON = {
    "cam2": {
        "1": [-1, -1],
        "2": [3391, 1572],
        "3": [1886, 1001],
        "4": [2609, 569],
        "5": [2959, 370],
        "6": [3725, 586],
        "7": [3593, 1061],
        "10": [3686, 734],
        "11": [3751, 427],
        "12": [2057, 122],
        "13": [1294, 374],
        "14": [278, 886],
        "15": [170, 629],
        "16": [418, 482],
        "17": [490, 506],
        "18": [823, 346],
        "19": [1135, 216],
        "20": [979, 216],
        "21": [787, 293],
        "24": [590, 391],
        "25": [1229, 134],
    },
    "cam1": {
        "1": [1306, 230],
        "2": [1037, 305],
        "3": [1202, 322],
        "4": [874, 427],
        "5": [538, 545],
        "6": [461, 499],
        "7": [862, 348],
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



# ===========================================
# 2) ORDERED NOTABLE WORLD POINTS
#    (Matches the 1..25 numbering in your map)
#    - Most points are on the field plane (Z=0)
#    - Goal top corners (8, 9, 22, 23) are at Z=2.1m
# ===========================================
WORLD_POINTS_ORDER = [
    (0.0,      0.0,      0.0),  # 1  top-left corner
    (0.0,      PEN_Y_TOP, 0.0),  # 2  left penalty top on goal line side
    (PEN_D,    PEN_Y_TOP, 0.0),  # 3  left penalty inner top
    (PEN_D,    MID_Y,     0.0),  # 4  left penalty inner mid
    (PEN_D,    PEN_Y_BOT, 0.0),  # 5  left penalty inner bottom
    (0.0,      PEN_Y_BOT, 0.0),  # 6  left penalty bottom on goal line side

    (GOAL_D,   GOAL_Y_TOP, 0.0), # 7  left goal box inner top
    (0.0,      GOAL_Y_TOP, GOAL_TOP_HEIGHT_M), # 8  left goal line top
    (0.0,      GOAL_Y_BOT, GOAL_TOP_HEIGHT_M), # 9  left goal line bottom
    (GOAL_D,   GOAL_Y_BOT, 0.0), # 10 left goal box inner bottom

    (0.0,      FIELD_W,    0.0), # 11 bottom-left corner
    (MID_X,    FIELD_W,    0.0), # 12 bottom-mid
    (MID_X,    MID_Y,      0.0), # 13 center
    (MID_X,    0.0,        0.0), # 14 top-mid
    (FIELD_L,  0.0,        0.0), # 15 top-right corner

    (FIELD_L,  PEN_Y_TOP,  0.0), # 16 right penalty top on goal line side
    (FIELD_L - PEN_D, PEN_Y_TOP, 0.0), # 17 right penalty inner top
    (FIELD_L - PEN_D, MID_Y,     0.0), # 18 right penalty inner mid
    (FIELD_L - PEN_D, PEN_Y_BOT, 0.0), # 19 right penalty inner bottom
    (FIELD_L,  PEN_Y_BOT,  0.0), # 20 right penalty bottom on goal line side

    (FIELD_L - GOAL_D, GOAL_Y_BOT, 0.0), # 21 right goal box inner bottom
    (FIELD_L,         GOAL_Y_BOT,  GOAL_TOP_HEIGHT_M), # 22 right goal line bottom
    (FIELD_L,         GOAL_Y_TOP,  GOAL_TOP_HEIGHT_M), # 23 right goal line top
    (FIELD_L - GOAL_D, GOAL_Y_TOP, 0.0), # 24 right goal box inner top

    (FIELD_L,  FIELD_W,   0.0),  # 25 bottom-right corner
]


# ======================================
# 3) UI OVERLAY POINTS (pixels on court image)
#    These are ONLY for the small overlay guidance.
#    We generate them from world coords with a simple linear mapping.
#
#    IMPORTANT:
#    Your PATH_COURT image must approximately match this layout:
#    - Top-left of playable field corresponds to WORLD (0,0)
#    - Bottom-right corresponds to WORLD (FIELD_L, FIELD_W)
#    If your court image differs, adjust the margins/inner sizes below.
# ======================================
# Choose a "virtual" rectangle inside the court image where the field is drawn.
# This mimics the original repo style (points around x≈75..745, y≈75..425).
# New scaled field image: 1m margin, 40 px per meter
COURT_MARGIN_X = 40
COURT_MARGIN_Y = 40
COURT_INNER_W  = 1760
COURT_INNER_H  = 932

def _world_to_court_px(X, Y):
    sx = COURT_INNER_W / FIELD_L
    sy = COURT_INNER_H / FIELD_W
    px = int(round(COURT_MARGIN_X + X * sx))
    py = int(round(COURT_MARGIN_Y + Y * sy))
    return px, py

def _make_unique_px(pt, used):
    x, y = pt
    # avoid duplicate dict keys due to rounding collisions
    while (x, y) in used:
        x += 1
    used.add((x, y))
    return (x, y)

# Ordered overlay points (pixel tuples) used by selectPoints.py UI
# If MANUAL_POINTS_JSON["field"] is provided, those points take priority.
_used = set()
_ordered_overlay_points = []
_manual_field_points = MANUAL_POINTS_JSON.get("field", {})
for idx, (X, Y, _Z) in enumerate(WORLD_POINTS_ORDER, start=1):
    manual_pt = _manual_field_points.get(str(idx))
    if (
        isinstance(manual_pt, (list, tuple))
        and len(manual_pt) == 2
        and manual_pt[0] >= 0
        and manual_pt[1] >= 0
    ):
        px = (int(manual_pt[0]), int(manual_pt[1]))
    else:
        px = _world_to_court_px(X, Y)
    px = _make_unique_px(px, _used)
    _ordered_overlay_points.append(px)

# Notable points of the court image (status: 0=to select, 1=selected, 2=skipped)
# The INSERTION ORDER here matters (Python keeps dict order).
points = {pt: 0 for pt in _ordered_overlay_points}


# ==========================================
# 4) Placeholder mapping: world -> image click
#    Filled by selectPoints.py in the same order
# ==========================================
worldPoints = {wp: () for wp in WORLD_POINTS_ORDER}


# ==========================================
# 5) Camera positions (ONLY for visualization legend)
#    Put your real camera coordinates if you know them.
#    If unknown, keep approximate.
# ==========================================
camera_coordinates_real_world = {
    1: [FIELD_L + 0.5, FIELD_W + 0.5, 7.15],
    2: [-0.5, -0.5, 7.15],
}

camera_coordinates_visual = {
    cam_id: _world_to_court_px(coords[0], coords[1])
    for cam_id, coords in camera_coordinates_real_world.items()
}


def add_legend(image, width_court, rightCameraFlag):
    """
    Adds a legend to the image with descriptive labels for points and camera position.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    color_text = (255, 255, 255)
    thickness_text = 2
    first_y_offset = 20
    y_offset = 40

    x_offset = image.shape[1] - width_court - 400 if rightCameraFlag else width_court + 80

    legend_items = [
        {"text": "Corner to select", "color": (0, 170, 255)},
        {"text": "Corner already selected", "color": (0, 255, 0)},
        {"text": "Corner skipped", "color": (255, 0, 0)},
        {"text": "Position of camera", "color": (139, 139, 0)}
    ]

    for i, item in enumerate(legend_items):
        y_position = (i + 1) * y_offset + first_y_offset
        cv2.circle(image, (x_offset, y_position), 13, item["color"], -1)
        cv2.putText(
            image, item["text"], (x_offset + 30, y_position + 5),
            font, font_scale, color_text, thickness_text
        )

    return image


def update_json_file(camera_number, world_image_coordinates, file_name):
    """
    Updates or creates a JSON file with the selected points for a specified camera.

    JSON format matches the repo:
    {
      "1": {
        "camera_coordinates": [...],
        "points": [
          {"world_coordinate":[...], "image_coordinate":[...]}
        ]
      }
    }
    """
    try:
        with open(file_name, 'r') as json_file:
            data = json.load(json_file)
    except FileNotFoundError:
        data = {}

    camera_data = {
        "camera_coordinates": camera_coordinates_real_world.get(camera_number, []),
        "points": [
            {
                "world_coordinate": list(world_coord),
                "image_coordinate": list(image_coord)
            }
            for world_coord, image_coord in world_image_coordinates.items()
        ]
    }
    data[str(camera_number)] = camera_data

    with open(file_name, 'w') as json_file:
        json.dump(data, json_file, indent=4)

    print(f"Data for camera {camera_number} updated successfully in {file_name}")


def unify_images(img1, img2, rightCameraFlag):
    """
    Merges a court image (img2) onto a frame image (img1),
    aligning to the left or right based on the camera position.
    """
    _, width1, _ = img1.shape
    scale_factor = 0.15
    new_width = int(width1 * scale_factor)
    aspect_ratio = img2.shape[1] / img2.shape[0]
    new_height = int(new_width / aspect_ratio)
    img2_resized = cv2.resize(img2, (new_width, new_height))

    rows, cols, _ = img2_resized.shape
    x_margin = 50
    y_offset = 50

    x_offset = width1 - cols - x_margin if rightCameraFlag else x_margin
    roi = img1[y_offset:y_offset + rows, x_offset:x_offset + cols]

    img2gray = cv2.cvtColor(img2_resized, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(img2gray, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)

    img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
    img2_fg = cv2.bitwise_and(img2_resized, img2_resized, mask=mask)
    dst = cv2.add(img1_bg, img2_fg)
    img1[y_offset:y_offset + rows, x_offset:x_offset + cols] = dst

    img1 = add_legend(img1, cols, rightCameraFlag)
    return img1


def _world_distance(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return float(np.sqrt(dx * dx + dy * dy + dz * dz))


def draw_world_points_overlay(court_img, distance_mode="pairwise", draw_text=True):
    """
    Draws world points with numbering and distance labels on the court image.

    distance_mode:
        - "pairwise": all pairwise distances (very busy)
        - "sequential": distances between consecutive points
        - "field": only outer field edges (corners)
        - "annotation": custom edges used for annotation preview
    """
    overlay = court_img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    point_color = (0, 255, 0)
    line_color = (255, 255, 255)
    text_color = (0, 255, 255)
    number_color = (0, 255, 0)

    ordered_px = list(_ordered_overlay_points)
    ordered_world = list(WORLD_POINTS_ORDER)
    n = len(ordered_world)

    annotation_ids = set()
    if distance_mode == "annotation":
        for a, b in ANNOTATION_EDGE_PAIRS:
            annotation_ids.add(a)
            annotation_ids.add(b)

    # Draw points and their indices
    for idx, (px, py) in enumerate(ordered_px, start=1):
        if idx in REMOVED_POINT_IDS:
            continue
        if distance_mode == "annotation" and idx not in annotation_ids:
            continue
        cv2.circle(overlay, (px, py), 6, point_color, -1)
        cv2.putText(overlay, str(idx), (px + 8, py - 8), font, 0.6, number_color, 2, cv2.LINE_AA)

    def _draw_distance(i, j):
        if (i + 1) in REMOVED_POINT_IDS or (j + 1) in REMOVED_POINT_IDS:
            return
        pa = ordered_px[i]
        pb = ordered_px[j]
        cv2.line(overlay, pa, pb, line_color, 1, cv2.LINE_AA)
        if draw_text:
            dist = _world_distance(ordered_world[i], ordered_world[j])
            mx = int((pa[0] + pb[0]) / 2)
            my = int((pa[1] + pb[1]) / 2)
            if distance_mode == "annotation":
                label = f"{dist:.2f}m"
            else:
                label = f"{dist:.2f}m"
            cv2.putText(overlay, label, (mx + 4, my - 4), font, 0.4, text_color, 1, cv2.LINE_AA)

    if distance_mode == "pairwise":
        for i in range(n):
            for j in range(i + 1, n):
                _draw_distance(i, j)
    elif distance_mode == "field":
        # Outer field rectangle only: 1 -> 11 -> 25 -> 15 -> 1
        field_order = [0, 10, 24, 14, 0]  # 0-based indices
        for i in range(len(field_order) - 1):
            _draw_distance(field_order[i], field_order[i + 1])
    elif distance_mode == "annotation":
        for a, b in ANNOTATION_EDGE_PAIRS:
            _draw_distance(a - 1, b - 1)
    else:
        for i in range(n - 1):
            _draw_distance(i, i + 1)

    return overlay


if __name__ == "__main__":
    current_path = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_path, os.pardir, os.pardir))
    if src_path not in sys.path:
        sys.path.append(src_path)

    from utils.config import PATH_COURT, PATH_FRAME_SAMPLES_CALIBRATION

    court_img = cv2.imread(PATH_COURT)
    if court_img is None:
        raise FileNotFoundError(f"Cannot read PATH_COURT: {PATH_COURT} | exists={os.path.exists(PATH_COURT)}")

    distance_mode = "annotation"
    overlay = draw_world_points_overlay(court_img, distance_mode=distance_mode, draw_text=True)

    output_dir = os.path.join(PATH_FRAME_SAMPLES_CALIBRATION, "world_points_overlay")
    os.makedirs(output_dir, exist_ok=True)
    suffix = distance_mode
    output_path = os.path.join(output_dir, f"world_points_{suffix}.png")
    cv2.imwrite(output_path, overlay)

    cv2.imshow("World Points Overlay", overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
