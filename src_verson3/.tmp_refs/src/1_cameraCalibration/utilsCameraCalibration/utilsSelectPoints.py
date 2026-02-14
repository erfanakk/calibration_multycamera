# utilsSelectPoints.py
import cv2
import json
import numpy as np

"""
Futsal version of utilsSelectPoints.py

Assumptions:
- World coordinate system is on the field plane (Z=0):
    X: along field length (left -> right)
    Y: along field width  (top  -> bottom)
    Z: up
- Field dimensions (meters):
    length = 45
    width  = 25
    penalty depth = 7
    goal box depth ("height") = 2   (into the field)
    goal box width = 3              (span along Y, centered)
- This file keeps the SAME interface as the original repo:
    points: dict[(px,py) -> status]  (used only for UI guidance overlay)
    worldPoints: dict[(X,Y,Z) -> (u,v)] placeholders for clicked image points
"""

# =========================
# 1) FIELD GEOMETRY (meters)
# =========================
FIELD_L = 45.0
FIELD_W = 25.0

PEN_D = 7.0                # penalty depth into the field
GOAL_D = 2.0               # goal box depth into the field  (user called "height")
GOAL_W = 3.0               # goal box width along Y (centered)

MID_X = FIELD_L / 2.0
MID_Y = FIELD_W / 2.0

# We need penalty "top/bottom" Y bounds.
# If you don't have exact futsal penalty rectangle markings, this is a practical choice:
# keep 7m margin from each side (like the original repo’s style).
PEN_Y_TOP = 7.0
PEN_Y_BOT = FIELD_W - 7.0

# Goal box is centered on the goal line:
GOAL_Y_TOP = (FIELD_W - GOAL_W) / 2.0
GOAL_Y_BOT = GOAL_Y_TOP + GOAL_W


# ===========================================
# 2) ORDERED NOTABLE WORLD POINTS (Z = 0)
#    (Matches the 1..25 numbering in your map)
# ===========================================
WORLD_POINTS_ORDER = [
    (0.0,      0.0,      0.0),  # 1  top-left corner
    (0.0,      PEN_Y_TOP, 0.0),  # 2  left penalty top on goal line side
    (PEN_D,    PEN_Y_TOP, 0.0),  # 3  left penalty inner top
    (PEN_D,    MID_Y,     0.0),  # 4  left penalty inner mid
    (PEN_D,    PEN_Y_BOT, 0.0),  # 5  left penalty inner bottom
    (0.0,      PEN_Y_BOT, 0.0),  # 6  left penalty bottom on goal line side

    (GOAL_D,   GOAL_Y_TOP, 0.0), # 7  left goal box inner top
    (0.0,      GOAL_Y_TOP, 0.0), # 8  left goal line top
    (0.0,      GOAL_Y_BOT, 0.0), # 9  left goal line bottom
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
    (FIELD_L,         GOAL_Y_BOT,  0.0), # 22 right goal line bottom
    (FIELD_L,         GOAL_Y_TOP,  0.0), # 23 right goal line top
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
COURT_MARGIN_X = 131
COURT_MARGIN_Y = 125
COURT_INNER_W  = 1067
COURT_INNER_H  = 635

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
_used = set()
_ordered_overlay_points = []
for (X, Y, _Z) in WORLD_POINTS_ORDER:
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
    # Example: camera 1 bottom-right outside the field, camera 2 top-left outside the field
    1: [FIELD_L + 0.5, FIELD_W + 0.5, 6.0],
    2: [-0.5, -0.5, 6.0],
}

camera_coordinates_visual = {
    1: [COURT_MARGIN_X + COURT_INNER_W + 20, COURT_MARGIN_Y + COURT_INNER_H + 20],  # bottom-right-ish
    2: [COURT_MARGIN_X - 20, COURT_MARGIN_Y - 20],                                  # top-left-ish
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
