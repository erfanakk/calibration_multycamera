import os, json

# ====== YOUR PIXELS (by ID) ======
CAM1 = {
    1:(1306,230), 2:(1037,305), 3:(1202,322), 4:(874,427), 5:(538,545),
    6:(461,499), 7:(862,348), 8:(845,240), 9:(631,314), 10:(643,420),
    11:(204,614), 12:(317,967), 13:(1363,545), 14:(2131,331), 15:(3773,811),
    16:(3720,996), 17:(3000,720), 18:(2635,941), 19:(1930,1363), 20:(3240,2030),
    21:(3497,1550), 22:(3612,1150), 23:(3718,859), 24:(3655,1169), 25:(-1,-1)
}

CAM2 = {
    1:(-1,-1), 2:(3391,1572), 3:(1886,1001), 4:(2609,569), 5:(2959,370),
    6:(3725,586), 7:(3593,1061), 8:(3662,624), 9:(3713,398), 10:(3686,734),
    11:(3751,427), 12:(2057,122), 13:(1294,374), 14:(278,886), 15:(170,629),
    16:(418,482), 17:(490,506), 18:(823,346), 19:(1135,216), 20:(979,216),
    21:(787,293), 22:(785,187), 23:(576,276), 24:(590,391), 25:(1229,134)
}

# Court image pixels (virtual camera 0), by the same point IDs.
COURT = {
    1:(131,125), 2:(132,271), 3:(264,271), 4:(262,434), 5:(264,620),
    6:(132,621), 7:(132,346), 8:(44,346), 9:(44,519), 10:(133,518),
    11:(132,760), 12:(647,759), 13:(648,409), 14:(647,123), 15:(1197,124),
    16:(1198,264), 17:(1065,264), 18:(1063,414), 19:(1066,616), 20:(1197,616),
    21:(1196,519), 22:(1290,520), 23:(1288,349), 24:(1198,346), 25:(1197,761),
}

# ====== WORLD POINTS (by ID) ======
# Keep width at 25.5 if this matches your line model.
# Keep goal top Z at the real value from your setup (2.0 for futsal).
GOAL_TOP_Z = 2.0
WORLD = {
    1:(0,0,0),
    2:(0,7,0),
    3:(7,7,0),
    4:(7,12.75,0),
    5:(7,18.5,0),
    6:(0,18.5,0),

    # Ground goal corners (keep for now)
    7:(0,10.5,0),
    10:(0,15,0),

    11:(0,25.5,0),
    12:(22.5,25.5,0),
    13:(22.5,12.75,0),
    14:(22.5,0,0),

    15:(45,0,0),
    16:(45,7,0),
    17:(38,7,0),
    18:(38,12.75,0),
    19:(38,18.5,0),
    20:(45,18.5,0),

    21:(45,15,0),
    24:(45,10.5,0),

    25:(45,25.5,0),

    8:(0,10.5,GOAL_TOP_Z),
    9:(0,15,GOAL_TOP_Z),
    22:(45,15,GOAL_TOP_Z),
    23:(45,10.5,GOAL_TOP_Z),
}

# For stable Phase-1, keep goal-top points excluded by default.
INCLUDE_GOAL_TOP_POINTS = False
EXCLUDE_IDS = set() if INCLUDE_GOAL_TOP_POINTS else {8, 9, 22, 23}


def build_camera_entry(cam_points):
    pts = []
    for pid in sorted(cam_points.keys()):
        if pid in EXCLUDE_IDS:
            continue
        u, v = cam_points[pid]
        if u < 0 or v < 0:
            continue
        if pid not in WORLD:
            continue
        X, Y, Z = WORLD[pid]
        pts.append({
            "id": int(pid),
            "world_coordinate": [float(X), float(Y), float(Z)],
            "image_coordinate": [int(u), int(v)],
        })
    return {"camera_coordinates": [], "points": pts}


def build_field_corners_from_world():
    """
    Build unique ground-plane field corners from WORLD (z == 0), sorted by X then Y.
    """
    ground_points = {
        (float(x), float(y), float(z))
        for x, y, z in WORLD.values()
        if float(z) == 0.0
    }
    ordered = sorted(ground_points, key=lambda p: (p[0], p[1], p[2]))
    return [[x, y, z] for x, y, z in ordered]


def sync_camera_positions_json(camera_positions_path, field_corners):
    """
    Update camera_positions.json field_corners while preserving existing camera pose data.
    """
    payload = {}
    if os.path.exists(camera_positions_path):
        try:
            with open(camera_positions_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, json.JSONDecodeError):
            payload = {}

    payload["camera_positions"] = payload.get("camera_positions", {})
    payload["camera_directions"] = payload.get("camera_directions", {})
    payload["field_corners"] = field_corners

    with open(camera_positions_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


if __name__ == "__main__":
    # repo root is .../src, and your config expects src/data/...
    SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_json = os.path.join(SRC_ROOT, "data", "json", "world_points_all_cameras_distorted.json")
    camera_positions_json = os.path.join(SRC_ROOT, "data", "camera_positions.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    data = {
        "0": build_camera_entry(COURT),
        "1": build_camera_entry(CAM1),
        "2": build_camera_entry(CAM2),
    }
    field_corners = build_field_corners_from_world()
    with open(out_json, "w") as f:
        json.dump(data, f, indent=4)
    sync_camera_positions_json(camera_positions_json, field_corners)

    print("Wrote:", out_json)
    print("Wrote:", camera_positions_json)
    print("Field corners:", len(field_corners))
    print("Cam0 (court) points:", len(data["0"]["points"]))
    print("Cam1 points:", len(data["1"]["points"]))
    print("Cam2 points:", len(data["2"]["points"]))
