import os
import json

# Paste YOUR DATA here
CAM1 = {
    1:(1083,201), 2:(844,319), 3:(1005,306), 4:(698,474), 5:(394,668),
    6:(319,636), 7:(674,408), 8:(646,303), 9:(443,418), 10:(476,529),
    11:(84,812), 12:(258,1116), 13:(1191,492), 14:(1921,148), 15:(3632,366),
    16:(3609,559), 17:(2841,384), 18:(2509,660), 19:(1889,1186), 20:(3310,1657),
    21:(3481,1134), 22:(3527,723), 23:(3583,426), 24:(3575,752), 25:(-1,-1),
}

CAM2 = {
    1:(-1,-1), 2:(3283,1823), 3:(1789,1222), 4:(2521,817), 5:(2893,614),
    6:(3668,820), 7:(3508,1326), 8:(3602,871), 9:(3669,639), 10:(3620,989),
    11:(3705,670), 12:(2007,338), 13:(1225,550), 14:(208,979), 15:(112,710),
    16:(366,587), 17:(431,616), 18:(759,487), 19:(1080,378), 20:(923,375),
    21:(749,434), 22:(738,319), 23:(522,396), 24:(539,515), 25:(1179,299),
}

# Your REAL WORLD points (keep exactly as you defined)
WORLD = {
    1:(0,0,0), 2:(0,7,0), 3:(7,7,0), 4:(7,12.75,0), 5:(7,18.5,0),
    6:(0,18.5,0), 7:(0,10.5,0), 8:(0,10.5,2.2), 9:(0,15,2.2), 10:(0,15,0),
    11:(0,25.5,0), 12:(22.5,25.5,0), 13:(22.5,12.75,0), 14:(22.5,0,0),
    15:(45,0,0), 16:(45,7,0), 17:(38,7,0), 18:(38,12.75,0), 19:(38,18.5,0),
    20:(45,18.5,0), 21:(45,15,0), 22:(45,15,2.2), 23:(45,10.5,2.2),
    24:(45,10.5,0), 25:(45,25.5,0),
}

# Where to save (matches your config path)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_JSON = os.path.join(REPO_ROOT,"src" ,"data", "json", "world_points_all_cameras_distorted.json")


def build_camera_entry(cam_points):
    pts = []
    for pid in sorted(cam_points.keys()):
        u, v = cam_points[pid]
        if u < 0 or v < 0:
            continue
        X, Y, Z = WORLD[pid]
        pts.append({
            "world_coordinate": [float(X), float(Y), float(Z)],
            "image_coordinate": [int(u), int(v)],
        })
    return {
        "camera_coordinates": [],   # optional (not needed for solvePnP)
        "points": pts
    }


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    data = {
        "1": build_camera_entry(CAM1),
        "2": build_camera_entry(CAM2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(data, f, indent=4)

    print("Wrote:", OUT_JSON)
    print("Cam1 points:", len(data["1"]["points"]))
    print("Cam2 points:", len(data["2"]["points"]))
