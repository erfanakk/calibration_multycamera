import argparse
import os

import cv2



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

def json_points_to_dict(points_json):
    return {int(pid): (int(xy[0]), int(xy[1])) for pid, xy in points_json.items()}


def validate_points(name, points, optional_ids=None):
    optional_ids = optional_ids or set()
    valid_ids = set(range(1, 26))
    required_ids = sorted(valid_ids - optional_ids)
    unexpected = sorted(set(points) - valid_ids)
    if unexpected:
        raise ValueError(f"{name} contains unexpected point ids: {unexpected}")
    missing = [i for i in required_ids if i not in points]
    if missing:
        raise ValueError(f"{name} is missing point ids: {missing}")


FIELD_POINTS = json_points_to_dict(MANUAL_POINTS_JSON["field"])
CAM2_POINTS = json_points_to_dict(MANUAL_POINTS_JSON["cam2"])
CAM1_POINTS = json_points_to_dict(MANUAL_POINTS_JSON["cam1"])

CAMERA_OPTIONAL_POINT_IDS = {8, 9, 22, 23}

validate_points("FIELD_POINTS", FIELD_POINTS)
validate_points("CAM2_POINTS", CAM2_POINTS, CAMERA_OPTIONAL_POINT_IDS)
validate_points("CAM1_POINTS", CAM1_POINTS, CAMERA_OPTIONAL_POINT_IDS)


def draw_points(image, points, radius, thickness, font_scale):
    for pid in sorted(points):
        x, y = points[pid]
        if x < 0 or y < 0:
            continue

        cv2.circle(image, (x, y), radius, (0, 255, 255), thickness, cv2.LINE_AA)
        cv2.putText(
            image,
            str(pid),
            (x + radius + 3, y - radius - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            str(pid),
            (x + radius + 3, y - radius - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return image


def annotate_and_save(image_path, points, output_image_path, radius, thickness, font_scale):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated = draw_points(img, points, radius, thickness, font_scale)
    ok = cv2.imwrite(output_image_path, annotated)
    if not ok:
        raise IOError(f"Could not write image: {output_image_path}")


def save_points_txt(points, txt_path):
    with open(txt_path, "w", encoding="utf-8") as f:
        for pid in sorted(points):
            x, y = points[pid]
            f.write(f"{pid},{x},{y}\n")


def output_image_name(prefix, image_path):
    _, ext = os.path.splitext(image_path)
    if not ext:
        ext = ".png"
    return f"{prefix}_annotated{ext}"


def main():
    parser = argparse.ArgumentParser(
        description="Annotate 3 images (field, cam1, cam2) with predefined points and save all outputs."
    )
    parser.add_argument("--field-image", default=r"filed_scaled.png", help="Path to field image.")
    parser.add_argument("--cam1-image", default=r"data\images\distorted\cam_1.png", help="Path to cam1 image.")
    parser.add_argument("--cam2-image", default=r"data\images\distorted\cam_2.png", help="Path to cam2 image.")
    parser.add_argument(
        "--output-dir",
        default=r"annotated_points",
        help="Folder where annotated images and txt files will be saved.",
    )
    parser.add_argument("--radius", type=int, default=8, help="Point circle radius.")
    parser.add_argument("--thickness", type=int, default=2, help="Point line thickness.")
    parser.add_argument("--font-scale", type=float, default=0.8, help="Point label font scale.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    jobs = [
        ("field", args.field_image, FIELD_POINTS),
        ("cam1", args.cam1_image, CAM1_POINTS),
        ("cam2", args.cam2_image, CAM2_POINTS),
    ]

    for name, image_path, points in jobs:
        out_img = os.path.join(args.output_dir, output_image_name(name, image_path))
        out_txt = os.path.join(args.output_dir, f"{name}_points.txt")

        annotate_and_save(
            image_path=image_path,
            points=points,
            output_image_path=out_img,
            radius=args.radius,
            thickness=args.thickness,
            font_scale=args.font_scale,
        )
        save_points_txt(points, out_txt)

        print(f"[OK] {name}:")
        print(f"  image -> {out_img}")
        print(f"  points -> {out_txt}")


if __name__ == "__main__":
    main()
