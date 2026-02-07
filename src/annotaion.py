import argparse
import os

import cv2


def parse_points(points_path):
    points = []
    with open(points_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.replace("\t", ",").replace(" ", ",").split(",") if p.strip()]
            if len(parts) < 2:
                continue
            if len(parts) >= 3:
                try:
                    pid = int(float(parts[0]))
                    x = float(parts[1])
                    y = float(parts[2])
                except ValueError:
                    continue
            else:
                pid = None
                try:
                    x = float(parts[0])
                    y = float(parts[1])
                except ValueError:
                    continue
            if x < 0 or y < 0:
                continue
            points.append((pid, int(round(x)), int(round(y))))
    return points


def annotate_image(image_path, points_path, output_path, radius, thickness, font_scale):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    points = parse_points(points_path)
    if not points:
        raise ValueError(f"No valid points found in: {points_path}")

    for pid, x, y in points:
        cv2.circle(img, (x, y), radius, (0, 255, 255), thickness, cv2.LINE_AA)
        label = str(pid) if pid is not None else f"{x},{y}"
        cv2.putText(
            img,
            label,
            (x + radius + 3, y - radius - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            label,
            (x + radius + 3, y - radius - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not cv2.imwrite(output_path, img):
        raise IOError(f"Could not write output image: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Annotate an image using points from a text file.")
    parser.add_argument(
        "--image",
        default=r"data\images\distorted_before\cam_1.jpg",
        help="Path to the image.",
    )
    parser.add_argument(
        "--points",
        default=r"data\txtfiles\points_cam1_org.txt",
        help="Path to the points text file.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output image path (default: <image>_annotated.jpg in same folder).",
    )
    parser.add_argument("--radius", type=int, default=6, help="Circle radius.")
    parser.add_argument("--thickness", type=int, default=2, help="Circle thickness.")
    parser.add_argument("--font-scale", type=float, default=0.7, help="Label font scale.")
    args = parser.parse_args()

    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.image)
        output_path = f"{base}_annotated{ext or '.jpg'}"

    annotate_image(
        image_path=args.image,
        points_path=args.points,
        output_path=output_path,
        radius=args.radius,
        thickness=args.thickness,
        font_scale=args.font_scale,
    )
    print(f"Saved annotated image to: {output_path}")


if __name__ == "__main__":
    main()
