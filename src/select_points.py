import argparse
import os

import cv2


def save_points_txt(points, output_path, start_index):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, (x, y) in enumerate(points, start=start_index):
            f.write(f"{i},{x},{y}\n")


def draw_points(base_img, points):
    img = base_img.copy()
    for i, (x, y) in enumerate(points, start=1):
        cv2.circle(img, (x, y), 5, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            img,
            str(i),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            str(i),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return img


def main():
    parser = argparse.ArgumentParser(
        description="Click points on an image and save to a txt file (id,x,y per line)."
    )
    parser.add_argument(
        "--image",
        default=r"filed.png",
        help="Path to the image.",
    )
    parser.add_argument(
        "--output",
        default=r"points_selected.txt",
        help="Output txt path.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="Start index for point IDs.",
    )
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    points = []
    window_name = "select_points"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    print("Controls:")
    print("  Left click  : add point")
    print("  Right click : undo last point")
    print("  u / z       : undo last point")
    print("  c           : clear all points")
    print("  s           : save txt")
    print("  q / esc     : quit")

    while True:
        display = draw_points(img, points)
        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            save_points_txt(points, args.output, args.start_index)
            print(f"Saved {len(points)} points to: {args.output}")
        elif key in (ord("u"), ord("z")):
            if points:
                points.pop()
        elif key == ord("c"):
            points.clear()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
