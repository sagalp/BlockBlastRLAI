"""auto_calibrate.py
Automatically detect the 8×8 board and piece-slot positions from a screenshot
using colour / edge segmentation.  Outputs coordinates that can be pasted
into vision_parser.py.
"""

import cv2
import numpy as np
import sys


def find_board_by_colour(img: np.ndarray) -> tuple:
    """
    Detect the dark-blue board region and return (x, y, w, h).
    Uses HSV thresholding to isolate the board background.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Dark blue board background in HSV (tuned for blockblast.org)
    lower = np.array([90, 50, 40])
    upper = np.array([140, 255, 120])
    mask = cv2.inRange(hsv, lower, upper)

    # Morphological clean-up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Largest contour is likely the board
    board_cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(board_cnt)
    return x, y, w, h


def main(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load image:", image_path)
        sys.exit(1)

    board = find_board_by_colour(img)
    if board is None:
        print("Board not detected")
        sys.exit(1)

    x, y, w, h = board
    print(f"Detected board: x={x}, y={y}, w={w}, h={h}")
    print(f"   cell_size ~ {w // 8} (width)  or {h // 8} (height)")

    # Draw overlay
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # grid lines
    cell = w // 8
    for i in range(9):
        cx = x + i * cell
        cy = y + i * cell
        cv2.line(overlay, (cx, y), (cx, y + h), (0, 255, 0), 1)
        cv2.line(overlay, (x, cy), (x + w, cy), (0, 255, 0), 1)

    cv2.imshow("Auto Calibration", overlay)
    print("Press any key to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(r"C:\Users\lino8\Pictures\Screenshots\Screenshot (64).png")
