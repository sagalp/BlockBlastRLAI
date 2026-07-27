"""
vision_debug.py
===============
Helper script to visualise what the vision parser sees, using an offline
screenshot.  Run this *before* running the live parser to verify board and
piece coordinates.
"""

import cv2
import numpy as np
import sys

# ---------------------------------------------------------------------------
# Adjustable parameters (tweak these and re-run until the overlays look right)
# ---------------------------------------------------------------------------
BOARD_X0 = 688
BOARD_Y0 = 256
BOARD_W = 512
BOARD_H = 512
CELL_SIZE = 64

PIECES_Y0 = 820
PIECE_SLOT_WIDTH = 160
PIECE_SLOT_GAP = 40
PIECES_X0 = 680

# ---------------------------------------------------------------------------

def main(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load image:", image_path)
        sys.exit(1)

    overlay = img.copy()

    # Draw board grid
    for r in range(9):
        y = BOARD_Y0 + r * CELL_SIZE
        cv2.line(overlay, (BOARD_X0, y), (BOARD_X0 + BOARD_W, y), (0, 255, 0), 1)
    for c in range(9):
        x = BOARD_X0 + c * CELL_SIZE
        cv2.line(overlay, (x, BOARD_Y0), (x, BOARD_Y0 + BOARD_H), (0, 255, 0), 1)

    # Draw piece slot rectangles
    for i in range(3):
        x0 = PIECES_X0 + i * (PIECE_SLOT_WIDTH + PIECE_SLOT_GAP)
        y0 = PIECES_Y0
        x1 = x0 + PIECE_SLOT_WIDTH
        y1 = y0 + PIECE_SLOT_WIDTH
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cv2.putText(overlay, f"slot {i}", (x0 + 5, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

    # Crop and inspect central pixel of first few board cells
    for r in range(2):
        for c in range(2):
            cx = BOARD_X0 + c * CELL_SIZE + CELL_SIZE // 2
            cy = BOARD_Y0 + r * CELL_SIZE + CELL_SIZE // 2
            bgr = img[cy, cx]
            print(f"Cell ({r},{c}) centre BGR: {bgr}")
            # draw a small marker
            cv2.circle(overlay, (cx, cy), 3, (255, 0, 0), -1)

    # Show overlay
    cv2.imshow("Vision Debug - Board & Piece Slots", overlay)
    print("Press any key in the image window to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    path = r"C:\Users\lino8\Pictures\Screenshots\Screenshot (64).png"
    main(path)
