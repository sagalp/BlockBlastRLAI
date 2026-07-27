"""
vision_parser.py
================
Milestone 4: Computer Vision State Parser for Block Blast.
"""

from __future__ import annotations

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Geometry -- from auto-calibration (1920x1080, maximised browser)
# ---------------------------------------------------------------------------
_BOARD_X0 = 521
_BOARD_Y0 = 253
_BOARD_SIZE = 328          # width / height  (~ CELL_SIZE * 8)
_CELL_SIZE = 41

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_screen_state() -> dict:
    """Capture screen and return observation dict matching the gym space."""
    screenshot = capture_screen()
    board = parse_board(screenshot)
    pieces = parse_pieces(screenshot)
    return {"board": board, "pieces": pieces}


def capture_screen() -> np.ndarray:
    import mss
    with mss.mss() as sct:
        img = np.array(sct.grab(sct.monitors[1]))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


# ---------------------------------------------------------------------------
# Board parsing
# ---------------------------------------------------------------------------

def parse_board(img: np.ndarray) -> np.ndarray:
    """
    Returns 8x8 int8 array: 0 = empty, 1 = filled.
    Uses a reference colour derived from the four corner cells (which are
    guaranteed to be empty board background).
    """
    board_img = img[_BOARD_Y0 : _BOARD_Y0 + _BOARD_SIZE,
                    _BOARD_X0 : _BOARD_X0 + _BOARD_SIZE]

    # Determine empty-cell colour from the four corners of the board image
    corners = np.array([
        board_img[3, 3], board_img[3, _BOARD_SIZE - 4],
        board_img[_BOARD_SIZE - 4, 3], board_img[_BOARD_SIZE - 4, _BOARD_SIZE - 4]
    ], dtype=np.float32)
    empty_mean = np.mean(corners, axis=0)
    std = np.std(corners, axis=0)
    threshold = 2.0 * np.max(std) + 8.0   # guard against noisy screenshots

    board = np.zeros((8, 8), dtype=np.int8)
    margin = max(_CELL_SIZE // 5, 2)
    for r in range(8):
        for c in range(8):
            x0 = c * _CELL_SIZE + margin
            y0 = r * _CELL_SIZE + margin
            x1 = (c + 1) * _CELL_SIZE - margin
            y1 = (r + 1) * _CELL_SIZE - margin
            cell = board_img[y0:y1, x0:x1]
            cell_mean = np.mean(cell, axis=(0, 1))
            diff = np.linalg.norm(cell_mean - empty_mean)
            board[r, c] = 1 if diff > threshold else 0
    return board


# ---------------------------------------------------------------------------
# Piece-slot parsing (full ROI below board)
# ---------------------------------------------------------------------------

def parse_pieces(img: np.ndarray) -> np.ndarray:
    """
    Detect up to 3 piece slots appearing anywhere below the board.
    Returns a (3, 81) flattened int8 array.
    """
    h, w = img.shape[:2]
    roi = img[_BOARD_Y0 + _BOARD_SIZE + 5 : h, 0:w]
    if roi.size == 0:
        return np.zeros((3, 81), dtype=np.int8)

    # Background mask -- isolate piece pixels
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_bg = np.array([85, 30, 40])
    upper_bg = np.array([145, 255, 130])
    bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
    piece_mask = cv2.bitwise_not(bg_mask)

    # Clean noise
    kernel = np.ones((3, 3), np.uint8)
    piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_OPEN, kernel)
    piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_CLOSE, kernel)

    # Connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        piece_mask, connectivity=8
    )

    # Keep plausible pieces
    candidates = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 100 and stats[i, cv2.CC_STAT_HEIGHT] > 10:
            candidates.append(i)

    # Left-to-right order
    candidates.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])

    pieces = np.zeros((3, 81), dtype=np.int8)
    for idx, comp in enumerate(candidates[:3]):
        x = stats[comp, cv2.CC_STAT_LEFT]
        y = stats[comp, cv2.CC_STAT_TOP]
        w_c = stats[comp, cv2.CC_STAT_WIDTH]
        h_c = stats[comp, cv2.CC_STAT_HEIGHT]
        comp_mask = (labels == comp).astype(np.uint8)
        grid = _mask_to_grid(comp_mask[y:y+h_c, x:x+w_c])
        pieces[idx, :grid.size] = grid.flatten()
    return pieces


def _mask_to_grid(mask: np.ndarray) -> np.ndarray:
    """Convert a binary mask of a piece into a shape grid."""
    h, w = mask.shape
    cell = _CELL_SIZE
    rows = min(max(round(h / cell), 1), 5)
    cols = min(max(round(w / cell), 1), 5)
    grid = np.zeros((rows, cols), dtype=np.int8)
    for r in range(rows):
        for c in range(cols):
            cy = int((r + 0.5) * (h / rows))
            cx = int((c + 0.5) * (w / cols))
            if 0 <= cy < h and 0 <= cx < w:
                grid[r, c] = 1 if mask[cy, cx] > 0 else 0
    return grid


# ---------------------------------------------------------------------------
# Debug / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    test_path = r"C:\Users\lino8\Pictures\Screenshots\Screenshot (64).png"
    test_img = cv2.imread(test_path)
    if test_img is None:
        print("Could not load image.")
        sys.exit(1)

    board = parse_board(test_img)
    print("Parsed board:")
    for row in board:
        print(" ".join(str(v) for v in row))

    pieces = parse_pieces(test_img)
    print("\nParsed piece shapes (3, 81):")
    print(pieces)
