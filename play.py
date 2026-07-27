"""
play.py
=======
Milestone 5: Live Inference Loop for Block Blast.

Connects the trained MaskablePPO model to the live game via:
  1. OpenCV screen capture (vision_parser.capture_screen)
  2. Maskable action selection (model.predict with action_masks)
  3. PyAutoGUI drag-and-drop execution

Usage:
    python play.py --model block_blast_ppo.zip
"""

from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

import numpy as np
import pyautogui
from sb3_contrib import MaskablePPO

from vision_parser import capture_screen, parse_board, parse_pieces
from block_blast_env.env import BlockBlastEnv, PIECE_DEFS

# ---------------------------------------------------------------------------
# Geometry config (must match the calibrated values in vision_parser.py)
# ---------------------------------------------------------------------------
_BOARD_X0 = 521
_BOARD_Y0 = 253
_CELL_SIZE = 41

# Piece slot centres (estimated -- only used for the drag-origin)
# In a real game the slots are below the board, but the exact x depends on
# how many pieces are left.  We compute the origin on-the-fly by locating
# the piece mask in the lower screen region.

# PyAutoGUI safety
pyautogui.FAILSAFE = True   # move mouse to top-left corner to abort


def _match_piece_to_def(flat: np.ndarray) -> "np.ndarray | None":
    """
    Match a flattened (81,) piece vector to the nearest entry in PIECE_DEFS
    using L1 distance.  This recovers the true bounding-box shape from a
    (potentially noisy) vision observation.
    """
    if flat.sum() == 0:
        return None
    best_shape = None
    best_dist = float("inf")
    for shape in PIECE_DEFS:
        template = np.zeros(81, dtype=np.float32)
        template[: shape.size] = shape.flatten()
        dist = float(np.sum(np.abs(flat.astype(np.float32) - template)))
        if dist < best_dist:
            best_dist = dist
            best_shape = shape
    return best_shape.copy() if best_shape is not None else None


def get_action_mask_from_state(obs: dict) -> np.ndarray:
    """
    Reconstruct a valid action mask from the parsed board + pieces.
    Each slot in obs["pieces"] (shape 3×81) is matched to the nearest
    known piece definition so we get accurate bounding boxes for
    collision checking.
    """
    env = BlockBlastEnv()
    env.reset()
    env._board = obs["board"].copy().astype(np.int8)
    pieces = []
    used = []
    for i in range(3):
        matched = _match_piece_to_def(obs["pieces"][i])
        # Use a 1x1 dummy for absent slots; mark them as used so they
        # are skipped by get_action_mask.
        pieces.append(matched if matched is not None else np.zeros((1, 1), dtype=np.int8))
        used.append(matched is None)
    env._pieces = pieces
    env._used = used
    return env.get_action_mask()


def get_piece_slot_centres(img: np.ndarray) -> list:
    """
    Detect the x-centres of the active piece slots in the lower region of
    the screen.  Returns a list of (x, y) screen coordinates for each slot.
    """
    import cv2
    h, w = img.shape[:2]
    roi = img[_BOARD_Y0 + 328 + 5 : h, 0:w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_bg = np.array([85, 30, 40])
    upper_bg = np.array([145, 255, 130])
    bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
    piece_mask = cv2.bitwise_not(bg_mask)
    kernel = np.ones((3, 3), np.uint8)
    piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_OPEN, kernel)
    piece_mask = cv2.morphologyEx(piece_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        piece_mask, connectivity=8
    )
    candidates = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 100 and stats[i, cv2.CC_STAT_HEIGHT] > 10:
            candidates.append(i)
    candidates.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])

    centres = []
    for comp in candidates:
        x = stats[comp, cv2.CC_STAT_LEFT] + stats[comp, cv2.CC_STAT_WIDTH] // 2
        y = stats[comp, cv2.CC_STAT_TOP] + stats[comp, cv2.CC_STAT_HEIGHT] // 2
        centres.append((_BOARD_X0 + x, _BOARD_Y0 + 328 + 5 + y))
    return centres


def main(model_path: str, max_moves: int | None = None, sleep_before: float = 1.5):
    print("[*] Loading model ...")
    model = MaskablePPO.load(model_path)
    print("[*] Model loaded. Starting game loop ...")
    print("[*] Press Ctrl-C to stop, move mouse to top-left corner to abort (PyAutoGUI failsafe).")

    move_count = 0
    try:
        while max_moves is None or move_count < max_moves:
            # 1. Capture screen and parse state
            screen = capture_screen()
            obs = {
                "board": parse_board(screen),
                "pieces": parse_pieces(screen),
            }

            # 2. Compute action mask from the observation
            action_mask = get_action_mask_from_state(obs)

            # 3. Predict action
            action, _ = model.predict(obs, action_masks=action_mask, deterministic=True)
            piece_idx, row, col = _decode_action(int(action))
            print(f"Move {move_count}: piece={piece_idx}, row={row}, col={col}")

            # 4. Execute via PyAutoGUI
            centres = get_piece_slot_centres(screen)
            if piece_idx >= len(centres):
                print("  [!] piece index out of range, skipping")
                time.sleep(sleep_before)
                continue
            origin = centres[piece_idx]
            target = (
                int(_BOARD_X0 + col * _CELL_SIZE + _CELL_SIZE / 2),
                int(_BOARD_Y0 + row * _CELL_SIZE + _CELL_SIZE / 2),
            )
            # Smooth drag
            pyautogui.moveTo(origin[0], origin[1], duration=0.2)
            pyautogui.dragTo(target[0], target[1], duration=0.3)

            # Sleep to let animations resolve
            time.sleep(sleep_before)
            move_count += 1

    except KeyboardInterrupt:
        print("\n[*] Interrupted by user.")


def _decode_action(action: int) -> tuple:
    piece_idx = action // 64
    remainder = action % 64
    row = remainder // 8
    col = remainder % 8
    return piece_idx, row, col


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Block Blast live RL agent")
    parser.add_argument("--model", default="block_blast_ppo.zip", help="Path to trained MaskablePPO model")
    parser.add_argument("--max-moves", type=int, default=None, help="Max number of moves to execute")
    parser.add_argument("--sleep", type=float, default=1.5, help="Seconds to wait between moves")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"Model file not found: {args.model}")
        sys.exit(1)

    main(args.model, max_moves=args.max_moves, sleep_before=args.sleep)
