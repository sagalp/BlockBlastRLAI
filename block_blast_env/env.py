"""
Block Blast Gymnasium Environment
=================================
A custom gym environment for training an RL agent to play Block Blast.
Action Space: Discrete(192) -> 3 pieces * 8 rows * 8 cols = 192 possible actions.
Observation Space: Dict of board (8x8) and pieces (encoded).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, List, Dict, Any


# Block shapes as binary numpy arrays.
# Each shape is a 2D array with 1's where the block occupies cells.
BLOCK_SHAPES = {
    # Monominoes (1x1)
    "single": np.array([[1]]),

    # Dominoes (2 types)
    "domino_h": np.array([[1, 1]]),
    "domino_v": np.array([[1], [1]]),

    # Trominoes (L and straight)
    "tromino_straight_h": np.array([[1, 1, 1]]),
    "tromino_straight_v": np.array([[1], [1], [1]]),
    "tromino_L": np.array([[1, 1], [1, 0]]),
    "tromino_L2": np.array([[1, 1], [0, 1]]),
    "tromino_L3": np.array([[0, 1], [1, 1]]),
    "tromino_L4": np.array([[1, 0], [1, 1]]),

    # Tetrominoes (6 square blocks, T-shape, S-shape etc.)
    "tetromino_straight_h": np.array([[1, 1, 1, 1]]),
    "tetromino_straight_v": np.array([[1], [1], [1], [1]]),
    "tetromino_square": np.array([[1, 1], [1, 1]]),
    "tetromino_L": np.array([[1, 0], [1, 0], [1, 1]]),
    "tetromino_L_rot": np.array([[0, 1], [0, 1], [1, 1]]),
    "tetromino_L_rev": np.array([[1, 1], [1, 0], [1, 0]]),
    "tetromino_L_rev_rot": np.array([[1, 1], [0, 1], [0, 1]]),
    "tetromino_T": np.array([[1, 1, 1], [0, 1, 0]]),
    "tetromino_T1": np.array([[0, 1, 0], [1, 1, 1]]),
    "tetromino_T2": np.array([[1, 0], [1, 1], [1, 0]]),
    "tetromino_T3": np.array([[0, 1], [1, 1], [0, 1]]),
    "tetromino_Z": np.array([[1, 1, 0], [0, 1, 1]]),
    "tetromino_Z1": np.array([[0, 1, 1], [1, 1, 0]]),
    # Note: tetromino_S/S1 removed — identical to Z1/Z respectively.

    # Pentominoes
    "pentomino_straight_h": np.array([[1, 1, 1, 1, 1]]),
    "pentomino_straight_v": np.array([[1], [1], [1], [1], [1]]),
    "pentomino_plus": np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]),
    "pentomino_U": np.array([[1, 0, 1], [1, 1, 1]]),
    "pentomino_u_rot1": np.array([[1, 1, 0], [1, 0, 1], [1, 1, 0]]),  # sideways U
    "pentomino_u_rot2": np.array([[1, 1, 1], [1, 0, 1]]),  # U inverted
    "pentomino_long_L": np.array([[1, 1, 1, 1], [1, 0, 0, 0]]),
    "pentomino_long_L1": np.array([[1, 1, 1, 1], [0, 0, 0, 1]]),
    "pentomino_long_L2": np.array([[1, 0, 0, 0], [1, 1, 1, 1]]),
    "pentomino_long_L3": np.array([[0, 0, 0, 1], [1, 1, 1, 1]]),
    "pentomino_long_L_rot1": np.array([[1, 0], [1, 0], [1, 0], [1, 1]]),
    "pentomino_long_L_rot2": np.array([[0, 1], [0, 1], [0, 1], [1, 1]]),
    "pentomino_long_L_rot3": np.array([[1, 1], [0, 1], [0, 1], [0, 1]]),
    "pentomino_long_L_rot4": np.array([[1, 1], [1, 0], [1, 0], [1, 0]]),
    "pentomino_T": np.array([[1, 1, 1], [0, 1, 0], [0, 1, 0]]),
    "pentomino_T1": np.array([[0, 0, 1], [1, 1, 1], [0, 0, 1]]),  # T sideways
    "pentomino_T2": np.array([[0, 1, 0], [0, 1, 0], [1, 1, 1]]),
    "pentomino_T3": np.array([[1, 0, 0], [1, 1, 1], [1, 0, 0]]),

    # 3x3
    "square_3x3": np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),

    # 2x2
    "square_2x2": np.array([[1, 1], [1, 1]]),
}

# Reorder for nicer display, but all values valid
PIECE_DEFS = list(BLOCK_SHAPES.values())


def _count_holes(board: np.ndarray) -> int:
    """Count fully-surrounded empty cells (0s completely surrounded by 1s)."""
    if board.sum() == 0:
        return 0
    padded = np.pad(board, pad_width=1, mode='constant', constant_values=0)
    holes = 0
    for r in range(1, 9):
        for c in range(1, 9):
            if board[r - 1, c - 1] == 0:
                # Check 4-neighbors in padded array
                if (padded[r + 1, c] == 1 and padded[r - 1, c] == 1 and
                        padded[r, c + 1] == 1 and padded[r, c - 1] == 1):
                    holes += 1
    return holes


class BlockBlastEnv(gym.Env):
    """
    Block Blast Gymnasium Environment.
    8x8 grid, 3 pieces per turn, Discrete(192) action space.
    """
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 1000):
        super().__init__()

        self.board_size = 8
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Discrete action: 3 pieces * 8 rows * 8 cols = 192
        self.action_space = spaces.Discrete(3 * self.board_size * self.board_size)

        # Observation space
        self.observation_space = spaces.Dict({
            "board": spaces.Box(
                low=0, high=1, shape=(self.board_size, self.board_size), dtype=np.float32
            ),
            "pieces": spaces.Box(
                low=0, high=1, shape=(3, 81), dtype=np.float32
            ),
        })

        self._board: np.ndarray = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self._pieces: List[np.ndarray] = []
        self._used: List[bool] = [False, False, False]
        self._step_count = 0
        self._cumulative_reward = 0.0

        # Precompute all shape sizes for faster placement checks
        self._shape_sizes = [(sh.shape[0], sh.shape[1]) for sh in PIECE_DEFS]

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    @property
    def board(self) -> np.ndarray:
        return self._board.copy()

    @property
    def pieces(self) -> List[np.ndarray]:
        return [p.copy() for p in self._pieces]

    # ------------------------------------------------------------------
    # Core Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[Dict, Dict]:
        super().reset(seed=seed)
        self._board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self._pieces = self._generate_pieces()
        self._used = [False, False, False]
        self._step_count = 0
        self._cumulative_reward = 0.0
        obs = self._get_obs()
        info = {"seed": seed}
        return obs, info

    def step(self, action: int) -> Tuple[Dict, float, bool, bool, Dict]:
        # decode action
        piece_idx, row, col = self._decode_action(action)
        valid = self._is_valid_move(piece_idx, row, col)

        if not valid:
            # Illegal move: penalise and end episode
            reward = -10.0
            terminated = True
            truncated = False
            obs = self._get_obs()
            info = {"reason": "illegal_move", "score": self._cumulative_reward}
            return obs, reward, terminated, truncated, info

        # Execute valid move
        shape = self._pieces[piece_idx]
        prior_holes = _count_holes(self._board)
        self._place_piece(shape, row, col)
        new_holes = _count_holes(self._board)
        hole_delta = new_holes - prior_holes
        lines_cleared = self._clear_lines()

        # Remove piece from inventory
        self._used[piece_idx] = True
        self._step_count += 1
        self._cumulative_reward += 0.1  # survival component

        # --- Reward shaping ---
        reward = 0.0
        # survival
        reward += 0.1
        # line clears (heavy, quadratic)
        if lines_cleared > 0:
            reward += 2.0 * (lines_cleared ** 2)
        # hole penalty
        if hole_delta > 0:
            reward -= 3.0 * hole_delta

        # Check if all 3 pieces used -> generate new set
        if all(self._used):
            self._pieces = self._generate_pieces()
            self._used = [False, False, False]

        # Check for game over: no legal moves
        done = self._is_game_over()
        terminated = bool(done)
        truncated = bool(self._step_count >= self.max_steps)

        if terminated:
            reward -= 15.0  # game over penalty

        obs = self._get_obs()
        info = {"score": self._cumulative_reward, "lines": lines_cleared, "holes": new_holes}
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "ansi":
            print(self._render_board())

    def close(self):
        pass

    # ------------------------------------------------------------------
    # Observation & action mask
    # ------------------------------------------------------------------

    def get_action_mask(self) -> np.ndarray:
        """
        Return a boolean mask of length 192.
        True iff the piece exists and fits on the board at that location.
        """
        mask = np.zeros(192, dtype=np.uint8)
        for p_idx in range(3):
            # Skip pieces that have already been used this turn
            if self._used[p_idx] or self._pieces[p_idx] is None:
                continue
            # Determine shape dimensions
            sh = self._pieces[p_idx]
            h, w = sh.shape
            for row in range(self.board_size):
                for col in range(self.board_size):
                    if row + h <= self.board_size and col + w <= self.board_size:
                        # Check collision
                        board_slice = self._board[row:row + h, col:col + w]
                        if np.all((sh * board_slice) == 0):
                            a = self._encode_action(p_idx, row, col)
                            mask[a] = 1
        return mask.astype(bool)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> Dict[str, np.ndarray]:
        board = self._board.astype(np.float32)
        pieces = np.zeros((3, 81), dtype=np.float32)
        for i, p in enumerate(self._pieces):
            if p is not None:
                flat = p.flatten()
                pieces[i, :flat.size] = flat
        return {"board": board, "pieces": pieces}

    def _generate_pieces(self) -> List[np.ndarray]:
        # Generate 3 random pieces (defensive copy to avoid mutating global defs)
        return [PIECE_DEFS[self.np_random.integers(len(PIECE_DEFS))].copy() for _ in range(3)]

    def _decode_action(self, action: int) -> Tuple[int, int, int]:
        piece_idx = action // (self.board_size * self.board_size)
        remainder = action % (self.board_size * self.board_size)
        row = remainder // self.board_size
        col = remainder % self.board_size
        return piece_idx, row, col

    def _encode_action(self, piece_idx: int, row: int, col: int) -> int:
        return piece_idx * (self.board_size * self.board_size) + row * self.board_size + col

    def _is_valid_move(self, piece_idx: int, row: int, col: int) -> bool:
        if piece_idx < 0 or piece_idx >= 3:
            return False
        # Reject already-used pieces for the current turn
        if self._used[piece_idx]:
            return False
        if self._pieces[piece_idx] is None:
            return False
        if row < 0 or row >= self.board_size or col < 0 or col >= self.board_size:
            return False
        sh = self._pieces[piece_idx]
        h, w = sh.shape
        if row + h > self.board_size or col + w > self.board_size:
            return False
        board_slice = self._board[row:row + h, col:col + w]
        return bool(np.all((sh * board_slice) == 0))

    def _place_piece(self, shape: np.ndarray, row: int, col: int):
        h, w = shape.shape
        self._board[row:row + h, col:col + w] = np.clip(
            self._board[row:row + h, col:col + w] + shape, 0, 1
        )

    def _clear_lines(self) -> int:
        lines = 0
        for r in range(self.board_size):
            if np.all(self._board[r, :] == 1):
                lines += 1
                self._board[r, :] = 0
        for c in range(self.board_size):
            if np.all(self._board[:, c] == 1):
                lines += 1
                self._board[:, c] = 0
        return lines

    def _is_game_over(self) -> bool:
        # Game over if no piece can be placed anywhere
        for p_idx in range(3):
            # Only check pieces still available this turn
            if self._used[p_idx]:
                continue
            sh = self._pieces[p_idx]
            if sh is None:
                continue
            h, w = sh.shape
            for row in range(self.board_size - h + 1):
                for col in range(self.board_size - w + 1):
                    board_slice = self._board[row:row + h, col:col + w]
                    if np.all((sh * board_slice) == 0):
                        return False
        return True

    def _render_board(self) -> str:
        chars = []
        for r in range(self.board_size):
            line = "".join("X" if self._board[r, c] else "." for c in range(self.board_size))
            chars.append(line)
        return "\n".join(chars)
