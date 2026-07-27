# BlockBlast AI — How to Run, Train & Watch

## 1. Install Dependencies

Open a terminal in the `BlockBlast` folder:

```powershell
pip install -r requirements.txt
```

---

## 2. Sanity-Check the Environment

Before training, verify the gym env works with no crashes:

```powershell
python test_env.py
```

Expected output:
```
Starting random-legal-episode test…
  Game over at step NNN | final reward: XX.X
Episode done. Steps: NNN, Total reward: XX.X
Test passed: completed NNN steps with reward XX.X
```

If you see any error here, fix it before going further.

---

## 3. Calibrate the Vision Parser (one-time setup)

> [!IMPORTANT]
> Skip this if you're training only in simulation (no live game needed).

The coordinates in `vision_parser.py` are hard-coded to a specific screen layout.
Run the calibration tool on a screenshot of the game:

```powershell
python auto_calibrate.py
```

A window will pop up with a green grid overlay. If the grid aligns with the board cells, the constants are correct.  
If not, update `_BOARD_X0`, `_BOARD_Y0`, and `_CELL_SIZE` at the top of `vision_parser.py` to match the values printed in the terminal.

To test parsing against a real screenshot:

```powershell
python vision_parser.py
```

This will print the parsed 8×8 board and the 3 piece arrays to the console.

---

## 4. Train the AI

```powershell
python train.py
```

**What happens:**
- 8 parallel environments run simultaneously
- Training runs for **2,000,000 timesteps** (~30–60 min on a modern CPU; much faster on GPU)
- Checkpoints are saved to `./checkpoints/` every 50,000 steps (crash-safe)
- The best-performing model is saved to `./checkpoints/best_model.zip`
- The final model is saved to `./block_blast_ppo.zip`

### Watch Training Progress with TensorBoard

In a **second terminal** (while training runs):

```powershell
tensorboard --logdir ./logs
```

Then open `http://localhost:6006` in your browser. You'll see:
- `rollout/ep_rew_mean` — average reward per episode (want this to go up)
- `rollout/ep_len_mean` — average episode length (want this to go up)
- `train/entropy_loss` — exploration (should gradually decrease)

### Resuming a Crashed Training Run

Find the latest checkpoint in `./checkpoints/`:

```powershell
# List checkpoints, sorted by time
Get-ChildItem ./checkpoints/*.zip | Sort-Object LastWriteTime
```

Then resume from it by editing `train.py` temporarily:
```python
model = MaskablePPO.load("./checkpoints/blockblast_ppo_XXXXXXX_steps", env=env)
model.learn(total_timesteps=..., callback=callbacks, progress_bar=True, reset_num_timesteps=False)
```

---

## 5. Watch the AI Play the Live Game

> [!IMPORTANT]
> The game must be visible and un-occluded on **monitor 1** (the primary display).  
> The geometry constants in `play.py` and `vision_parser.py` must match your screen — see Step 3.

1. Open Block Blast in your browser (the same window you calibrated against)
2. Make sure the game is on the **board screen** (not a menu)
3. Run:

```powershell
python play.py --model ./block_blast_ppo.zip
```

**Useful flags:**

| Flag | Default | Description |
|---|---|---|
| `--model` | `block_blast_ppo.zip` | Path to trained model |
| `--max-moves` | unlimited | Stop after N moves |
| `--sleep` | `1.5` | Seconds between moves (increase if animations are slow) |

**Example — run 50 moves with 2 second delay:**
```powershell
python play.py --model ./block_blast_ppo.zip --max-moves 50 --sleep 2.0
```

**Emergency stop:** Move your mouse to the **top-left corner** of the screen — PyAutoGUI's failsafe will halt immediately.

---

## 6. Typical Workflow Summary

```
Install deps → test_env.py → train.py (+ TensorBoard) → auto_calibrate.py → play.py
```

| Step | Command | Duration |
|---|---|---|
| Verify env | `python test_env.py` | ~5 sec |
| Train | `python train.py` | 30–90 min |
| Monitor | `tensorboard --logdir ./logs` | (while training) |
| Calibrate | `python auto_calibrate.py` | ~2 min |
| Watch AI play | `python play.py` | real-time |

> [!TIP]
> For stronger play, increase `total_timesteps` to 5–10 million and run with a GPU.  
> Install CUDA-enabled PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
