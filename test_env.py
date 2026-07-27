"""
test_env.py
============
Quick verification script for the Block Blast environment and action masking.
Runs a single episode with random valid actions to ensure no crashes.
"""

import numpy as np
from block_blast_env.env import BlockBlastEnv


def run_random_episode(seed=0, max_steps=5000):
    env = BlockBlastEnv()
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    step = 0
    done = False

    print("Starting random-legal-episode test…")
    while not done and step < max_steps:
        mask = env.get_action_mask()
        valid = np.where(mask)[0]
        if len(valid) == 0:
            print(f"  No valid moves left -> game over at step {step}")
            break
        a = np.random.choice(valid)
        obs, reward, terminated, truncated, info = env.step(a)
        total_reward += reward
        done = terminated or truncated
        step += 1
        if terminated:
            print(f"  Game over at step {step} | final reward: {total_reward:.1f}")
            break

    print(f"Episode done. Steps: {step}, Total reward: {total_reward:.1f}")
    return total_reward, step


if __name__ == "__main__":
    reward, steps = run_random_episode(seed=42, max_steps=5000)
    print(f"\nTest passed: completed {steps} steps with reward {reward:.1f}")
