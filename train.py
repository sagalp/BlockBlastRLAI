"""
train.py
========
Training script for Block Blast using MaskablePPO (sb3-contrib).
Steps:
1. Create the raw environment.
2. Wrap with VecTransposeImage for CNN support (optional but good stability).
3. Apply ActionMasker to provide valid-action masks.
4. Train with TensorBoard logging.
5. Save checkpoints + best model.
"""

from pathlib import Path

import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from block_blast_env.env import BlockBlastEnv


CHECKPOINT_DIR = Path("./checkpoints")
LOG_DIR = Path("./logs")
BEST_MODEL_PATH = Path("./block_blast_ppo.zip")


def get_action_mask(env_instance) -> "np.ndarray":
    """
    Helper to retrieve the action mask from a single BlockBlastEnv instance.
    The ActionMasker wrapper will call this automatically.
    """
    return env_instance.get_action_mask()


def make_env() -> gym.Env:
    """
    Factory to build a single BlockBlast instance with action masking.
    """
    env = BlockBlastEnv()
    env = ActionMasker(env, get_action_mask)
    return env


def main(
    total_timesteps: int = 2_000_000,
    n_envs: int = 8,
    save_freq: int = 50_000,
    eval_freq: int = 50_000,
    model_device: str = "auto",
):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Vectorised environment with action-masking support
    # ------------------------------------------------------------------
    env = make_vec_env(make_env, n_envs=n_envs, seed=42)

    # ------------------------------------------------------------------
    # 2. Build MaskablePPO model
    #    - MlpPolicy works great for vector observations.
    #    - TensorBoard logging built-in.
    # ------------------------------------------------------------------
    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=str(LOG_DIR),
        device=model_device,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        # Optional: customise network architecture for faster convergence
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        ),
    )

    # ------------------------------------------------------------------
    # 3. Callbacks
    # ------------------------------------------------------------------
    callbacks = []

    # Periodic checkpoint saves — survives crashes
    ckpt_callback = CheckpointCallback(
        save_freq=max(save_freq // n_envs, 1),
        save_path=str(CHECKPOINT_DIR),
        name_prefix="blockblast_ppo",
    )
    callbacks.append(ckpt_callback)

    # Save best model based on mean reward
    # Wrap in make_vec_env so ActionMasker is preserved during evaluation
    eval_callback = EvalCallback(
        make_vec_env(make_env, n_envs=1, seed=0),
        best_model_save_path=str(CHECKPOINT_DIR),
        log_path=str(LOG_DIR / "eval"),
        eval_freq=max(eval_freq // n_envs, 1),
        deterministic=True,
        render=False,
        n_eval_episodes=10,
    )
    callbacks.append(eval_callback)

    # ------------------------------------------------------------------
    # 4. Train
    # ------------------------------------------------------------------
    print(f"[INFO] Starting training for {total_timesteps:,} timesteps …")
    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)

    # ------------------------------------------------------------------
    # 5. Save final model + evaluate
    # ------------------------------------------------------------------
    model.save(str(BEST_MODEL_PATH))
    print(f"[INFO] Best model saved to {BEST_MODEL_PATH.resolve()}")

    mean_reward, std_reward = evaluate_policy(
        model, make_env(), n_eval_episodes=50, deterministic=True
    )
    print(f"[INFO] Final mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

    env.close()


if __name__ == "__main__":
    main()
