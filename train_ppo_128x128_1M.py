"""
Train 128×128 PPO Baseline for 1M Steps
Fair comparison baseline for A-TRM evaluation

IMPORTANT: Run this script in the 'drones' conda environment:
    conda activate drones
    python train_ppo_128x128_1M.py

The 'drones' environment has PyTorch with CUDA support for GPU training.
"""
import os
import time
import torch
import numpy as np
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
    BaseCallback
)
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType
import gymnasium as gym


# ============================================================================
# WRAPPERS (Same as A-TRM for fair comparison)
# ============================================================================
class SingleDroneAction2DWrapper(gym.ActionWrapper):
    """Ensures actions are shaped (1, 4) for single-drone envs"""
    def action(self, action):
        try:
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()
        except Exception:
            pass
        action = np.asarray(action)
        if action.ndim == 1:
            action = action.reshape(1, -1)
        return action


class FlattenObsWrapper(gym.ObservationWrapper):
    """Flatten observations for SB3 compatibility"""
    def __init__(self, env):
        super().__init__(env)
        if isinstance(env.observation_space, gym.spaces.Box):
            shape = env.observation_space.shape
            if len(shape) == 2 and shape[0] == 1:
                self.observation_space = gym.spaces.Box(
                    low=env.observation_space.low.flatten(),
                    high=env.observation_space.high.flatten(),
                    dtype=env.observation_space.dtype
                )
    def observation(self, observation):
        return observation.flatten()


# ============================================================================
# DETAILED LOGGING CALLBACK
# ============================================================================
class DetailedLoggingCallback(BaseCallback):
    """
    Logs detailed training metrics including learning rate schedule
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps = []

    def _on_step(self) -> bool:
        # Log learning rate
        if hasattr(self.model, 'learning_rate'):
            if callable(self.model.learning_rate):
                # Calculate progress remaining: 1.0 at start, 0.0 at end
                progress_remaining = 1.0 - (self.num_timesteps / self.model._total_timesteps)
                current_lr = self.model.learning_rate(progress_remaining)
            else:
                current_lr = self.model.learning_rate
            self.logger.record('train/learning_rate', current_lr)

        return True

    def _on_rollout_end(self) -> None:
        # Log episode statistics
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in self.model.ep_info_buffer:
                self.episode_rewards.append(ep_info['r'])
                self.episode_lengths.append(ep_info['l'])
                self.timesteps.append(self.num_timesteps)

        # Log additional metrics
        if len(self.episode_rewards) > 0:
            self.logger.record('rollout/ep_rew_mean_recent',
                             np.mean(self.episode_rewards[-100:]))
            self.logger.record('rollout/ep_len_mean_recent',
                             np.mean(self.episode_lengths[-100:]))


# ============================================================================
# CONFIGURATION
# ============================================================================
print("="*80)
print("TRAINING: 128×128 PPO BASELINE (1M STEPS)")
print("GPU-OPTIMIZED FOR RTX 4060")
print("="*80)
print()

# Training configuration (Optimized for RTX 4060 8GB)
TOTAL_TIMESTEPS = 1_000_000
N_ENVS = 8  # Increased from 4 to 8 for GPU
NETWORK_SIZE = 128  # 128×128 network

# ANTI-COLLAPSE FIXES:
# 1. Learning rate with linear decay to prevent late-stage divergence
def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        # progress_remaining: 1.0 at start, 0.0 at end
        # Decay from initial_value to 0.1 * initial_value
        return progress_remaining * initial_value * 0.9 + initial_value * 0.1
    return func

LEARNING_RATE = linear_schedule(3e-4)  # 3e-4 → 3e-5
N_STEPS = 2048  # Increased from 1024 for better GPU utilization
BATCH_SIZE = 256  # Increased from 64 for GPU batch processing
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2

# ANTI-COLLAPSE FIXES:
# 2. Increased entropy to maintain exploration (0.01 → 0.02)
ENT_COEF = 0.02  # INCREASED: Prevent premature convergence
# 3. Reduced value function weight to prevent divergence (0.5 → 0.25)
VF_COEF = 0.25  # REDUCED: Value loss was exploding (16 → 111)
# 4. Increased gradient clipping to stabilize value function (0.5 → 1.0)
MAX_GRAD_NORM = 1.0  # INCREASED: Prevent value function divergence

# Environment configuration
OBS_TYPE = ObservationType.KIN
ACT_TYPE = ActionType.RPM
WIND_MIN = 0.0
WIND_MAX = 8.0
WIND_CHANGE_FREQ = 60

# Directories
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_DIR = f"./logs/ppo_128x128_1M_{timestamp}"
MODEL_DIR = f"./models/ppo_128x128_1M_{timestamp}"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("Configuration (ANTI-COLLAPSE FIXES APPLIED):")
print("-" * 80)
print(f"  Total Timesteps:    {TOTAL_TIMESTEPS:,}")
print(f"  Parallel Envs:      {N_ENVS}")
print(f"  Network Size:       {NETWORK_SIZE}×{NETWORK_SIZE}")
print(f"  Learning Rate:      3e-4 → 3e-5 (linear decay) [FIXED: prevent late divergence]")
print(f"  N Steps:            {N_STEPS}")
print(f"  Batch Size:         {BATCH_SIZE}")
print(f"  N Epochs:           {N_EPOCHS}")
print(f"  Gamma:              {GAMMA}")
print(f"  GAE Lambda:         {GAE_LAMBDA}")
print(f"  Clip Range:         {CLIP_RANGE}")
print(f"  Entropy Coef:       {ENT_COEF} [FIXED: 0.01→0.02 maintain exploration]")
print(f"  Value Coef:         {VF_COEF} [FIXED: 0.5→0.25 prevent value divergence]")
print(f"  Max Grad Norm:      {MAX_GRAD_NORM} [FIXED: 0.5→1.0 stabilize gradients]")
print(f"  Environment:        HoverAviary (KIN obs, RPM actions)")
print(f"  Wrappers:           SingleDroneAction2DWrapper + FlattenObsWrapper")
print()
print("ANTI-COLLAPSE FIXES:")
print("  Issue: Value loss exploded 16→111, reward dropped 418→171")
print("  Fix 1: Learning rate decay (prevent late-stage divergence)")
print("  Fix 2: Entropy ↑ (maintain exploration, prevent premature convergence)")
print("  Fix 3: Value coef ↓ (reduce value function update magnitude)")
print("  Fix 4: Grad norm ↑ (clip exploding value gradients)")
print("-" * 80)
print()

# Device configuration for RTX 4060
if torch.cuda.is_available():
    device = 'cuda'
    # Enable TF32 for faster training on RTX GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    device = 'cpu'
    print(f"Using device: {device}")
    print("Warning: CUDA not available, training will be slower")
print()

# ============================================================================
# CREATE ENVIRONMENT
# ============================================================================
def make_hover_env(gui=False):
    """Environment factory with correct wrappers"""
    def _thunk():
        env = HoverAviary(
            obs=OBS_TYPE,
            act=ACT_TYPE,
            gui=gui,
            wind_min=WIND_MIN,
            wind_max=WIND_MAX,
            wind_change_freq=WIND_CHANGE_FREQ,
        )
        env = SingleDroneAction2DWrapper(env)
        env = FlattenObsWrapper(env)
        return env
    return _thunk


print(f"Creating {N_ENVS} parallel training environments...")
train_env = make_vec_env(make_hover_env(gui=False), n_envs=N_ENVS)
print("✓ Training environment created")
print()

print("Creating evaluation environment...")
eval_env = make_vec_env(make_hover_env(gui=False), n_envs=1)
print("✓ Evaluation environment created")
print()

# ============================================================================
# CREATE PPO MODEL
# ============================================================================
policy_kwargs = dict(
    net_arch=dict(pi=[NETWORK_SIZE, NETWORK_SIZE],
                  vf=[NETWORK_SIZE, NETWORK_SIZE]),
    activation_fn=torch.nn.ReLU
)

print("Creating 128×128 PPO model with anti-collapse fixes...")
model = PPO(
    'MlpPolicy',
    train_env,
    policy_kwargs=policy_kwargs,
    learning_rate=LEARNING_RATE,  # Linear decay schedule
    n_steps=N_STEPS,
    batch_size=BATCH_SIZE,
    n_epochs=N_EPOCHS,
    gamma=GAMMA,
    gae_lambda=GAE_LAMBDA,
    clip_range=CLIP_RANGE,
    ent_coef=ENT_COEF,  # Increased to maintain exploration
    vf_coef=VF_COEF,  # Reduced to prevent value divergence
    max_grad_norm=MAX_GRAD_NORM,  # Increased to stabilize gradients
    verbose=1,
    device=device,
    tensorboard_log=LOG_DIR
)

# Count parameters
total_params = sum(p.numel() for p in model.policy.parameters())
trainable_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
print(f"✓ Model created")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print()

# ============================================================================
# SETUP CALLBACKS
# ============================================================================
print("Setting up callbacks...")

# Checkpoint every 50k steps
checkpoint_callback = CheckpointCallback(
    save_freq=50_000 // N_ENVS,
    save_path=MODEL_DIR,
    name_prefix="ppo_128x128",
    save_replay_buffer=False,
    save_vecnormalize=False,
    verbose=1
)

# Evaluation every 25k steps
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=f"{MODEL_DIR}/best",
    log_path=f"{LOG_DIR}/eval",
    eval_freq=25_000 // N_ENVS,
    n_eval_episodes=10,
    deterministic=True,
    render=False,
    verbose=1
)

# Detailed logging
logging_callback = DetailedLoggingCallback(verbose=1)

# Combine callbacks
callbacks = CallbackList([checkpoint_callback, eval_callback, logging_callback])

print("✓ Callbacks configured:")
print("  - Checkpoint every 50k steps")
print("  - Evaluation every 25k steps (10 episodes)")
print("  - Detailed metric logging")
print()

# ============================================================================
# TRAIN
# ============================================================================
print("="*80)
print("STARTING TRAINING")
print("="*80)
print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
print(f"Expected checkpoints: {TOTAL_TIMESTEPS // 50_000}")
print(f"Expected evaluations: {TOTAL_TIMESTEPS // 25_000}")
if device == 'cuda':
    print(f"Estimated duration: ~15-25 minutes (GPU accelerated)")
else:
    print(f"Estimated duration: ~2-3 hours (CPU only)")
print("="*80)
print()

start_time = time.time()

try:
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        tb_log_name="PPO_128x128"
    )

    training_time = time.time() - start_time

    print()
    print("="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Training time: {training_time/3600:.2f} hours")
    print()

    # Save final model
    final_path = os.path.join(MODEL_DIR, "ppo_128x128_final")
    model.save(final_path)
    print(f"✓ Final model saved to: {final_path}.zip")
    print()

    # Save training metadata
    metadata = {
        'total_timesteps': TOTAL_TIMESTEPS,
        'n_envs': N_ENVS,
        'network_size': NETWORK_SIZE,
        'learning_rate': '3e-4 → 3e-5 (linear decay)',
        'n_steps': N_STEPS,
        'batch_size': BATCH_SIZE,
        'ent_coef': ENT_COEF,
        'vf_coef': VF_COEF,
        'max_grad_norm': MAX_GRAD_NORM,
        'training_time_hours': training_time / 3600,
        'total_params': total_params,
        'device': device,
        'timestamp': timestamp,
        'anti_collapse_fixes': [
            'LR schedule: 3e-4 → 3e-5 (linear decay)',
            'ENT_COEF: 0.01 → 0.02 (maintain exploration)',
            'VF_COEF: 0.5 → 0.25 (prevent value divergence)',
            'MAX_GRAD_NORM: 0.5 → 1.0 (stabilize gradients)'
        ]
    }

    import json
    with open(os.path.join(MODEL_DIR, 'training_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Training metadata saved")
    print()

    # Quick final evaluation
    print("="*80)
    print("FINAL EVALUATION (20 episodes)")
    print("="*80)

    eval_rewards = []
    eval_lengths = []

    for ep in range(20):
        obs = eval_env.reset()
        ep_reward = 0
        ep_length = 0
        done = False

        while not done and ep_length < 5000:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            ep_reward += reward[0]
            ep_length += 1

            if done[0]:
                break

        eval_rewards.append(ep_reward)
        eval_lengths.append(ep_length)

        if (ep + 1) % 5 == 0:
            print(f"  Episodes {ep-3:2d}-{ep+1:2d}: "
                  f"Avg Reward={np.mean(eval_rewards[-5:]):6.2f}, "
                  f"Avg Length={np.mean(eval_lengths[-5:]):6.1f}")

    print()
    print("Final Evaluation Results:")
    print(f"  Mean Reward:  {np.mean(eval_rewards):7.2f} ± {np.std(eval_rewards):.2f}")
    print(f"  Mean Length:  {np.mean(eval_lengths):6.1f} ± {np.std(eval_lengths):.1f}")
    print(f"  Max Reward:   {np.max(eval_rewards):7.2f}")
    print(f"  Min Reward:   {np.min(eval_rewards):7.2f}")
    print()

    # Save final evaluation results
    np.savez(
        os.path.join(MODEL_DIR, 'final_eval.npz'),
        rewards=eval_rewards,
        lengths=eval_lengths
    )
    print(f"✓ Final evaluation results saved")
    print()

    print("="*80)
    print("TRAINING SESSION SUMMARY")
    print("="*80)
    print(f"Model:              PPO 128×128")
    print(f"Total timesteps:    {TOTAL_TIMESTEPS:,}")
    print(f"Training time:      {training_time/3600:.2f} hours")
    print(f"Final performance:  {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"Model directory:    {MODEL_DIR}")
    print(f"Logs directory:     {LOG_DIR}")
    print()
    print("To view training curves:")
    print(f"  tensorboard --logdir {LOG_DIR}")
    print()
    print("="*80)

except KeyboardInterrupt:
    print()
    print("="*80)
    print("TRAINING INTERRUPTED BY USER")
    print("="*80)
    print(f"Training time so far: {(time.time() - start_time)/3600:.2f} hours")

    # Save interrupted model
    interrupt_path = os.path.join(MODEL_DIR, "ppo_128x128_interrupted")
    model.save(interrupt_path)
    print(f"✓ Model saved to: {interrupt_path}.zip")
    print()

finally:
    # Cleanup
    train_env.close()
    eval_env.close()
    print("✓ Environments closed")
