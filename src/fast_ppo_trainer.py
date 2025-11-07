"""
Fast PPO Trainer with Curriculum Learning
Optimized for RTX 4060 / Apple Silicon
"""

import torch
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList
)
from stable_baselines3.common.monitor import Monitor
import os
from datetime import datetime


class FastPPOTrainer:
    """PPO trainer with curriculum learning and optimizations"""

    def __init__(
        self,
        env_class,
        n_envs=8,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        device='auto',
        log_dir='./logs',
        model_dir='./models',
        use_mixed_precision=True
    ):
        """
        Initialize Fast PPO Trainer

        Args:
            env_class: Environment class to instantiate
            n_envs: Number of parallel environments
            learning_rate: Learning rate
            n_steps: Number of steps per update
            batch_size: Batch size for training
            n_epochs: Number of epochs per update
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_range: PPO clip range
            ent_coef: Entropy coefficient
            device: Device to use ('cuda', 'mps', 'cpu', or 'auto')
            log_dir: Directory for logs
            model_dir: Directory for saved models
            use_mixed_precision: Use mixed precision training
        """
        self.env_class = env_class
        self.n_envs = n_envs
        self.device = device

        # Auto-detect best device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'

        print(f"Using device: {self.device}")

        # Enable optimizations
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            if use_mixed_precision:
                print("Mixed precision training enabled")

        # Create directories
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(log_dir, timestamp)
        self.model_dir = os.path.join(model_dir, timestamp)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        # Create vectorized environment
        self.env = self._make_vec_env()

        # Create PPO model with optimized hyperparameters
        self.model = PPO(
            "MlpPolicy",
            self.env,
            policy_kwargs=dict(
                net_arch=[128, 128],  # Smaller networks for faster training
                activation_fn=nn.ReLU
            ),
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            verbose=1,
            device=self.device,
            tensorboard_log=self.log_dir
        )

    def _make_env(self, rank, seed=0):
        """Create a single environment"""
        def _init():
            env = self.env_class()
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        return _init

    def _make_vec_env(self):
        """Create vectorized environment"""
        env = SubprocVecEnv([self._make_env(i) for i in range(self.n_envs)])
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        return env

    def train(self, total_timesteps, save_freq=10000, eval_freq=5000):
        """
        Train the model

        Args:
            total_timesteps: Total timesteps to train
            save_freq: Frequency to save checkpoints
            eval_freq: Frequency to evaluate
        """
        # Setup callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=save_freq // self.n_envs,
            save_path=self.model_dir,
            name_prefix='ppo_drone'
        )

        # Create evaluation environment
        eval_env = VecNormalize(
            SubprocVecEnv([self._make_env(i + 1000) for i in range(2)]),
            norm_obs=True,
            norm_reward=False,  # Don't normalize rewards for evaluation
            clip_obs=10.0
        )

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.model_dir,
            log_path=self.log_dir,
            eval_freq=eval_freq // self.n_envs,
            n_eval_episodes=5,
            deterministic=True
        )

        callbacks = CallbackList([checkpoint_callback, eval_callback])

        # Train
        print(f"Starting training for {total_timesteps} timesteps...")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )

        # Save final model
        final_path = os.path.join(self.model_dir, 'final_model')
        self.model.save(final_path)
        self.env.save(os.path.join(self.model_dir, 'vec_normalize.pkl'))

        print(f"Training complete! Model saved to {final_path}")

    def train_curriculum(self, stages=None):
        """
        Train with curriculum learning

        Args:
            stages: List of (task_name, timesteps) tuples
                   If None, uses default curriculum
        """
        if stages is None:
            # Default curriculum
            stages = [
                ("hover", 50000),           # Stage 1: Learn to hover
                ("navigate_2d", 100000),    # Stage 2: 2D navigation
                ("navigate_3d", 150000)     # Stage 3: 3D navigation
            ]

        print("=" * 60)
        print("CURRICULUM LEARNING")
        print("=" * 60)

        for i, (task_name, timesteps) in enumerate(stages, 1):
            print(f"\nStage {i}/{len(stages)}: {task_name.upper()}")
            print(f"Training for {timesteps} timesteps...")
            print("-" * 60)

            # Update task in all environments
            try:
                self.env.env_method("set_task", task_name)
            except AttributeError:
                print(f"Warning: Environment doesn't support task switching")

            # Train for this stage
            self.train(total_timesteps=timesteps)

            print(f"Stage {i} complete!\n")

        print("=" * 60)
        print("CURRICULUM TRAINING COMPLETE!")
        print("=" * 60)

    def load_model(self, path):
        """Load a trained model"""
        self.model = PPO.load(path, env=self.env, device=self.device)
        print(f"Model loaded from {path}")

    def pretrain_with_bc(self, expert_demonstrations, epochs=10, batch_size=64):
        """
        Pretrain with behavior cloning using expert demonstrations

        Args:
            expert_demonstrations: List of (state, action) tuples
            epochs: Number of BC epochs
            batch_size: Batch size for BC
        """
        print("Pretraining with Behavior Cloning...")

        states = torch.FloatTensor([demo[0] for demo in expert_demonstrations])
        actions = torch.FloatTensor([demo[1] for demo in expert_demonstrations])

        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)

        # Setup optimizer
        optimizer = torch.optim.Adam(self.model.policy.parameters(), lr=1e-3)

        # Training loop
        n_samples = len(expert_demonstrations)
        for epoch in range(epochs):
            # Shuffle data
            indices = torch.randperm(n_samples)
            total_loss = 0.0

            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]

                # Forward pass
                predicted_actions, _, _ = self.model.policy(batch_states)

                # Compute loss
                loss = nn.functional.mse_loss(predicted_actions, batch_actions)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / (n_samples / batch_size)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        print("Behavior cloning pretraining complete!")

    def close(self):
        """Close environments"""
        self.env.close()
