#!/usr/bin/env python3
"""
Fast PPO Training with gym-pybullet-drones
Optimized for RTX 4060 / Apple Silicon with 3D environments
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback,
    StopTrainingOnRewardThreshold,
    CheckpointCallback,
    CallbackList,
    BaseCallback
)
from stable_baselines3.common.evaluation import evaluate_policy

# Import gym-pybullet-drones components
try:
    from gym_pybullet_drones.envs.HoverAviary import HoverAviary
    from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
    from gym_pybullet_drones.envs.NavigateAviary import NavigateAviary
    from gym_pybullet_drones.utils.enums import ObservationType, ActionType
    from gym_pybullet_drones.utils.Logger import Logger
    PYBULLET_AVAILABLE = True
except ImportError:
    print("Warning: gym-pybullet-drones not installed!")
    print("Please run: cd gym-pybullet-drones && pip install -e .")
    PYBULLET_AVAILABLE = False
    sys.exit(1)


class MetricsCallback(BaseCallback):
    """
    Custom callback for tracking training metrics
    """
    def __init__(self, verbose=0):
        super(MetricsCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.timesteps = []
        self.losses = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout"""
        # Track episode rewards
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in self.model.ep_info_buffer:
                self.episode_rewards.append(ep_info['r'])
                self.episode_lengths.append(ep_info['l'])
                self.timesteps.append(self.num_timesteps)


class FastPyBulletTrainer:
    """Fast PPO trainer for gym-pybullet-drones"""

    def __init__(
        self,
        env_name='hover',
        obs_type=ObservationType.KIN,
        act_type=ActionType.RPM,
        n_envs=8,
        multiagent=False,
        n_agents=2,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        device='auto',
        log_dir='./logs',
        model_dir='./models',
        gui=False
    ):
        """
        Initialize Fast PyBullet Trainer

        Args:
            env_name: Environment name ('hover', 'flythrugate', etc.)
            obs_type: Observation type (KIN or RGB)
            act_type: Action type (RPM, PID, VEL, etc.)
            n_envs: Number of parallel environments
            multiagent: Use multi-agent environment
            n_agents: Number of agents (for multi-agent)
            learning_rate: Learning rate
            n_steps: Steps per rollout
            batch_size: Training batch size
            n_epochs: Training epochs per update
            gamma: Discount factor
            device: Device ('cuda', 'mps', 'cpu', 'auto')
            log_dir: Logging directory
            model_dir: Model save directory
            gui: Show PyBullet GUI (only for single env)
        """
        self.env_name = env_name
        self.obs_type = obs_type
        self.act_type = act_type
        self.n_envs = n_envs
        self.multiagent = multiagent
        self.n_agents = n_agents
        self.gui = gui and n_envs == 1

        # Auto-detect device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device

        print(f"Using device: {self.device}")

        # Enable optimizations
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True

        # Create directories
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(log_dir, f"{env_name}_{timestamp}")
        self.model_dir = os.path.join(model_dir, f"{env_name}_{timestamp}")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        # Create vectorized training environment
        print(f"Creating {n_envs} parallel environments...")
        self.train_env = make_vec_env(
            self._make_env(),
            n_envs=n_envs,
            seed=0
        )

        # Create single evaluation environment
        print("Creating evaluation environment...")
        self.eval_env = self._make_env(gui=False)()

        # Network architecture optimized for speed
        policy_kwargs = dict(
            net_arch=[dict(pi=[128, 128], vf=[128, 128])],  # Smaller networks
            activation_fn=torch.nn.ReLU
        )

        # Create PPO model
        print("Initializing PPO model...")
        self.model = PPO(
            'MlpPolicy',
            self.train_env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            device=self.device,
            tensorboard_log=self.log_dir
        )

        print("Trainer initialized successfully!")

    def _make_env(self, gui=None):
        """Create environment factory"""
        def _init():
            show_gui = gui if gui is not None else self.gui

            if self.multiagent:
                env = MultiHoverAviary(
                    num_drones=self.n_agents,
                    obs=self.obs_type,
                    act=self.act_type,
                    gui=show_gui
                )
            elif self.env_name == 'navigate':
                env = NavigateAviary(
                    obs=self.obs_type,
                    act=self.act_type,
                    gui=show_gui,
                    num_obstacles=3
                )
            else:  # Default to hover
                env = HoverAviary(
                    obs=self.obs_type,
                    act=self.act_type,
                    gui=show_gui
                )
            return env
        return _init

    def train(
        self,
        total_timesteps=500000,
        eval_freq=10000,
        save_freq=25000,
        target_reward=None
    ):
        """
        Train the model

        Args:
            total_timesteps: Total training timesteps
            eval_freq: Evaluation frequency
            save_freq: Checkpoint save frequency
            target_reward: Stop when this reward is reached
        """
        print("\n" + "=" * 60)
        print(f"STARTING TRAINING - {total_timesteps:,} timesteps")
        print("=" * 60)

        # Metrics callback for tracking training progress
        metrics_callback = MetricsCallback()

        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=save_freq // self.n_envs,
            save_path=self.model_dir,
            name_prefix='ppo_drone',
            save_replay_buffer=False,
            save_vecnormalize=False
        )

        # Evaluation callback
        callbacks = [metrics_callback, checkpoint_callback]

        if target_reward:
            stop_callback = StopTrainingOnRewardThreshold(
                reward_threshold=target_reward,
                verbose=1
            )
            eval_callback = EvalCallback(
                self.eval_env,
                callback_on_new_best=stop_callback,
                eval_freq=eval_freq // self.n_envs,
                n_eval_episodes=5,
                best_model_save_path=self.model_dir,
                log_path=self.log_dir,
                deterministic=True,
                verbose=1
            )
            callbacks.append(eval_callback)
        else:
            eval_callback = EvalCallback(
                self.eval_env,
                eval_freq=eval_freq // self.n_envs,
                n_eval_episodes=5,
                best_model_save_path=self.model_dir,
                log_path=self.log_dir,
                deterministic=True,
                verbose=1
            )
            callbacks.append(eval_callback)

        callback_list = CallbackList(callbacks)

        # Train
        start_time = time.time()
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=True
        )
        training_time = time.time() - start_time

        # Save final model
        final_path = os.path.join(self.model_dir, 'final_model')
        self.model.save(final_path)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Training time: {training_time/60:.1f} minutes")
        print(f"Models saved to: {self.model_dir}")
        print(f"Logs saved to: {self.log_dir}")
        print("=" * 60)

        # Generate training plots
        try:
            plots_dir = self.plot_training_results(metrics_callback)
            print(f"\n✓ Training plots generated successfully!")
        except Exception as e:
            print(f"\n⚠ Warning: Could not generate all plots: {e}")

        return training_time, metrics_callback

    def evaluate(self, n_episodes=10):
        """Evaluate trained model"""
        print(f"\nEvaluating for {n_episodes} episodes...")

        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=n_episodes,
            deterministic=True
        )

        print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
        return mean_reward, std_reward

    def plot_training_results(self, metrics_callback=None):
        """
        Generate comprehensive training plots for the report
        """
        print("\nGenerating training plots...")

        # Create plots directory
        plots_dir = os.path.join(self.model_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)

        # Set style for publication-quality plots
        plt.style.use('seaborn-v0_8-darkgrid')

        # Load evaluation data if exists
        eval_file = os.path.join(self.log_dir, 'evaluations.npz')
        if os.path.exists(eval_file):
            with np.load(eval_file) as data:
                timesteps = data['timesteps']
                results = data['results']
                mean_results = np.mean(results, axis=1)
                std_results = np.std(results, axis=1)

                # Plot 1: Reward vs Training Steps
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(timesteps, mean_results, linewidth=2, label='Mean Reward', color='#2E86AB')
                ax.fill_between(timesteps, mean_results - std_results, mean_results + std_results,
                               alpha=0.3, color='#2E86AB', label='Std Dev')
                ax.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
                ax.set_ylabel('Episode Reward', fontsize=12, fontweight='bold')
                ax.set_title('PPO Training Progress - Reward vs Steps', fontsize=14, fontweight='bold')
                ax.legend(loc='best', fontsize=10)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'reward_vs_steps.png'), dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved: reward_vs_steps.png")

                # Plot 2: Learning Curve with Moving Average
                window = min(10, len(mean_results) // 5)
                if window > 0:
                    moving_avg = np.convolve(mean_results, np.ones(window)/window, mode='valid')
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(timesteps, mean_results, alpha=0.4, label='Raw Reward', color='#A23B72')
                    if len(moving_avg) > 0:
                        ax.plot(timesteps[window-1:], moving_avg, linewidth=2.5,
                               label=f'Moving Average (n={window})', color='#F18F01')
                    ax.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
                    ax.set_ylabel('Episode Reward', fontsize=12, fontweight='bold')
                    ax.set_title('PPO Learning Curve with Smoothing', fontsize=14, fontweight='bold')
                    ax.legend(loc='best', fontsize=10)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(os.path.join(plots_dir, 'learning_curve.png'), dpi=300, bbox_inches='tight')
                    plt.close()
                    print(f"  ✓ Saved: learning_curve.png")

                # Plot 3: Training Stability (Standard Deviation)
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(timesteps, std_results, linewidth=2, color='#C73E1D', marker='o', markersize=4)
                ax.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
                ax.set_ylabel('Reward Standard Deviation', fontsize=12, fontweight='bold')
                ax.set_title('PPO Training Stability Analysis', fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'training_stability.png'), dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved: training_stability.png")

        # Plot 4: Episode rewards from metrics callback
        if metrics_callback and len(metrics_callback.episode_rewards) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            episodes = range(len(metrics_callback.episode_rewards))
            ax.plot(episodes, metrics_callback.episode_rewards, alpha=0.6, color='#6A4C93')
            ax.set_xlabel('Episode Number', fontsize=12, fontweight='bold')
            ax.set_ylabel('Episode Reward', fontsize=12, fontweight='bold')
            ax.set_title('Per-Episode Rewards During Training', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'episode_rewards.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved: episode_rewards.png")

            # Plot 5: Episode lengths
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(episodes, metrics_callback.episode_lengths, alpha=0.6, color='#1B9AAA')
            ax.set_xlabel('Episode Number', fontsize=12, fontweight='bold')
            ax.set_ylabel('Episode Length (steps)', fontsize=12, fontweight='bold')
            ax.set_title('Episode Duration Over Training', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'episode_lengths.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Saved: episode_lengths.png")

        # Plot 6: Summary Statistics
        if os.path.exists(eval_file):
            with np.load(eval_file) as data:
                results = data['results']
                mean_results = np.mean(results, axis=1)

                fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

                # Reward distribution
                ax1.hist(mean_results, bins=20, color='#2E86AB', alpha=0.7, edgecolor='black')
                ax1.set_xlabel('Episode Reward', fontsize=10, fontweight='bold')
                ax1.set_ylabel('Frequency', fontsize=10, fontweight='bold')
                ax1.set_title('Reward Distribution', fontsize=12, fontweight='bold')
                ax1.grid(True, alpha=0.3)

                # Cumulative reward
                cumulative_reward = np.cumsum(mean_results)
                ax2.plot(cumulative_reward, linewidth=2, color='#F18F01')
                ax2.set_xlabel('Evaluation Number', fontsize=10, fontweight='bold')
                ax2.set_ylabel('Cumulative Reward', fontsize=10, fontweight='bold')
                ax2.set_title('Cumulative Reward Over Training', fontsize=12, fontweight='bold')
                ax2.grid(True, alpha=0.3)

                # Reward improvement
                if len(mean_results) > 1:
                    improvement = np.diff(mean_results)
                    ax3.plot(improvement, linewidth=2, color='#A23B72', marker='o', markersize=3)
                    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
                    ax3.set_xlabel('Evaluation Number', fontsize=10, fontweight='bold')
                    ax3.set_ylabel('Reward Change', fontsize=10, fontweight='bold')
                    ax3.set_title('Per-Evaluation Reward Improvement', fontsize=12, fontweight='bold')
                    ax3.grid(True, alpha=0.3)

                # Box plot of rewards over time
                num_sections = min(5, len(mean_results))
                if num_sections > 1:
                    section_size = len(mean_results) // num_sections
                    sections = [mean_results[i*section_size:(i+1)*section_size] for i in range(num_sections)]
                    ax4.boxplot(sections, labels=[f'Phase {i+1}' for i in range(num_sections)])
                    ax4.set_ylabel('Episode Reward', fontsize=10, fontweight='bold')
                    ax4.set_title('Reward Distribution Across Training Phases', fontsize=12, fontweight='bold')
                    ax4.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'training_summary.png'), dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Saved: training_summary.png")

        print(f"\n✓ All plots saved to: {plots_dir}")
        return plots_dir

    def close(self):
        """Close environments"""
        self.train_env.close()
        self.eval_env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train drone with PPO using gym-pybullet-drones",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick hover training (kinematic obs, RPM actions)
  python train_pybullet.py --timesteps 100000 --n-envs 8

  # Navigate with obstacles (PID actions recommended)
  python train_pybullet.py --env navigate --act pid --timesteps 500000 --n-envs 8

  # Full training with PID actions
  python train_pybullet.py --act pid --timesteps 500000 --n-envs 12

  # Multi-agent training
  python train_pybullet.py --multiagent --n-agents 3 --timesteps 1000000

  # With GUI (single environment only)
  python train_pybullet.py --gui --n-envs 1 --timesteps 50000
        """
    )

    # Environment settings
    parser.add_argument(
        '--env',
        type=str,
        default='hover',
        choices=['hover', 'navigate'],
        help='Environment name: hover (simple hovering) or navigate (obstacles) (default: hover)'
    )
    parser.add_argument(
        '--obs',
        type=str,
        default='kin',
        choices=['kin', 'rgb'],
        help='Observation type (default: kin)'
    )
    parser.add_argument(
        '--act',
        type=str,
        default='rpm',
        choices=['rpm', 'pid', 'vel', 'one_d_rpm', 'one_d_pid'],
        help='Action type (default: rpm)'
    )
    parser.add_argument(
        '--multiagent',
        action='store_true',
        help='Use multi-agent environment'
    )
    parser.add_argument(
        '--n-agents',
        type=int,
        default=2,
        help='Number of agents for multi-agent (default: 2)'
    )
    parser.add_argument(
        '--gui',
        action='store_true',
        help='Show PyBullet GUI (only works with --n-envs 1)'
    )

    # Training settings
    parser.add_argument(
        '--timesteps',
        type=int,
        default=500000,
        help='Total training timesteps (default: 500000)'
    )
    parser.add_argument(
        '--n-envs',
        type=int,
        default=8,
        help='Number of parallel environments (default: 8)'
    )
    parser.add_argument(
        '--eval-freq',
        type=int,
        default=10000,
        help='Evaluation frequency (default: 10000)'
    )
    parser.add_argument(
        '--save-freq',
        type=int,
        default=25000,
        help='Checkpoint save frequency (default: 25000)'
    )
    parser.add_argument(
        '--target-reward',
        type=float,
        default=None,
        help='Stop training when reaching this reward (default: None)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='Device to use (default: auto)'
    )

    # Output settings
    parser.add_argument(
        '--log-dir',
        type=str,
        default='./logs',
        help='Logging directory (default: ./logs)'
    )
    parser.add_argument(
        '--model-dir',
        type=str,
        default='./models',
        help='Model save directory (default: ./models)'
    )

    args = parser.parse_args()

    if args.gui and args.n_envs > 1:
        print("Warning: GUI only works with single environment. Setting n_envs=1")
        args.n_envs = 1

    # Convert action type string
    act_type_map = {
        'rpm': ActionType.RPM,
        'pid': ActionType.PID,
        'vel': ActionType.VEL,
        'one_d_rpm': ActionType.ONE_D_RPM,
        'one_d_pid': ActionType.ONE_D_PID
    }

    # Convert observation type
    obs_type = ObservationType.KIN if args.obs == 'kin' else ObservationType.RGB

    try:
        # Create trainer
        trainer = FastPyBulletTrainer(
            env_name=args.env,
            obs_type=obs_type,
            act_type=act_type_map[args.act],
            n_envs=args.n_envs,
            multiagent=args.multiagent,
            n_agents=args.n_agents,
            device=args.device,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            gui=args.gui
        )

        # Train
        training_time, metrics_callback = trainer.train(
            total_timesteps=args.timesteps,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
            target_reward=args.target_reward
        )

        # Final evaluation
        print("\nRunning final evaluation...")
        mean_reward, std_reward = trainer.evaluate(n_episodes=20)

        print("\n" + "=" * 60)
        print("TRAINING SESSION SUMMARY")
        print("=" * 60)
        print(f"Environment: {args.env}")
        print(f"Observation: {args.obs}, Action: {args.act}")
        print(f"Total timesteps: {args.timesteps:,}")
        print(f"Training time: {training_time/60:.1f} minutes")
        print(f"Final reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"\nTo view training progress:")
        print(f"  tensorboard --logdir {args.log_dir}")
        print("=" * 60)

        trainer.close()

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
