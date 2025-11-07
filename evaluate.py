#!/usr/bin/env python3
"""
Evaluation and visualization script for trained drone agents
"""

import argparse
import sys
import os
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from drone_env import SimplifiedDroneEnv, DroneEnv3D, HoverEnv2D, TaskType


class DroneEvaluator:
    """Evaluate and visualize trained drone agents"""

    def __init__(self, model_path, env_class, vec_normalize_path=None, device='auto'):
        """
        Initialize evaluator

        Args:
            model_path: Path to trained model
            env_class: Environment class
            vec_normalize_path: Path to VecNormalize stats (optional)
            device: Device to use
        """
        # Load model
        print(f"Loading model from {model_path}...")
        self.env = DummyVecEnv([lambda: env_class()])

        # Load normalization stats if available
        if vec_normalize_path and os.path.exists(vec_normalize_path):
            print(f"Loading normalization stats from {vec_normalize_path}...")
            self.env = VecNormalize.load(vec_normalize_path, self.env)
            self.env.training = False
            self.env.norm_reward = False

        self.model = PPO.load(model_path, env=self.env, device=device)
        self.device = device

        print("Model loaded successfully!")

    def evaluate(self, n_episodes=10, render=False, deterministic=True):
        """
        Evaluate model performance

        Args:
            n_episodes: Number of evaluation episodes
            render: Whether to render environment
            deterministic: Use deterministic actions

        Returns:
            stats: Dictionary of evaluation statistics
        """
        print(f"\nEvaluating for {n_episodes} episodes...")

        episode_rewards = []
        episode_lengths = []
        success_count = 0
        min_distances = []

        for episode in range(n_episodes):
            obs = self.env.reset()
            episode_reward = 0
            episode_length = 0
            min_dist = float('inf')
            done = False

            while not done:
                action, _ = self.model.predict(obs, deterministic=deterministic)
                obs, reward, done, info = self.env.step(action)

                episode_reward += reward[0]
                episode_length += 1

                # Track minimum distance to target
                if hasattr(self.env.envs[0], 'pos') and hasattr(self.env.envs[0], 'target'):
                    dist = np.linalg.norm(
                        self.env.envs[0].pos - self.env.envs[0].target
                    )
                    min_dist = min(min_dist, dist)

                if render:
                    self.env.render()
                    time.sleep(0.02)

                if done[0]:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            min_distances.append(min_dist)

            # Check success (reached target)
            if min_dist < 0.3:
                success_count += 1

            print(f"Episode {episode + 1}: Reward={episode_reward:.2f}, "
                  f"Length={episode_length}, Min Distance={min_dist:.3f}")

        # Compute statistics
        stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'mean_min_distance': np.mean(min_distances),
            'success_rate': success_count / n_episodes,
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths,
            'min_distances': min_distances
        }

        # Print summary
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"Mean Episode Length: {stats['mean_length']:.1f} ± {stats['std_length']:.1f}")
        print(f"Mean Min Distance: {stats['mean_min_distance']:.3f}")
        print(f"Success Rate: {stats['success_rate'] * 100:.1f}%")
        print("=" * 60)

        return stats

    def visualize_trajectory(self, n_steps=500, save_path=None):
        """
        Visualize agent trajectory

        Args:
            n_steps: Maximum steps to visualize
            save_path: Path to save plot (optional)
        """
        print("\nVisualizing trajectory...")

        # Collect trajectory
        obs = self.env.reset()
        positions = []
        targets = []

        for step in range(n_steps):
            # Extract position and target
            env = self.env.envs[0]
            if hasattr(env, 'pos'):
                positions.append(env.pos.copy())
                targets.append(env.target.copy())
            else:
                break

            # Step
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, done, _ = self.env.step(action)

            if done[0]:
                break

        positions = np.array(positions)
        targets = np.array(targets)

        # Create plot
        if positions.shape[1] == 3:
            # 3D plot
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

            ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                   'b-', label='Trajectory', linewidth=2)
            ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                      c='green', s=100, marker='o', label='Start')
            ax.scatter(targets[0, 0], targets[0, 1], targets[0, 2],
                      c='red', s=100, marker='*', label='Target')
            ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                      c='blue', s=100, marker='x', label='End')

            ax.set_xlabel('X Position (m)')
            ax.set_ylabel('Y Position (m)')
            ax.set_zlabel('Z Position (m)')
            ax.set_title('3D Drone Trajectory')
            ax.legend()
            ax.grid(True)

        else:
            # 2D plot
            fig, ax = plt.subplots(figsize=(10, 8))

            ax.plot(positions[:, 0], positions[:, 1],
                   'b-', label='Trajectory', linewidth=2)
            ax.scatter(positions[0, 0], positions[0, 1],
                      c='green', s=100, marker='o', label='Start')
            ax.scatter(targets[0, 0], targets[0, 1],
                      c='red', s=100, marker='*', label='Target', s=200)
            ax.scatter(positions[-1, 0], positions[-1, 1],
                      c='blue', s=100, marker='x', label='End')

            ax.set_xlabel('X Position (m)')
            ax.set_ylabel('Y Position (m)')
            ax.set_title('2D Drone Trajectory')
            ax.legend()
            ax.grid(True)
            ax.axis('equal')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Plot saved to {save_path}")

        plt.show()

    def close(self):
        """Close environment"""
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained drone agent")

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
    )
    parser.add_argument(
        '--vec-normalize',
        type=str,
        default=None,
        help='Path to VecNormalize stats (.pkl file)'
    )
    parser.add_argument(
        '--env',
        type=str,
        choices=['hover_2d', 'nav_3d', 'simple_2d', 'simple_3d'],
        default='nav_3d',
        help='Environment type (default: nav_3d)'
    )
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=10,
        help='Number of evaluation episodes (default: 10)'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render environment during evaluation'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Visualize trajectory'
    )
    parser.add_argument(
        '--save-plot',
        type=str,
        default=None,
        help='Path to save trajectory plot'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='Device to use (default: auto)'
    )

    args = parser.parse_args()

    # Select environment
    if args.env == 'hover_2d':
        env_class = HoverEnv2D
    elif args.env == 'nav_3d':
        env_class = DroneEnv3D
    elif args.env == 'simple_2d':
        env_class = lambda: SimplifiedDroneEnv(use_3d=False)
    else:
        env_class = lambda: SimplifiedDroneEnv(use_3d=True)

    # Create evaluator
    evaluator = DroneEvaluator(
        model_path=args.model,
        env_class=env_class,
        vec_normalize_path=args.vec_normalize,
        device=args.device
    )

    # Run evaluation
    stats = evaluator.evaluate(
        n_episodes=args.n_episodes,
        render=args.render,
        deterministic=True
    )

    # Visualize if requested
    if args.visualize:
        evaluator.visualize_trajectory(save_path=args.save_plot)

    evaluator.close()


if __name__ == '__main__':
    main()
