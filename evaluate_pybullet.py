#!/usr/bin/env python3
"""
Evaluation script for gym-pybullet-drones trained agents
"""

import argparse
import sys
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import gym-pybullet-drones components
try:
    from gym_pybullet_drones.envs.HoverAviary import HoverAviary
    from gym_pybullet_drones.envs.MultiHoverAviary import MultiHoverAviary
    from gym_pybullet_drones.utils.enums import ObservationType, ActionType
    from gym_pybullet_drones.utils.Logger import Logger
    PYBULLET_AVAILABLE = True
except ImportError:
    print("Error: gym-pybullet-drones not installed!")
    print("Please run: cd gym-pybullet-drones && pip install -e .")
    sys.exit(1)


class PyBulletEvaluator:
    """Evaluate and visualize trained drone agents"""

    def __init__(
        self,
        model_path,
        obs_type=ObservationType.KIN,
        act_type=ActionType.RPM,
        multiagent=False,
        n_agents=2,
        gui=True,
        device='auto'
    ):
        """
        Initialize evaluator

        Args:
            model_path: Path to trained model
            obs_type: Observation type
            act_type: Action type
            multiagent: Use multi-agent environment
            n_agents: Number of agents (for multi-agent)
            gui: Show PyBullet GUI
            device: Device to use
        """
        self.obs_type = obs_type
        self.act_type = act_type
        self.multiagent = multiagent
        self.n_agents = n_agents
        self.gui = gui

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

        # Create environment
        if multiagent:
            self.env = MultiHoverAviary(
                num_drones=n_agents,
                obs=obs_type,
                act=act_type,
                gui=gui
            )
        else:
            self.env = HoverAviary(
                obs=obs_type,
                act=act_type,
                gui=gui
            )

        # Load model
        print(f"Loading model from {model_path}...")
        self.model = PPO.load(model_path, device=self.device)
        print(f"Model loaded successfully on {self.device}!")

    def evaluate(self, n_episodes=10, render=True):
        """
        Evaluate model performance

        Args:
            n_episodes: Number of evaluation episodes
            render: Whether to render (always true with PyBullet GUI)

        Returns:
            stats: Dictionary of evaluation statistics
        """
        print(f"\nEvaluating for {n_episodes} episodes...")

        episode_rewards = []
        episode_lengths = []
        all_positions = []
        all_targets = []

        for episode in range(n_episodes):
            obs, info = self.env.reset()
            episode_reward = 0
            episode_length = 0
            episode_positions = []
            done = False

            # Get initial target
            target_pos = np.array([0, 0, 1])  # Default hover target

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                episode_reward += reward
                episode_length += 1

                # Track position (for single agent)
                if not self.multiagent and hasattr(self.env, '_getDroneStateVector'):
                    state = self.env._getDroneStateVector(0)
                    pos = state[0:3]
                    episode_positions.append(pos.copy())

                if render and self.gui:
                    time.sleep(0.01)  # Slow down for visualization

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            if episode_positions:
                all_positions.append(np.array(episode_positions))
                all_targets.append(target_pos)

            print(f"Episode {episode + 1}/{n_episodes}: "
                  f"Reward={episode_reward:.2f}, Length={episode_length}")

        # Compute statistics
        stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths,
            'positions': all_positions,
            'targets': all_targets
        }

        # Print summary
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"Mean Episode Length: {stats['mean_length']:.1f} ± {stats['std_length']:.1f}")
        print("=" * 60)

        return stats

    def evaluate_with_sb3(self, n_episodes=10):
        """Evaluate using SB3's built-in evaluation"""
        mean_reward, std_reward = evaluate_policy(
            self.model,
            self.env,
            n_eval_episodes=n_episodes,
            deterministic=True
        )

        print("\n" + "=" * 60)
        print("SB3 EVALUATION")
        print("=" * 60)
        print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print("=" * 60)

        return mean_reward, std_reward

    def visualize_trajectory(self, n_steps=500, save_path=None):
        """
        Visualize agent trajectory

        Args:
            n_steps: Maximum steps to visualize
            save_path: Path to save plot
        """
        print("\nCollecting trajectory data...")

        obs, info = self.env.reset()
        positions = []
        target = np.array([0, 0, 1])  # Hover target

        for step in range(n_steps):
            # Get current position
            if hasattr(self.env, '_getDroneStateVector'):
                state = self.env._getDroneStateVector(0)
                positions.append(state[0:3].copy())

            # Step
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)

            if terminated or truncated:
                break

        positions = np.array(positions)

        if len(positions) == 0:
            print("No trajectory data collected")
            return

        # Create 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot trajectory
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
               'b-', label='Trajectory', linewidth=2, alpha=0.7)

        # Plot start
        ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                  c='green', s=200, marker='o', label='Start', alpha=1.0)

        # Plot target
        ax.scatter(target[0], target[1], target[2],
                  c='red', s=300, marker='*', label='Target', alpha=1.0)

        # Plot end
        ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                  c='blue', s=200, marker='x', label='End', linewidth=3)

        # Calculate final distance
        final_dist = np.linalg.norm(positions[-1] - target)

        ax.set_xlabel('X Position (m)', fontsize=12)
        ax.set_ylabel('Y Position (m)', fontsize=12)
        ax.set_zlabel('Z Position (m)', fontsize=12)
        ax.set_title(f'3D Drone Trajectory\nFinal Distance: {final_dist:.3f}m', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # Set equal aspect ratio
        max_range = np.array([
            positions[:, 0].max() - positions[:, 0].min(),
            positions[:, 1].max() - positions[:, 1].min(),
            positions[:, 2].max() - positions[:, 2].min()
        ]).max() / 2.0

        mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
        mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
        mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        plt.show()

    def demo(self, n_steps=1000):
        """
        Run interactive demo

        Args:
            n_steps: Number of steps to run
        """
        print(f"\nRunning interactive demo for {n_steps} steps...")
        print("Close the PyBullet window to stop.")

        obs, info = self.env.reset()

        for step in range(n_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)

            if terminated or truncated:
                print(f"Episode finished at step {step}")
                obs, info = self.env.reset()

            time.sleep(0.01)

    def close(self):
        """Close environment"""
        self.env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained drone agent with PyBullet"
    )

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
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
        '--n-episodes',
        type=int,
        default=5,
        help='Number of evaluation episodes (default: 5)'
    )
    parser.add_argument(
        '--no-gui',
        action='store_true',
        help='Disable PyBullet GUI'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Visualize trajectory after evaluation'
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run interactive demo'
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

    # Convert types
    obs_type = ObservationType.KIN if args.obs == 'kin' else ObservationType.RGB

    act_type_map = {
        'rpm': ActionType.RPM,
        'pid': ActionType.PID,
        'vel': ActionType.VEL,
        'one_d_rpm': ActionType.ONE_D_RPM,
        'one_d_pid': ActionType.ONE_D_PID
    }
    act_type = act_type_map[args.act]

    # Create evaluator
    evaluator = PyBulletEvaluator(
        model_path=args.model,
        obs_type=obs_type,
        act_type=act_type,
        multiagent=args.multiagent,
        n_agents=args.n_agents,
        gui=not args.no_gui,
        device=args.device
    )

    try:
        if args.demo:
            # Run demo
            evaluator.demo(n_steps=1000)
        else:
            # Run evaluation
            stats = evaluator.evaluate(n_episodes=args.n_episodes, render=not args.no_gui)

            # Visualize if requested
            if args.visualize and not args.multiagent:
                evaluator.visualize_trajectory(save_path=args.save_plot)

    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")

    finally:
        evaluator.close()


if __name__ == '__main__':
    main()
