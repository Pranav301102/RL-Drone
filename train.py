#!/usr/bin/env python3
"""
Main training script for fast drone RL
Supports multiple training modes:
1. Standard PPO training
2. Curriculum learning
3. Behavior cloning + PPO
"""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from drone_env import SimplifiedDroneEnv, DroneEnv3D, HoverEnv2D, TaskType
from pid_controller import AdaptivePIDController, collect_expert_demonstrations
from fast_ppo_trainer import FastPPOTrainer


def train_standard(args):
    """Standard PPO training"""
    print("=" * 60)
    print("STANDARD PPO TRAINING")
    print("=" * 60)

    # Choose environment based on task
    if args.task == "hover_2d":
        env_class = HoverEnv2D
    elif args.task == "nav_3d":
        env_class = DroneEnv3D
    else:
        env_class = lambda: SimplifiedDroneEnv(
            task=TaskType(args.task),
            use_3d=args.use_3d
        )

    # Create trainer
    trainer = FastPPOTrainer(
        env_class=env_class,
        n_envs=args.n_envs,
        device=args.device,
        log_dir=args.log_dir,
        model_dir=args.model_dir
    )

    # Train
    trainer.train(total_timesteps=args.timesteps)

    return trainer


def train_curriculum(args):
    """Curriculum learning training"""
    print("=" * 60)
    print("CURRICULUM LEARNING TRAINING")
    print("=" * 60)

    # Use SimplifiedDroneEnv which supports task switching
    env_class = lambda: SimplifiedDroneEnv(use_3d=args.use_3d)

    # Create trainer
    trainer = FastPPOTrainer(
        env_class=env_class,
        n_envs=args.n_envs,
        device=args.device,
        log_dir=args.log_dir,
        model_dir=args.model_dir
    )

    # Define curriculum stages
    stages = [
        ("hover", args.timesteps // 3),
        ("navigate_2d", args.timesteps // 3),
        ("navigate_3d", args.timesteps // 3)
    ]

    # Train with curriculum
    trainer.train_curriculum(stages=stages)

    return trainer


def train_with_bc(args):
    """Behavior cloning + PPO training"""
    print("=" * 60)
    print("BEHAVIOR CLONING + PPO TRAINING")
    print("=" * 60)

    # Choose environment
    if args.use_3d:
        env_class = DroneEnv3D
        use_3d = True
    else:
        env_class = HoverEnv2D
        use_3d = False

    # Create single environment for demonstration collection
    print("\nCollecting expert demonstrations...")
    demo_env = env_class()
    controller = AdaptivePIDController(use_3d=use_3d)

    # Collect demonstrations
    demonstrations = collect_expert_demonstrations(
        demo_env,
        controller,
        num_episodes=args.bc_episodes,
        max_steps=500
    )
    demo_env.close()

    # Create trainer
    trainer = FastPPOTrainer(
        env_class=env_class,
        n_envs=args.n_envs,
        device=args.device,
        log_dir=args.log_dir,
        model_dir=args.model_dir
    )

    # Pretrain with BC
    print("\nPretraining with behavior cloning...")
    trainer.pretrain_with_bc(
        expert_demonstrations=demonstrations,
        epochs=args.bc_epochs,
        batch_size=64
    )

    # Continue with PPO
    print("\nFine-tuning with PPO...")
    trainer.train(total_timesteps=args.timesteps)

    return trainer


def main():
    parser = argparse.ArgumentParser(
        description="Train drone RL agent with PPO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick 2D hover training (fastest)
  python train.py --mode standard --task hover --timesteps 50000

  # 3D navigation with curriculum learning (recommended)
  python train.py --mode curriculum --use-3d --timesteps 300000

  # Behavior cloning bootstrap + PPO (fastest convergence)
  python train.py --mode bc --use-3d --bc-episodes 100 --timesteps 200000

  # Full training on GPU with 12 parallel environments
  python train.py --mode curriculum --use-3d --n-envs 12 --device cuda --timesteps 500000
        """
    )

    # Training mode
    parser.add_argument(
        '--mode',
        type=str,
        choices=['standard', 'curriculum', 'bc'],
        default='curriculum',
        help='Training mode (default: curriculum)'
    )

    # Environment settings
    parser.add_argument(
        '--task',
        type=str,
        choices=['hover', 'navigate_2d', 'navigate_3d', 'hover_2d', 'nav_3d'],
        default='hover',
        help='Task type for standard mode (default: hover)'
    )
    parser.add_argument(
        '--use-3d',
        action='store_true',
        help='Use 3D environment (default: 2D)'
    )

    # Training settings
    parser.add_argument(
        '--timesteps',
        type=int,
        default=100000,
        help='Total training timesteps (default: 100000)'
    )
    parser.add_argument(
        '--n-envs',
        type=int,
        default=8,
        help='Number of parallel environments (default: 8)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='Device to use (default: auto)'
    )

    # Behavior cloning settings
    parser.add_argument(
        '--bc-episodes',
        type=int,
        default=100,
        help='Number of episodes for BC demonstrations (default: 100)'
    )
    parser.add_argument(
        '--bc-epochs',
        type=int,
        default=10,
        help='Number of BC pretraining epochs (default: 10)'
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

    # Run training based on mode
    try:
        if args.mode == 'standard':
            trainer = train_standard(args)
        elif args.mode == 'curriculum':
            trainer = train_curriculum(args)
        elif args.mode == 'bc':
            trainer = train_with_bc(args)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Models saved to: {trainer.model_dir}")
        print(f"Logs saved to: {trainer.log_dir}")
        print("\nTo view training progress:")
        print(f"  tensorboard --logdir {args.log_dir}")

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
