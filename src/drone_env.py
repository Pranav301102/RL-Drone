"""
Simplified Drone Environment for Fast Training
Supports 2D and 3D navigation with curriculum learning
Optimized for RTX 4060
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from enum import Enum


class TaskType(Enum):
    HOVER = "hover"
    NAVIGATE_2D = "navigate_2d"
    NAVIGATE_3D = "navigate_3d"


class SimplifiedDroneEnv(gym.Env):
    """Simplified 2D/3D drone environment for fast RL training"""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, task=TaskType.HOVER, render_mode=None, use_3d=False):
        super().__init__()

        self.task = task
        self.render_mode = render_mode
        self.use_3d = use_3d

        # Environment parameters
        self.dt = 0.02  # 50 Hz
        self.max_steps = 500
        self.current_step = 0

        # Physics parameters
        self.mass = 0.027  # kg (Crazyflie 2.0)
        self.gravity = 9.81
        self.drag_coef = 0.1

        # State bounds
        self.max_pos = 5.0
        self.max_vel = 2.0
        self.max_angle = np.pi / 4  # 45 degrees max tilt

        # Define observation and action spaces
        if use_3d:
            # 3D: [x, y, z, vx, vy, vz, roll, pitch, yaw, target_x, target_y, target_z]
            obs_dim = 12
            action_dim = 4  # [thrust, roll_rate, pitch_rate, yaw_rate]
        else:
            # 2D: [x, y, vx, vy, theta, omega, target_x, target_y]
            obs_dim = 8
            action_dim = 2  # [thrust, rotation]

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32
        )

        # Initialize state
        self.pos = None
        self.vel = None
        self.angle = None
        self.angular_vel = None
        self.target = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0

        # Initialize position with small random offset
        if self.use_3d:
            self.pos = np.random.uniform(-0.5, 0.5, 3)
            self.vel = np.zeros(3)
            self.angle = np.random.uniform(-0.1, 0.1, 3)  # [roll, pitch, yaw]
            self.angular_vel = np.zeros(3)
        else:
            self.pos = np.random.uniform(-0.5, 0.5, 2)
            self.vel = np.zeros(2)
            self.angle = np.random.uniform(-0.1, 0.1)  # theta
            self.angular_vel = 0.0

        # Set target based on task
        if self.task == TaskType.HOVER:
            if self.use_3d:
                self.target = np.array([0.0, 0.0, 1.0])  # Hover at 1m height
            else:
                self.target = np.array([0.0, 0.0])
        else:
            if self.use_3d:
                self.target = np.random.uniform(-3, 3, 3)
                self.target[2] = np.random.uniform(0.5, 2.0)  # Keep height positive
            else:
                self.target = np.random.uniform(-3, 3, 2)

        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)

        if self.use_3d:
            # 3D dynamics
            thrust = (action[0] + 1) / 2 * 2 * self.mass * self.gravity  # Normalize thrust
            roll_rate = action[1] * 2.0
            pitch_rate = action[2] * 2.0
            yaw_rate = action[3] * 2.0

            # Update angles
            self.angle += np.array([roll_rate, pitch_rate, yaw_rate]) * self.dt
            self.angle = np.clip(self.angle, -self.max_angle, self.max_angle)

            # Compute acceleration
            roll, pitch, yaw = self.angle
            acc = np.array([
                thrust * (np.sin(yaw) * np.cos(pitch)),
                thrust * (-np.cos(yaw) * np.cos(pitch)),
                thrust * np.cos(roll) * np.cos(pitch) - self.mass * self.gravity
            ]) / self.mass

        else:
            # 2D dynamics (simplified)
            thrust = (action[0] + 1) / 2 * 2 * self.mass * self.gravity
            rotation = action[1] * 2.0

            # Update angle
            self.angular_vel = rotation
            self.angle += self.angular_vel * self.dt
            self.angle = np.clip(self.angle, -self.max_angle, self.max_angle)

            # Compute acceleration
            acc = np.array([
                thrust * np.sin(self.angle),
                thrust * np.cos(self.angle) - self.mass * self.gravity
            ]) / self.mass

        # Apply drag
        drag = -self.drag_coef * self.vel
        acc += drag

        # Update velocity and position
        self.vel += acc * self.dt
        self.vel = np.clip(self.vel, -self.max_vel, self.max_vel)
        self.pos += self.vel * self.dt

        # Compute reward
        reward, done = self._compute_reward()

        self.current_step += 1
        truncated = self.current_step >= self.max_steps

        return self._get_obs(), reward, done, truncated, {}

    def _get_obs(self):
        """Get current observation"""
        if self.use_3d:
            return np.concatenate([
                self.pos,
                self.vel,
                self.angle,
                self.target
            ]).astype(np.float32)
        else:
            return np.concatenate([
                self.pos,
                self.vel,
                [self.angle, self.angular_vel],
                self.target
            ]).astype(np.float32)

    def _compute_reward(self):
        """Compute reward and check if episode is done"""
        dist = np.linalg.norm(self.pos - self.target)
        vel_mag = np.linalg.norm(self.vel)

        # Distance reward (main component)
        reward = -dist

        # Velocity penalty (encourage smooth motion)
        reward -= 0.01 * vel_mag

        # Angle penalty (encourage upright position)
        if self.use_3d:
            angle_penalty = np.sum(np.abs(self.angle))
        else:
            angle_penalty = np.abs(self.angle)
        reward -= 0.01 * angle_penalty

        # Success bonus
        done = False
        if dist < 0.2:  # Within 20cm of target
            if vel_mag < 0.3:  # Moving slowly
                reward += 100.0
                done = True

        # Boundary check
        if self.use_3d:
            if np.any(np.abs(self.pos) > self.max_pos) or self.pos[2] < -0.5:
                reward -= 50.0
                done = True
        else:
            if np.any(np.abs(self.pos) > self.max_pos):
                reward -= 50.0
                done = True

        return reward, done

    def render(self):
        if self.render_mode == "human":
            # Simple text-based rendering
            print(f"Step: {self.current_step}")
            print(f"Position: {self.pos}")
            print(f"Target: {self.target}")
            print(f"Distance: {np.linalg.norm(self.pos - self.target):.3f}")
            print("-" * 40)

        return None

    def set_task(self, task_name):
        """Change the current task"""
        if isinstance(task_name, str):
            self.task = TaskType(task_name)
        else:
            self.task = task_name


# Wrapper for gym-pybullet-drones compatibility
class DroneEnv3D(SimplifiedDroneEnv):
    """3D drone environment wrapper"""
    def __init__(self, render_mode=None):
        super().__init__(task=TaskType.NAVIGATE_3D, render_mode=render_mode, use_3d=True)


class HoverEnv2D(SimplifiedDroneEnv):
    """2D hover environment for initial training"""
    def __init__(self, render_mode=None):
        super().__init__(task=TaskType.HOVER, render_mode=render_mode, use_3d=False)
