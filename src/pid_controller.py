"""
PID Controller for Expert Demonstrations
Used for imitation learning bootstrap
"""

import numpy as np


class PIDController:
    """PID controller for drone navigation"""

    def __init__(self, kp=1.0, ki=0.05, kd=0.5, use_3d=False):
        """
        Initialize PID controller

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            use_3d: Use 3D control or 2D
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.use_3d = use_3d

        # State tracking
        self.integral = None
        self.prev_error = None
        self.reset()

    def reset(self):
        """Reset controller state"""
        if self.use_3d:
            self.integral = np.zeros(3)
            self.prev_error = np.zeros(3)
        else:
            self.integral = np.zeros(2)
            self.prev_error = np.zeros(2)

    def get_action(self, observation):
        """
        Compute control action from observation

        Args:
            observation: Current state observation

        Returns:
            action: Control action
        """
        if self.use_3d:
            # 3D observation: [x, y, z, vx, vy, vz, roll, pitch, yaw, target_x, target_y, target_z]
            pos = observation[:3]
            vel = observation[3:6]
            target = observation[9:12]

            # Position error
            error = target - pos

            # PID computation
            self.integral += error
            self.integral = np.clip(self.integral, -5.0, 5.0)  # Anti-windup

            derivative = error - self.prev_error
            self.prev_error = error

            # Desired acceleration
            desired_acc = (self.kp * error +
                          self.ki * self.integral +
                          self.kd * derivative)

            # Convert to thrust and orientation
            thrust = np.linalg.norm(desired_acc)
            thrust = np.clip(thrust, 0.0, 2.0)

            # Simplified orientation control
            if thrust > 0.01:
                desired_dir = desired_acc / thrust
                roll = np.arctan2(desired_dir[1], 1.0)
                pitch = np.arctan2(desired_dir[0], 1.0)
            else:
                roll = 0.0
                pitch = 0.0

            # Map to action space [-1, 1]
            action = np.array([
                (thrust - 1.0) / 1.0,  # Normalize thrust
                roll / (np.pi / 4),     # Normalize roll
                pitch / (np.pi / 4),    # Normalize pitch
                0.0                     # No yaw control
            ])

        else:
            # 2D observation: [x, y, vx, vy, theta, omega, target_x, target_y]
            pos = observation[:2]
            vel = observation[2:4]
            target = observation[6:8]

            # Position error
            error = target - pos

            # PID computation
            self.integral += error
            self.integral = np.clip(self.integral, -5.0, 5.0)  # Anti-windup

            derivative = error - self.prev_error
            self.prev_error = error

            # Desired acceleration
            desired_acc = (self.kp * error +
                          self.ki * self.integral +
                          self.kd * derivative)

            # Convert to thrust and rotation
            thrust = np.linalg.norm(desired_acc)
            thrust = np.clip(thrust, 0.0, 2.0)

            # Desired angle
            if thrust > 0.01:
                desired_angle = np.arctan2(desired_acc[0], desired_acc[1])
            else:
                desired_angle = 0.0

            # Map to action space [-1, 1]
            action = np.array([
                (thrust - 1.0) / 1.0,           # Normalize thrust
                desired_angle / (np.pi / 4)     # Normalize rotation
            ])

        # Clip to action bounds
        action = np.clip(action, -1.0, 1.0)

        return action


class AdaptivePIDController(PIDController):
    """PID controller with adaptive gains"""

    def __init__(self, kp=1.0, ki=0.05, kd=0.5, use_3d=False):
        super().__init__(kp, ki, kd, use_3d)
        self.base_kp = kp
        self.base_ki = ki
        self.base_kd = kd

    def get_action(self, observation):
        """Compute action with adaptive gains based on distance"""
        if self.use_3d:
            pos = observation[:3]
            target = observation[9:12]
        else:
            pos = observation[:2]
            target = observation[6:8]

        dist = np.linalg.norm(target - pos)

        # Increase gains when far from target
        if dist > 2.0:
            self.kp = self.base_kp * 1.5
            self.kd = self.base_kd * 1.2
        elif dist > 1.0:
            self.kp = self.base_kp * 1.2
            self.kd = self.base_kd * 1.1
        else:
            # Decrease gains when close (smoother approach)
            self.kp = self.base_kp * 0.8
            self.kd = self.base_kd * 1.5  # Higher damping near target

        return super().get_action(observation)


def collect_expert_demonstrations(env, controller, num_episodes=100, max_steps=500):
    """
    Collect expert demonstrations using PID controller

    Args:
        env: Gym environment
        controller: PID controller
        num_episodes: Number of episodes to collect
        max_steps: Maximum steps per episode

    Returns:
        demonstrations: List of (state, action) tuples
    """
    demonstrations = []

    for episode in range(num_episodes):
        obs, _ = env.reset()
        controller.reset()

        for step in range(max_steps):
            action = controller.get_action(obs)
            demonstrations.append((obs.copy(), action.copy()))

            obs, reward, done, truncated, _ = env.step(action)

            if done or truncated:
                break

    print(f"Collected {len(demonstrations)} expert demonstrations from {num_episodes} episodes")
    return demonstrations
