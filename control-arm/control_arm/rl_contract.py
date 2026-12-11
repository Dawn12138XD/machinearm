"""Shared PPO/SAC model-coordinate observation, residual action and online limiter."""
import numpy as np

PERIOD = .02
DELTA = .05
QVEL_SCALE = 2.
POLICY_SPEED = 1.2
POLICY_ACCEL = 3.
OBSERVATION = ("joint_position_normalized", "joint_velocity_normalized", "tcp_xyz_m",
               "target_xyz_m", "target_minus_tcp_m", "distance_m", "previous_action")


def observation(q, v, lower, upper, ee, target, previous, quat=None, target_quat=None,
                *, qvel_scale=QVEL_SCALE):
    delta = np.asarray(target) - ee
    values = [2*(q-lower)/(upper-lower+1e-8)-1, np.clip(v/qvel_scale, -1, 1),
              ee, target, delta, [np.linalg.norm(delta)]]
    if quat is not None:
        angle = 2*np.arccos(np.clip(abs(np.dot(quat, target_quat)), 0., 1.))
        values.extend((quat, [angle]))
    values.append(previous)
    return np.concatenate(values, dtype=np.float32)


def action_target(action, actual, lower, upper, delta=DELTA):
    return np.clip(actual + np.clip(action, -1., 1.)*delta, lower, upper)


def constrain(reference, speed_now, proposed, lower, upper, dt=PERIOD,
              speed=POLICY_SPEED, acceleration=POLICY_ACCEL):
    """One bounded action step, retaining enough range for discrete braking."""
    wish = np.clip((proposed-reference)/dt, -speed, speed)
    # v*dt + v^2/(2a) is a conservative stopping distance from this step.
    def stopping_speed(distance):
        return np.sqrt((acceleration*dt)**2+2*acceleration*np.maximum(0., distance))-acceleration*dt

    lo = np.maximum(-stopping_speed(reference-lower), speed_now-acceleration*dt)
    hi = np.minimum(stopping_speed(upper-reference), speed_now+acceleration*dt)
    if np.any(lo > hi+1e-8):
        raise ValueError("策略参考无法同时满足制动距离和加速度约束")
    velocity = np.clip(wish, lo, hi)
    return reference+dt*velocity, velocity
