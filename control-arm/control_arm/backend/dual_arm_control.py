"""World target + bounded joint snapshot -> damped warm start -> PSO -> joint candidate.
spatial.py submits an isolated snapshot; trajectory_controller.py evaluates particles.
The legacy ArmTracker consumes the same candidate for its MuJoCo PD servo.

AdaptiveLRScheduler detects repeated residual plateaus or command reversals.
ArmTracker owns one optimizer and command state. DualArmControl advances both.

Parameter index (SI units):
  UPDATE_HZ 25 (20–40): new IK budget per second.
  PARTICLES 24 (16–48), ITERATIONS 16 (10–32): PSO compute budget.
  SIGMA .065 rad (.03–.12), W_REG .006 m/rad (.002–.015): branch continuity.
  TOLERANCE .002 m (.001–.005), ACCEPT_ERROR .030 m (.015–.050): IK thresholds.
  MAX_SPEED 1.2 rad/s (.4–1.5): simulation command slew per arm axis.
  DAMPING .025 m/rad (.01–.05): regularizes the Jacobian warm start.
  SEED_STEPS 4 and SEED_STEP_LIMIT .20 rad (positive): bound warm-start updates.
  GLOBAL_RETRY 10 (positive failed rounds): use a 50% global swarm on that retry.
  TARGET_RESET_DISTANCE .010 m (positive): reset gain for a new target.
  POSE_SEED_WEIGHT .15 m/rad and POSE_COST_WEIGHT .12 m/rad (positive):
      scale angular residuals for the optional pose extension.
  LEARN_FLOOR .35 (.25–.6), DECAY .7 (.6–.85): damp repeated failed updates.
"""

from dataclasses import dataclass, field
import logging

import mujoco as mj
import numpy as np

if __package__:
    from .dual_arm_model import SIDES, arm_actuators, build_dual_arm
    from .trajectory_controller import TrajectoryController
else:
    from dual_arm_model import SIDES, arm_actuators, build_dual_arm
    from trajectory_controller import TrajectoryController

UPDATE_HZ = 25
PARTICLES = 24
ITERATIONS = 16
SIGMA = .065
W_REG = .006
TOLERANCE = .002
ACCEPT_ERROR = .030
MAX_SPEED = 1.2
DAMPING = .025
SEED_STEPS = 4
SEED_STEP_LIMIT = .20
GLOBAL_RETRY = 10
TARGET_RESET_DISTANCE = .010
POSE_SEED_WEIGHT = .15
POSE_COST_WEIGHT = .12
LEARN_FLOOR = .35
DECAY = .7
HOME = np.array([0., -np.pi / 2, 0., 0., 0., 0., 0.])
HOME_BY_SIDE = {
    "left": np.array([0., -np.pi / 2, 0., 0., 0., 0., 0.]),
    "right": np.array([0., np.pi / 2, 0., 0., 0., 0., 0.]),
}
LOGGER = logging.getLogger(__name__)


def distance_cost(distance):
    # Linear attraction, 20/8 mm Gaussian wells and a smooth terminal bonus.
    near = min(distance / .008, 1.)
    return (distance - .010 * np.exp(-.5 * (distance / .020)**2)
            - .006 * np.exp(-.5 * (distance / .008)**2)
            - .004 * (1 - near**2 * (3 - 2 * near)))


def orientation_error(a, b):
    return float(np.arccos(np.clip((np.trace(a @ b.T)-1)/2, -1, 1)))


def _tcp_rotation(ik):
    data = ik.data
    return (data.site_xmat[ik.ee_site_id] if ik.ee_site_id >= 0
            else data.xmat[ik.ee_body_id]).reshape(3, 3)


def _tracking_seed(ik, anchor, target, gain, quaternion):
    # ttt/dual_arm_control.py: ArmTracker._seed, with body TCP and pose support.
    q = anchor
    jacobian = np.zeros((3, ik.model.nv))
    angular = np.zeros_like(jacobian) if quaternion is not None else None
    for _ in range(SEED_STEPS):
        point = ik.forward_kinematics(q)
        mj.mj_comPos(ik.model, ik.data)
        if ik.ee_site_id >= 0:
            mj.mj_jacSite(ik.model, ik.data, jacobian, angular, ik.ee_site_id)
        else:
            mj.mj_jacBody(ik.model, ik.data, jacobian, angular, ik.ee_body_id)
        j, error = jacobian[:, ik.dof_ids], target - point
        if quaternion is not None:
            actual, inverse, difference, rotation_vector = np.empty(4), np.empty(4), np.empty(4), np.empty(3)
            mj.mju_mat2Quat(actual, _tcp_rotation(ik).reshape(-1))
            mj.mju_negQuat(inverse, actual)
            mj.mju_mulQuat(difference, quaternion, inverse)
            mj.mju_quat2Vel(rotation_vector, difference, 1.)
            j = np.vstack((j, POSE_SEED_WEIGHT * angular[:, ik.dof_ids]))
            error = np.r_[error, POSE_SEED_WEIGHT * rotation_vector]
        dq = j.T @ np.linalg.solve(j @ j.T + DAMPING**2 * np.eye(len(error)), error)
        q = ik.clamp_joints_rad(q + gain * np.clip(dq, -SEED_STEP_LIMIT, SEED_STEP_LIMIT))
    return q


def solve_tracking_ik(ik, target, anchor, gain, recovery, *, particles=PARTICLES,
                      iterations=ITERATIONS, quaternion=None, angle_limit=None, cancel=None):
    """Run the ttt tracking search and return q, distance, angle, iterations, ms, history."""
    rotation = None
    if quaternion is not None:
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, quaternion)
        rotation = rotation.reshape(3, 3)

    def angle_error():
        return orientation_error(rotation, _tcp_rotation(ik))

    point = ik.forward_kinematics(anchor)
    error = float(np.linalg.norm(point - target))
    angle = None if rotation is None else angle_error()
    if ((error <= TOLERANCE and (angle is None or angle <= angle_limit))
            or (cancel is not None and cancel())):
        return ik.clamp_joints_rad(anchor), error, angle, 0, 0., [error]

    global_fraction = .5 if recovery and recovery % GLOBAL_RETRY == 0 else 0.
    seed = _tracking_seed(ik, anchor, target, gain, quaternion)
    q, error, steps, elapsed, history = ik.solve_pso_ik(
        target, anchor, n_particles=particles, max_iter=iterations, tolerance=TOLERANCE,
        w_reg=W_REG, warm_start=seed, local_sigma=SIGMA * gain, global_fraction=global_fraction,
        velocity_scale=gain, distance_cost=distance_cost, cancel=cancel,
        extra_cost=(lambda _: POSE_COST_WEIGHT * angle_error()) if rotation is not None else None,
        converged=(lambda _: angle_error() <= angle_limit) if rotation is not None else None)
    ik.forward_kinematics(q)
    return q, error, None if rotation is None else angle_error(), steps, elapsed, history


@dataclass
class AdaptiveLRScheduler:
    """gain scales search steps. count tracks plateau/reversal rounds.
    error and delta store the preceding residual and direction.
    """

    gain: float = 1.
    count: int = 0
    error: float = np.inf
    delta: np.ndarray = field(default_factory=lambda: np.zeros(7))

    def observe(self, side, error, delta):
        plateau = error > TOLERANCE and error >= self.error - .0002
        reversal = np.dot(delta, self.delta) < -.0001
        self.count = self.count + 1 if plateau or reversal else 0
        self.error, self.delta = error, delta
        if self.count >= 5 and self.gain > LEARN_FLOOR:
            self.gain = max(LEARN_FLOOR, self.gain * DECAY)
            self.count = 0
            LOGGER.warning("[PSO %s] %s, step gain -> %.2f",
                           side, "oscillation" if reversal else "plateau", self.gain)


class ArmTracker:
    """side/ids/ik/mocap map arm axes, FK workspace and target ball.
    active gates IK, goal is the accepted joint vector, residual is the latest
    IK distance. model_limits is the original model range, hardware_limits marks
    a calibrated IK range. target stores the sampled ball position, anneal owns
    search gain, and recovery counts failed IK rounds.
    """

    def __init__(self, model, data, side):
        self.side = side
        self.ids = arm_actuators(model, side)
        self.ik = TrajectoryController(model, f"{side}_joint7", actuator_ids=self.ids,
                                       ee_site_name=f"{side}_gripper_tip")
        self.model_limits = self.ik.q_min_rad, self.ik.q_max_rad
        self.hardware_limits = False
        self.mocap = int(model.body(f"{side}_target").mocapid[0])
        self.goal = self.ik.clamp_joints_rad(HOME_BY_SIDE.get(side, HOME))
        data.qpos[self.ik.qpos_ids] = data.ctrl[self.ids] = self.goal
        data.mocap_pos[self.mocap] = self.ik.forward_kinematics(self.goal)
        self.set_active(data, False)

    def set_hardware_limits(self, bounds=None):
        self.hardware_limits = bounds is not None
        self.ik.set_joint_limits(*(bounds if self.hardware_limits else self.model_limits))

    def set_active(self, data, active):
        if active:
            self.goal = data.ctrl[self.ids].copy()
        else:
            self.goal = self.ik.clamp_joints_rad(data.qpos[self.ik.qpos_ids])
            data.ctrl[self.ids] = self.goal
        self.active = active
        self.target = None
        self.residual = None
        self.anneal = AdaptiveLRScheduler()
        self.recovery = 0

    def sync_pose(self, data, q):
        """Set the inactive arm to a checked model-coordinate pose in radians."""
        data.qpos[self.ik.qpos_ids] = q
        data.qvel[self.ik.dof_ids] = 0.
        self.set_active(data, False)
        mj.mj_forward(self.ik.model, data)

    def update(self, data, dt):
        if not self.active:
            return
        ball = data.mocap_pos[self.mocap]
        moved = self.target is None or np.linalg.norm(ball - self.target) > .0005
        if moved:
            if self.target is None or np.linalg.norm(ball - self.target) > TARGET_RESET_DISTANCE:
                self.anneal = AdaptiveLRScheduler()
                self.recovery = 0
            self.target = ball.copy()
        if moved or (self.residual is not None and self.residual > TOLERANCE):
            anchor = self.goal
            current_error = np.linalg.norm(self.ik.forward_kinematics(anchor) - self.target)
            self.residual = current_error
            if current_error > TOLERANCE:
                proposal, error, *_ = solve_tracking_ik(
                    self.ik, self.target, anchor, self.anneal.gain, self.recovery)
                if error <= ACCEPT_ERROR and error < current_error:
                    self.goal = proposal
                    self.residual = error
                self.recovery = self.recovery + 1 if self.residual > ACCEPT_ERROR else 0
                self.anneal.observe(self.side, self.residual, self.goal - anchor)
        current = data.ctrl[self.ids]
        data.ctrl[self.ids] = current + np.clip(self.goal - current, -MAX_SPEED * dt, MAX_SPEED * dt)


class DualArmControl:
    """model/data own the scene. arms maps side to per-arm tracking state."""

    def __init__(self):
        self.model, self.data = build_dual_arm(markers=True)
        self.arms = {side: ArmTracker(self.model, self.data, side) for side in SIDES}
        mj.mj_forward(self.model, self.data)

    def update(self, dt=1 / UPDATE_HZ):
        for arm in self.arms.values():
            arm.update(self.data, dt)
