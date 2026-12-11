"""World measurements -> active target -> isolated FK -> ttt tracking PSO.

Target/Targets retain session and capture times. IKJob freezes the full-scene
qpos and effective bounds. solve adapts named TCPs to backend/dual_arm_control.py.
ReachSphere derives a geometric outer reach from model.py's MuJoCo chain;
runtime.py uses its radial excess for position acceptance and arrival.
REACH_FIT_STEPS=8 and REACH_FIT_EPS=1e-6 m bound the link-length fit.
If a PSO result misses the acceptance threshold, try bounded local refinement.
Live retargeting accepts rechecked nearby samples (LIVE_TARGET_STEP=.03 m,
LIVE_TARGET_ANGLE=10 degrees); larger changes discard the pending result.
"""
from dataclasses import dataclass
from threading import Event
from time import monotonic

import mujoco as mj
import numpy as np

from .backend.dual_arm_control import (ITERATIONS, PARTICLES, orientation_error,
                                       solve_tracking_ik, tracking_seed)
from .backend.trajectory_controller import TrajectoryController

TARGET_AGE = .35
TARGET_STEP = .0005
POSITION_ACCEPT = .008
POSITION_ARRIVAL = .010
ORIENTATION_ACCEPT = np.deg2rad(5.)
REQUEST_INTERVAL = .12
SOLVE_BUDGET = .30  # seconds, shared by PSO and local refinement
REFINE_ROUNDS = 4  # four existing Jacobian seed steps per round, only for inaccurate candidates
LIVE_TARGET_STEP = .030
LIVE_TARGET_ANGLE = np.deg2rad(10.)
REACH_FIT_STEPS, REACH_FIT_EPS = 8, 1.e-6
_HINGE = mj.mjtJoint.mjJNT_HINGE


@dataclass(frozen=True)
class ReachSphere:
    root_joint: int
    root_offset: float  # meters along the first hinge axis
    radius: float  # geometric outer bound in meters

    def excess(self, data, xyz):
        root = data.xanchor[self.root_joint] + self.root_offset * data.xaxis[self.root_joint]
        return max(0., float(np.linalg.norm(xyz-root)) - self.radius)


def reach_sphere(scene, data, tcp, joints):
    """Bound root-to-TCP distance using invariant distances between hinge axes."""
    model = scene.model
    kind, name = tcp.split(":", 1)
    body = model.body(name).id if kind == "body" else int(model.site_bodyid[model.site(name).id])
    wanted = {joint.id for joint in joints}
    chain = []
    while body and wanted:
        if model.body_jntnum[body]:
            joint = int(model.body_jntadr[body])
            if model.body_jntnum[body] != 1 or model.jnt_type[joint] != _HINGE:
                return None
            chain.append(joint)
            wanted.discard(joint)
        body = int(model.body_parentid[body])
    if wanted or not chain:
        return None
    chain.reverse()
    anchors, axes = data.xanchor[chain], data.xaxis[chain]
    tcp_xyz = scene.pose(data, tcp)[:3, 3]
    count = len(chain)
    offset = 0.
    # The closest point to the second axis locates the shoulder on the root axis.
    if count > 1 and np.linalg.norm(np.cross(axes[0], axes[1])) > .01:
        offset = float(np.linalg.lstsq(np.column_stack((axes[0], -axes[1])),
                                       anchors[1]-anchors[0], rcond=None)[0][0])
    anchors[0] += offset * axes[0]
    links = np.diff(np.vstack((anchors, tcp_xyz)), axis=0)
    if count > 1:
        # A point slides along each downstream hinge axis. Distances between
        # consecutive points stay invariant for any hinge angle.
        directions = np.zeros((count, 3, count-1))
        for i in range(count-1):
            directions[i, :, i] = axes[i+1]
            directions[i+1, :, i] = -axes[i+1]
        shifts = np.zeros(count-1)
        for _ in range(REACH_FIT_STEPS):
            lengths = np.linalg.norm(links + directions @ shifts, axis=1)
            weights = 1. / np.sqrt(np.maximum(lengths, REACH_FIT_EPS))
            shifts = np.linalg.lstsq((directions*weights[:, None, None]).reshape(-1, count-1),
                                     (-links*weights[:, None]).ravel(), rcond=None)[0]
        links += directions @ shifts
    return ReachSphere(chain[0], offset, float(np.linalg.norm(links, axis=1).sum()))


@dataclass(frozen=True)
class Target:
    session: str
    source: str
    target_id: str
    timestamp: float
    xyz: tuple | None
    quaternion: tuple | None = None  # world wxyz
    capture_frame: str = "world"
    capture_id: int | None = None


class Targets:
    def __init__(self, session):
        self.session = session
        self.values = {}
        self.sources = {}
        self.versions = {}

    def publish(self, group, target):
        if target.session != self.session or not np.isfinite(target.timestamp) or (target.xyz is not None
                and (len(target.xyz) != 3 or not np.isfinite(target.xyz).all())):
            raise ValueError("目标无效或会话已切换")
        if target.quaternion is not None and (len(target.quaternion) != 4 or
                not np.isfinite(target.quaternion).all() or
                not np.isclose(np.linalg.norm(target.quaternion), 1)):
            raise ValueError("目标四元数无效")
        key = (group, target.source)
        versioned = self.values.get(key)
        old = versioned[1] if versioned else None
        if old and target.timestamp < old.timestamp:
            return
        same = (old and old.target_id == target.target_id and old.xyz is not None
                and target.xyz is not None and old.quaternion == target.quaternion
                and np.linalg.norm(np.subtract(versioned[2], target.xyz)) < TARGET_STEP)
        version = self.versions.get(key, 0) + (0 if same else 1)
        self.versions[key] = version
        self.values[key] = (version, target, versioned[2] if same else target.xyz)

    def select(self, group, source):
        if source not in ("manual", "ball", "stereo"):
            raise ValueError("目标来源不存在")
        self.sources[group] = source

    def get(self, group, now, *, real=False, source=None):
        source = source or self.sources.get(group, "manual")
        v, target, _ = self.values.get((group, source), (0, None, None))
        if (not target or target.xyz is None or (real and source in ("ball", "stereo"))
                or (source == "stereo" and not 0 <= now-target.timestamp <= TARGET_AGE)):
            return v, None
        return v, target


@dataclass(frozen=True)
class IKJob:
    scene: object
    axes: tuple
    qpos: np.ndarray
    tcp: str
    target: Target
    lower: np.ndarray
    upper: np.ndarray
    gain: float
    recovery: int
    cancel: Event
    particles: int = PARTICLES
    iterations: int = ITERATIONS


def ik_controller(scene, axes, tcp):
    model = scene.model
    kind, key = tcp.split(":", 1)
    ids = np.array([j.actuator for j in axes], dtype=int)
    ik = TrajectoryController(model, key if kind == "body" else model.body(
        int(model.site_bodyid[model.site(key).id])).name, actuator_ids=ids,
        ee_site_name=key if kind == "site" else None)
    if kind == "body":
        ik.ee_site_id = -1
    return ik


def nearby_target(before, after):
    if (before.target_id != after.target_id or before.source != after.source
            or np.linalg.norm(np.subtract(before.xyz, after.xyz)) > LIVE_TARGET_STEP):
        return False
    if before.quaternion is None or after.quaternion is None:
        return before.quaternion is after.quaternion
    return abs(np.dot(before.quaternion, after.quaternion)) >= np.cos(LIVE_TARGET_ANGLE/2)


def target_error(position, rotation, target):
    distance = float(np.linalg.norm(position-target.xyz))
    angle = None
    if target.quaternion is not None:
        desired = np.empty(9)
        mj.mju_quat2Mat(desired, np.asarray(target.quaternion))
        angle = orientation_error(desired.reshape(3, 3), rotation)
    return distance, angle


def recheck(ik, scene, qpos, tcp, angles, target, limit, moved):
    """Validate the candidate in the current scene and refine a moving target once."""
    ik.data.qpos[:] = qpos
    angles = ik.clamp_joints_rad(angles)

    def residual(q):
        point = ik.forward_kinematics(q)
        return target_error(point, scene.pose(ik.data, tcp)[:3, :3], target)

    error, angle = residual(angles)
    if moved and (error > limit or (angle is not None and angle > ORIENTATION_ACCEPT)):
        quaternion = None if target.quaternion is None else np.asarray(target.quaternion)
        angles = tracking_seed(ik, angles, np.asarray(target.xyz), 1., quaternion)
        error, angle = residual(angles)
    return angles, error, angle


def solve(job):
    """Solve a frozen IKJob within the joint limits and cooperative time budget.

    Return joint radians, position/angle residual, PSO generations, elapsed ms
    and residual history. The caller still checks the candidate and the path.
    """
    started = monotonic()
    deadline = started + SOLVE_BUDGET

    def cancelled():
        return job.cancel.is_set() or monotonic() >= deadline

    ik = ik_controller(job.scene, job.axes, job.tcp)
    ik.set_joint_limits(job.lower, job.upper)
    ik.data.qpos[:] = job.qpos
    xyz = np.asarray(job.target.xyz)
    quaternion = None if job.target.quaternion is None else np.asarray(job.target.quaternion)
    best, error, angle, steps, _, history = solve_tracking_ik(
        ik, xyz, ik.data.qpos[ik.qpos_ids].copy(), job.gain, job.recovery,
        particles=job.particles, iterations=job.iterations, quaternion=quaternion,
        angle_limit=ORIENTATION_ACCEPT, cancel=cancelled)

    def score(distance, angular):
        return max(distance / POSITION_ACCEPT, 0. if angular is None else angular / ORIENTATION_ACCEPT)

    # The swarm optimizes a regularized cost with a local warm start. Its best
    # particle can still miss the Cartesian gate, especially on a long move.
    candidate, best_score = best, score(error, angle)
    for _ in range(REFINE_ROUNDS):
        if best_score <= 1. or cancelled():
            break
        candidate = tracking_seed(ik, candidate, xyz, 1., quaternion)
        point = ik.forward_kinematics(candidate)
        distance, angular = target_error(point, job.scene.pose(ik.data, job.tcp)[:3, :3], job.target)
        candidate_score = score(distance, angular)
        if candidate_score < best_score:
            best, error, angle, best_score = candidate, distance, angular, candidate_score
            history.append(error)
    return best, error, angle, steps, (monotonic() - started) * 1000, history
