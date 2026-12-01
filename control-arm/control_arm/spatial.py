"""World measurements -> active target -> isolated FK -> ttt tracking PSO.

Target/Targets retain session and capture times. IKJob freezes the full-scene
qpos and effective bounds. solve adapts named TCPs to backend/dual_arm_control.py.
"""
from dataclasses import dataclass
from threading import Event
from time import monotonic

import numpy as np

from .backend.dual_arm_control import ITERATIONS, PARTICLES, orientation_error, solve_tracking_ik
from .backend.trajectory_controller import TrajectoryController

TARGET_AGE = .35
TARGET_STEP = .0005
POSITION_ACCEPT = .008
POSITION_ARRIVAL = .010
ORIENTATION_ACCEPT = np.deg2rad(5.)
REQUEST_INTERVAL = .12
SOLVE_BUDGET = .30  # seconds, cooperative cancellation between generations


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


def solve(job):
    deadline = monotonic()+SOLVE_BUDGET
    model = job.scene.model
    kind, key = job.tcp.split(":", 1)
    ids = np.array([j.actuator for j in job.axes], dtype=int)
    ik = TrajectoryController(model, key if kind == "body" else model.body(
        int(model.site_bodyid[model.site(key).id])).name, actuator_ids=ids,
        ee_site_name=key if kind == "site" else None)
    if kind == "body":
        ik.ee_site_id = -1
    ik.set_joint_limits(job.lower, job.upper)
    ik.data.qpos[:] = job.qpos
    quaternion = job.target.quaternion
    return solve_tracking_ik(
        ik, np.asarray(job.target.xyz), ik.data.qpos[ik.qpos_ids].copy(), job.gain, job.recovery,
        particles=job.particles, iterations=job.iterations,
        quaternion=None if quaternion is None else np.asarray(quaternion),
        angle_limit=ORIENTATION_ACCEPT,
        cancel=lambda: job.cancel.is_set() or monotonic() > deadline)
