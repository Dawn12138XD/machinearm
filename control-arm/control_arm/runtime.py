"""pages.py / viewport.py -> Targets -> per-arm owner -> simulation or H7 -> UI snapshots.

Runtime owns one MjData and task state. Arm owns reference, calibration and lease.
Worker owns control timing and the latest-only input mailbox.
DirectionSample and CalibrationDraft hold read-only calibration snapshots.
spatial.py solves and rechecks TCP goals; trajectory.py splices the running q/v/a.
pages.py zero and signed joint offsets + hardware.py motor feedback
    -> CalibrationDraft -> direction, ratio and limits -> records.py archive.
pages.py motor-h7 operations -> hardware.py Flash transaction -> H7 readback
    -> motor-to-model angles + model.py H7 mount -> FK and viewport.py.
records.py motion calibration -> active limits and protected H7 commands.
SI defaults: DT=.02, SIM_V=1.2, REAL_V=.35, SIM_A=3, REAL_A=.75, JERK=12.
Calibration: joint excursion >= 2 deg, motor excursion >= 0.2 deg,
zero tolerance 0.5 motor deg, maximum relative slope difference 0.20.
"""
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic, time_ns
from uuid import uuid4
import json

import mujoco as mj
import numpy as np

from .backend.dual_arm_control import (ITERATIONS, PARTICLES, TARGET_RESET_DISTANCE,
                                       AdaptiveLRScheduler)
from .backend.dm_motor_serial.h7 import (CAPTURE_HANGING, QUERY_CALIBRATION, SET_SOFT_LIMITS,
                                         BoardCalibration, board_limits_payload)
from .hardware import (H7_HANGING_Q0_RAD, MOTOR_ACCEL_MAX, MOTOR_SPEED_MAX, STILL,
                       Calibration, SerialArm, motor_to_model)
from .model import FrameHistory, Scene, capture_frames
from .records import Archive, Telemetry, atomic_write, identifier
from .rl_contract import PERIOD, action_target, constrain, observation
from .spatial import (ORIENTATION_ACCEPT, POSITION_ACCEPT, POSITION_ARRIVAL, REQUEST_INTERVAL,
                      SOLVE_BUDGET, IKJob, ReachSphere, Target, Targets, ik_controller,
                      nearby_target, reach_sphere, recheck, solve, target_error)
from .trajectory import Reference, plan

DT = PERIOD
SIM_V, SIM_A = 1.2, 3.
SIM_PSO_V, SIM_PSO_A, SIM_PSO_JERK = 1.5, 4., 24.  # simulation only, SI
REAL_V, REAL_A = .35, .75
JERK = 12.
FOLLOW_ERROR = .20
SETTLE_TIME, SETTLE_V = .25, .07
STATIONARY_START = .08
CAL_MIN_JOINT_DELTA_DEG = 2.
CAL_MIN_MOTOR_DELTA_DEG = .2
CAL_ZERO_TOLERANCE_DEG = .5
CAL_RATIO_REL_TOLERANCE = .20


@dataclass(frozen=True)
class DirectionSample:
    joint_deg: float  # Signed joint displacement from the reference pose.
    motor_deg: float  # Signed motor feedback displacement from the same pose.

    @property
    def slope(self):
        return self.motor_deg / self.joint_deg


@dataclass(frozen=True)
class CalibrationDraft:
    q0: tuple[float, ...]  # Preview axes, in model radians.
    m0: tuple[float, ...]  # Seven board channels, in motor degrees.
    zero_epoch: str | None
    samples: tuple[tuple[DirectionSample | None, DirectionSample | None], ...] = ((None, None),)*7

    def slope(self, slot):
        positive, negative = self.samples[slot]
        if positive is not None and negative is not None:
            return (positive.motor_deg-negative.motor_deg)/(positive.joint_deg-negative.joint_deg)


@dataclass
class Arm:
    axes: list
    reference: Reference
    tcp: str | None
    user_goal: np.ndarray
    active_goal: np.ndarray | None = None
    owner: str = "空闲"
    generation: int = 0
    curve: object = None
    elapsed: float = 0.
    moving: tuple = ()
    locks: dict = field(default_factory=dict)
    serial: SerialArm | None = None
    device: str | None = None
    identity: str | None = None
    calibration: Calibration | None = None
    flash_job: tuple[str, Future, bool] | None = None
    confirmed: bool = False
    actual: np.ndarray | None = None
    last: np.ndarray | None = None
    velocity: np.ndarray | None = None
    previous_sample: tuple | None = None
    complete_feedback: bool = False
    pose_valid: bool = False  # Full display pose, including legacy read-only feedback.
    acceleration: np.ndarray | None = None
    raw: tuple = ()
    stamp: float | None = None
    status: str = "空闲"
    algorithm: str = "PSO"
    policy: object = None
    previous_action: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float32))
    raw_action: np.ndarray | None = None
    result: object = None
    request: object = None
    cancel: Event | None = None
    pso_start: float = -np.inf
    pso_target: Target | None = None  # world target last submitted to the solver
    pso_check: object = None  # isolated FK workspace owned by the control loop
    reach: ReachSphere | None = None  # fixed hinge-chain geometry for the selected TCP
    anneal: AdaptiveLRScheduler = field(default_factory=AdaptiveLRScheduler)
    retries: int = 0
    parameters: tuple = (PARTICLES, ITERATIONS)
    applied_version: int = -1
    arrival_at: float | None = None
    teach_samples: list = field(default_factory=list)
    replay: deque = field(default_factory=deque)


@dataclass(frozen=True)
class ArmView:
    keys: tuple
    q0: tuple
    limits: tuple
    actual: tuple
    last: tuple
    velocity: tuple
    goal: tuple
    reference: tuple
    raw: tuple
    owner: str
    status: str
    connection: str
    pose_status: str
    tcp: tuple | None
    target: Target | None
    manual: Target | None
    locked: tuple
    device: str | None
    calibration: Calibration | None
    confirmed: bool
    identity: str | None
    metrics: tuple | None
    algorithm: str
    source: str
    tcp_key: str | None
    policy_ref: str | None
    board_calibration: BoardCalibration | None
    flash_busy: bool
    flash_pose: bool
    legacy_feedback: bool


@dataclass(frozen=True)
class View:
    session: str
    scene: Scene
    mode: str
    arms: dict
    qpos: np.ndarray
    mocap: np.ndarray
    frames: object
    preview_group: str | None
    calibration_draft: CalibrationDraft | None
    status: str


@dataclass(frozen=True)
class PreparedSession:
    scene: Scene
    mode: str
    session: str
    arms: dict
    targets: Targets
    frames: FrameHistory
    collision_data: mj.MjData


def immutable(vector):
    value = np.asarray(vector).copy()
    value.setflags(write=False)
    return value


class Runtime:
    def __init__(self, scene="dual", archive=None, serial_factory=SerialArm):
        self.archive = archive or Archive()
        self.serial_factory = serial_factory
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="arm-IK")
        self.telemetry = Telemetry()
        self.retired_links = []
        self.status = "就绪"
        self._install(self._prepare_session(Scene(scene, self.archive), "simulation"))

    @staticmethod
    def _prepare_session(scene, mode):
        session = uuid4().hex
        targets, arms = Targets(session), {}
        for group, axes in scene.axes.items():
            q = scene.data.qpos[[j.qpos for j in axes]].copy()
            candidates = scene.hardware_tcps(group) if mode == "hardware" else scene.tcps[group]
            tcp = next(iter(candidates), None)
            arms[group] = Arm(axes, Reference.stationary(q), tcp, q.copy())
            if tcp and (mode == "simulation" or len(scene.axes) > 1):
                point = tuple(scene.pose(scene.data, tcp)[:3, 3])
                now = monotonic()
                targets.publish(group, Target(session, "manual", group, now, point))
                scene.data.mocap_pos[scene.marker(group)] = point
                if mode == "simulation":
                    targets.publish(group, Target(session, "ball", group, now, point))
        return PreparedSession(scene, mode, session, arms, targets, FrameHistory(session), mj.MjData(scene.model))

    def _install(self, candidate):
        self.scene, self.mode, self.session = candidate.scene, candidate.mode, candidate.session
        self.data, self.collision_data = candidate.scene.data, candidate.collision_data
        self.arms, self.targets, self.frame_history = candidate.arms, candidate.targets, candidate.frames
        self.preview = self.preview_group = self.draft = None

    def switch(self, name, mode):
        if mode not in ("simulation", "hardware"):
            raise ValueError("运行模式无效")
        try:
            from .compatibility import prepare_scene
            prepare_scene(self.archive, name)
            scene = Scene(name, self.archive, h7_mount=mode == "hardware")
            if mode == "hardware" and scene.tcp_revision:
                raise ValueError("自定义 TCP 模型版本需要实体工具验证，目前用于仿真")
            if mode == "hardware" and scene.assembly:
                raise ValueError("组件树场景需要对应的实体装配和设备映射，当前请用于仿真")
            if mode == "hardware" and scene.joint_layout is not None:
                raise ValueError("自定义控制组需要对应设备映射，当前请用于仿真")
            candidate = self._prepare_session(scene, mode)
        except Exception:
            self.stop_all()
            raise
        self.stop_all()
        links = tuple(arm.serial for arm in self.arms.values() if arm.serial is not None)
        for group in self.arms:
            self.disconnect(group, wait=True)
        for link in links:
            if link.live or link.status != "已断开":
                raise ValueError("旧连接未确认结束，保留当前会话并锁定运动")
        rows = [row for row in self.telemetry.rows if row["session"] == self.session]
        if rows:
            Telemetry.export(self.archive.root/"recordings"/(self.session+".json"), rows)
        self._install(candidate)
        self.status = "场景已加载，任务已清除"

    def compatibility(self, name, _request_id=None):
        from .compatibility import Finding, inspect
        bindings = {}
        if name == self.scene.name:
            for group, arm in self.arms.items():
                if not arm.device:
                    continue
                status, code, action = ("needs_validation", "DEVICE_CONFIRM", "核对本次零位和新鲜反馈")
                reason = f"设备 {arm.device}"
                if arm.calibration is None:
                    status, code, action = ("missing", "CALIBRATION_MISSING", "选择有效标定版本")
                else:
                    reason += f"，标定 {arm.calibration.ref}"
                bindings[group] = Finding("设备", group, status, code, reason, action)
        return inspect(self.archive, name, hardware_bindings=bindings, active_scene=self.scene)

    def close(self):
        for group in self.arms:
            self.disconnect(group)
        for line in self.retired_links:
            line.close(wait=True)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def q0(self, arm):
        origin = (arm.calibration.q0 if arm.calibration else
                  H7_HANGING_Q0_RAD if self._live_board_mapping(arm) else None)
        return np.array([origin[j.motor] if origin is not None and j.motor is not None
                         else self.scene.default_q[j.qpos] for j in arm.axes])

    def limits(self, arm):
        bounds = np.array([(j.lower, j.upper) for j in arm.axes]).reshape(-1, 2)
        speed = np.full(len(arm.axes), SIM_V if self.mode == "simulation" else REAL_V)
        acc = np.full(len(arm.axes), SIM_A if self.mode == "simulation" else REAL_A)
        board = self._board_report(arm)
        for i, j in enumerate(arm.axes):
            if self.mode == "hardware" and arm.calibration and j.motor is not None:
                bounds[i] = arm.calibration.bounds(j, board)
                ratio = abs(arm.calibration.multiplier[j.motor])
                speed[i] = min(speed[i], MOTOR_SPEED_MAX/ratio)
                acc[i] = min(acc[i], MOTOR_ACCEL_MAX/ratio)
            if i in arm.locks:
                bounds[i] = arm.locks[i]
        return bounds[:, 0], bounds[:, 1], speed, acc

    def actual(self, arm):
        if self.mode == "simulation":
            return (self.data.qpos[[j.qpos for j in arm.axes]].copy(),
                    self.data.qvel[[j.dof for j in arm.axes]].copy())
        invalid = np.full(len(arm.axes), np.nan)
        return (arm.actual if arm.actual is not None else invalid,
                arm.velocity if arm.velocity is not None else invalid)

    def _hold(self, arm):
        if arm.serial:
            arm.serial.stop()
        arm.curve, arm.active_goal, arm.moving = None, None, ()
        arm.reference = Reference.stationary(self.actual(arm)[0])

    def _idle(self, arm, status):
        if arm.cancel:
            arm.cancel.set()
        arm.generation += 1
        arm.request = arm.cancel = arm.arrival_at = None
        arm.owner, arm.status = "空闲", status
        arm.result = arm.raw_action = None
        arm.reach = arm.pso_check = None
        arm.replay.clear()
        self._hold(arm)

    def stop(self, group):
        self._idle(self.arms[group], "已停止，当前位置保持")

    def stop_all(self):
        for group in self.arms:
            self.stop(group)

    def _frame(self, arm):
        return arm.serial.feedback if arm.serial and arm.serial.live else None

    def _board(self, arm):
        frame = self._frame(arm)
        return frame.identity if frame else None

    def _board_report(self, arm):
        frame = self._frame(arm)
        received = getattr(arm.serial, "board_calibration", None)
        if received and frame and received[0] == frame.identity and (not arm.identity or arm.identity == frame.identity):
            return received[1]

    def _live_board_mapping(self, arm):
        if self.scene.name != "arm4":
            return None
        board = self._board_report(arm)
        if board is not None and board.calibrated and self._board_zero_is_current(arm):
            return board

    def _check_board_mapping(self, group, arm, candidate):
        if arm.flash_job:
            raise ValueError("请等待读回 Flash 配置")
        if getattr(arm.serial, "flash_uncertain", False):
            raise ValueError("上次 Flash 写入未确认，请重新读取并重试写入，或复位板卡后重连")
        board = self._board_report(arm)
        if candidate.board_reference is not None and (board is None or board.reference != candidate.board_reference):
            raise ValueError("Flash 零位或极性已变更或未读取，请重新导入标定")
        candidate.check(self.scene, group, arm.device, board)

    def connect(self, group, port, device=None):
        if self.mode != "hardware":
            raise ValueError("请先切到实机控制")
        arm = self.arms[group]
        if not port or any(s.serial and s.serial.port.upper() == port.upper()
                           for s in self.arms.values() if s is not arm):
            raise ValueError("请选择 COM 口，左右臂不得共用")
        expected = None
        if device:
            fields, _ = self.archive.load("devices", device)
            if (fields["model_ref"], fields["signature"], fields["group"]) != (
                    self.scene.model_ref, self.scene.registry.signature(group), group):
                raise ValueError("设备档案与场景或关节映射不相容")
            expected = fields["identity"]
            if any(s.identity == expected for s in self.arms.values() if s is not arm):
                raise ValueError("两只臂不能绑定同一板卡身份")
        self.disconnect(group)
        self.retired_links = [s for s in self.retired_links if s.live]
        if any(s.port.upper() == port.upper() for s in self.retired_links):
            raise ValueError("串口正在释放，请稍后重试")
        if not device or device != arm.device:
            arm.calibration = None
            self._reset_hardware_pose(arm)
        arm.device, arm.identity = device, expected
        arm.serial = self.serial_factory(port, expected)

    def register_device(self, group, identity):
        arm = self.arms[group]
        board = self._board(arm)
        if not board or not arm.serial:
            raise ValueError("等待 H7 带身份的反馈")
        if not self.scene.builtin or not any(j.motor is not None for j in arm.axes):
            raise ValueError("当前场景没有已确认的 H7 映射")
        if any(s.identity == board for s in self.arms.values() if s is not arm):
            raise ValueError("两只臂不能绑定同一板卡身份")
        if self.preview_group == group:
            self.finish_calibration()
        self.stop(group)
        fields = {"identity": board, "group": group, "port_hint": arm.serial.port,
                  "protocol": "h7-timed-2", "model_ref": self.scene.model_ref,
                  "signature": self.scene.registry.signature(group),
                  "motors": {j.key: {"id": j.motor+1, "fdcan": 2 if j.motor in (0, 2, 3) else 1}
                             for j in arm.axes if j.motor is not None}}
        arm.device = self.archive.save("devices", identity, fields)
        arm.identity = arm.serial.expected_identity = board
        arm.calibration, arm.confirmed = None, False
        self._reset_hardware_pose(arm)
        self.status = f"已保存设备 {arm.device}"
        return arm.device

    def disconnect(self, group, *, wait=False):
        arm = self.arms[group]
        if self.preview_group == group:
            self.finish_calibration()
        self.stop(group)
        if arm.serial:
            arm.serial.close(wait=wait)
            self.retired_links.append(arm.serial)
        arm.serial = None
        arm.flash_job = None
        arm.raw = ()
        arm.confirmed = arm.complete_feedback = arm.pose_valid = False
        arm.actual = arm.velocity = arm.acceleration = arm.previous_sample = None

    def load_calibration(self, group, ref):
        arm = self.arms[group]
        self.stop(group)
        if not arm.device or self._board(arm) != arm.identity:
            raise ValueError("请先连接并确认板卡身份")
        candidate = Calibration.read(self.archive, ref, self.scene, group, arm.device)
        if candidate.zero_epoch != self._zero_epoch(arm):
            raise ValueError("电机存零已改变角度基准，请重新完整标定")
        self._check_board_mapping(group, arm, candidate)
        if candidate != arm.calibration:
            self._reset_hardware_pose(arm)
        arm.calibration = candidate
        arm.confirmed = False

    def _zero_epoch(self, arm):
        identity = arm.identity or self._board(arm)
        if not identity:
            return None
        file = self.archive.root / "invalidations" / (identifier(identity) + ".txt")
        return file.read_text(encoding="utf-8").strip() if file.is_file() else None

    def hardware_zero(self, group, index):
        arm = self.arms[group]
        if self.preview is not None or arm.flash_job:
            raise ValueError("请先退出标定预览并等待 Flash 操作完成")
        if index is None or arm.axes[index].motor is None:
            raise ValueError("请选择一个已安装实体轴")
        self.stop_all()
        slot = arm.axes[index].motor
        self._calibration_feedback(arm, (slot,))
        epoch = uuid4().hex
        path = self.archive.root / "invalidations" / (identifier(arm.identity) + ".txt")
        atomic_write(path, epoch.encode())
        arm.calibration, arm.confirmed = None, False
        self._reset_hardware_pose(arm)
        arm.serial.zero(slot)
        arm.status = "存零已请求。旧映射已失效，请核验回读并重新标定"

    def confirm_hardware(self, group):
        arm = self.arms[group]
        self.stop(group)
        if not arm.calibration:
            raise ValueError("请先加载标定")
        self._check_board_mapping(group, arm, arm.calibration)
        self._calibration_feedback(arm)
        arm.confirmed = True
        arm.status = "本次机械零位与安装已确认"

    def enable(self, group, enabled, index=None):
        arm = self.arms[group]
        if not arm.serial or not arm.serial.live:
            raise ValueError("实机串口未连接")
        frame = self._frame(arm)
        if frame and frame.ages is None:
            raise ValueError("原版 H7 的 0x81 反馈用于姿态显示，请在达妙网页操作电机")
        self.stop(group)
        axes = arm.axes if index is None else [arm.axes[index]]
        slots = tuple(j.motor for j in axes if j.motor is not None)
        if enabled:
            if self.preview is not None or arm.flash_job or not arm.confirmed or not arm.calibration:
                raise ValueError("请结束标定预览并确认实机标定")
            q, _ = self.actual(arm)
            lower, upper, *_ = self.limits(arm)
            for i, joint in enumerate(arm.axes):
                if joint.motor in slots and not lower[i] <= q[i] <= upper[i]:
                    raise ValueError(f"{joint.key} 当前反馈无效或超限")
        arm.serial.request(enabled, slots)

    def _calibration_feedback(self, arm, slots=tuple(range(7))):
        frame = self._frame(arm)
        if not frame or not arm.identity or frame.identity != arm.identity or not frame.valid_group(monotonic(), slots):
            raise ValueError("没有身份匹配且足够新鲜的电机反馈")
        if any(abs(frame.states[i].velocity_rad_s) > STILL or frame.states[i].state != 0 for i in slots):
            raise ValueError("请在可靠支撑下确认电机静止并失能")
        return frame

    def begin_calibration(self, group):
        if self.mode != "hardware":
            raise ValueError("标定需要实机模式")
        arm = self.arms[group]
        if arm.flash_job:
            raise ValueError("请等待板卡 Flash 操作完成")
        if not arm.device or [j.motor for j in arm.axes if j.motor is not None] != list(range(7)):
            raise ValueError("请先在硬件页登记当前臂的 H7 板卡")
        self.stop_all()
        self._calibration_feedback(arm)
        self.preview = mj.MjData(self.scene.model)
        self.preview.qpos[:] = self.data.qpos
        self.preview_group, self.draft = group, None
        mj.mj_forward(self.scene.model, self.preview)

    def adjust_preview(self, group, values):
        if self.preview is None or group != self.preview_group:
            raise ValueError("尚未开始该臂的标定预览")
        if self.draft is not None:
            raise ValueError("标定零位已记录，如需修改请退出后重新进入预览")
        values = np.deg2rad(values)
        axes = self.arms[group].axes
        if len(values) != len(axes) or not np.isfinite(values).all():
            raise ValueError("预览关节角无效")
        for j, q in zip(axes, values):
            if not j.lower <= q <= j.upper:
                raise ValueError(f"{j.key} 预览越限")
            self.preview.qpos[j.qpos] = q
        mj.mj_kinematics(self.scene.model, self.preview)

    def capture_calibration_zero(self, group, values):
        if self.preview is None or group != self.preview_group:
            raise ValueError("尚未开始标定预览")
        arm = self.arms[group]
        frame = self._calibration_feedback(arm)
        self.adjust_preview(group, values)
        self.draft = CalibrationDraft(tuple(self.preview.qpos[j.qpos] for j in arm.axes),
                                     tuple(s.position_deg for s in frame.states), self._zero_epoch(arm))

    def _calibration_direction_pose(self, group, slot, joint_deg):
        if group != self.preview_group or self.draft is None:
            raise ValueError("请先记录当前臂的标定零位")
        if not 0 <= slot < 7:
            raise ValueError("请选择 J1–J7 中的一个实体轴")
        if not np.isfinite(joint_deg) or abs(joint_deg) < CAL_MIN_JOINT_DELTA_DEG:
            raise ValueError(f"请填写距零位的实测关节转角（至少 {CAL_MIN_JOINT_DELTA_DEG:g}°）")
        axes = self.arms[group].axes
        index = next(i for i, joint in enumerate(axes) if joint.motor == slot)
        joint = axes[index]
        q = np.array(self.draft.q0)
        q[index] += np.deg2rad(joint_deg)
        if not joint.lower <= q[index] <= joint.upper:
            raise ValueError(f"{joint.key} 该方向的角度越过模型限位，请减小转角")
        return q

    def preview_calibration_direction(self, group, slot, joint_deg):
        q = self._calibration_direction_pose(group, slot, joint_deg)
        self.preview.qpos[[j.qpos for j in self.arms[group].axes]] = q
        mj.mj_kinematics(self.scene.model, self.preview)

    def capture_calibration_direction(self, group, slot, joint_deg):
        self._calibration_direction_pose(group, slot, joint_deg)
        draft, arm = self.draft, self.arms[group]
        if draft.zero_epoch != self._zero_epoch(arm):
            raise ValueError("电机存零基准已改变，请退出后重新记录标定零位")
        frame = self._calibration_feedback(arm)
        delta = np.array([s.position_deg for s in frame.states]) - draft.m0
        if np.any(np.abs(np.delete(delta, slot)) > CAL_ZERO_TOLERANCE_DEG):
            raise ValueError("其他轴未回到标定零位，请保持其余轴在零位后重试")
        if abs(delta[slot]) < CAL_MIN_MOTOR_DELTA_DEG:
            raise ValueError(f"J{slot+1} 电机角变化不足 {CAL_MIN_MOTOR_DELTA_DEG:g}°，请移动后重试")
        sample = DirectionSample(float(joint_deg), float(delta[slot]))
        side = int(joint_deg < 0)
        pair = list(draft.samples[slot])
        other = pair[1-side]
        if other is not None:
            if np.sign(sample.motor_deg) == np.sign(other.motor_deg):
                raise ValueError(f"J{slot+1} 两次电机角在零位同侧，请核对正负方向后重采")
            if abs(sample.slope-other.slope) > CAL_RATIO_REL_TOLERANCE * max(abs(sample.slope), abs(other.slope)):
                raise ValueError(f"J{slot+1} 正负向倍率差异过大，请核对实测转角后重采")
        pair[side] = sample
        samples = list(draft.samples)
        samples[slot] = tuple(pair)
        self.draft = replace(draft, samples=tuple(samples))

    def save_calibration(self, group, motor_min=(), motor_max=(), margin_deg=(), *, fast=False):
        arm = self.arms[group]
        if self.preview is None or group != self.preview_group or not arm.device:
            raise ValueError("先绑定设备并进入标定预览")
        frame = self._calibration_feedback(arm)
        live = np.array([s.position_deg for s in frame.states])
        epoch = self._zero_epoch(arm)
        if fast:
            old = arm.calibration
            if old is None or old.zero_epoch != epoch:
                raise ValueError("快速标定需加载已验证旧档案")
            q0, m0 = old.q0, live
            direction, ratio, motor_min, motor_max = old.direction, old.ratio, old.motor_min, old.motor_max
            margin_deg = np.rad2deg(old.margin)
        else:
            draft = self.draft
            if draft is None or draft.zero_epoch != epoch:
                raise ValueError("请先记录当前电机基准下的标定零位")
            slopes = [draft.slope(slot) for slot in range(7)]
            if None in slopes:
                raise ValueError("请完成七轴的正向和负向采集")
            q0 = [draft.q0[i] for i, j in enumerate(arm.axes) if j.motor is not None]
            m0 = draft.m0
            if not np.allclose(live, m0, atol=CAL_ZERO_TOLERANCE_DEG, rtol=0):
                raise ValueError("保存前请将七轴恢复到标定零位并保持静止")
            direction, ratio = np.sign(slopes), np.abs(slopes)
        fields = dict(device=arm.device, model_ref=self.scene.model_ref, group=group,
                      joint_sig=self.scene.registry.signature(group), q0=tuple(q0), m0=tuple(m0),
                      direction=tuple(direction), ratio=tuple(ratio), motor_min=tuple(motor_min),
                      motor_max=tuple(motor_max), margin=tuple(np.deg2rad(margin_deg)),
                      zero_epoch=epoch)
        candidate = Calibration("", **fields)
        self._check_board_mapping(group, arm, candidate)
        board = self._board_report(arm)
        for j in arm.axes:
            if j.motor is not None:
                lo, hi = candidate.bounds(j, board)
                if not lo <= candidate.to_model(live[j.motor], j.motor) <= hi:
                    raise ValueError(f"{j.key} 当前姿态越出新标定安全限位")
        ref = self.archive.save("calibrations", arm.device.split("/")[0], fields)
        self._reset_hardware_pose(arm)
        arm.calibration = Calibration(ref, **fields)
        arm.confirmed = True
        self.finish_calibration()
        self.status = f"已原子保存标定 {ref}"
        return ref

    def capture_limit(self, group, slot, ui_column=None):
        if group != self.preview_group or self.draft is None:
            raise ValueError("请先记录当前臂的标定零位")
        if not 0 <= slot < 7:
            raise ValueError("请选择 J1–J7 中的一个实体轴")
        return ui_column, self._calibration_feedback(self.arms[group]).states[slot].position_deg

    def finish_calibration(self):
        if self.preview is not None:
            self.stop_all()
        self.preview = self.preview_group = self.draft = None

    def refresh_board_calibration(self, group):
        self._start_flash(group, "读取达妙 Flash")

    def use_board_pose(self, group):
        arm = self.arms[group]
        if self.preview is not None or arm.flash_job or not self._live_board_mapping(arm):
            raise ValueError("请退出标定预览并确认板卡已有可用的下垂零位")
        self._idle(arm, "使用板卡 Flash 显示姿态，运动待确认")
        arm.calibration, arm.confirmed = None, False
        arm.previous_sample = None

    def capture_board_hanging(self, group):
        self._start_flash(group, "下垂零位", QUERY_CALIBRATION, CAPTURE_HANGING)

    def flip_board_polarity(self, group, slot):
        board = self._board_report(self.arms[group])
        if board is None or not board.calibrated or not 0 <= slot < 7:
            raise ValueError("请读取板卡并完成下垂零位标定，再选择 J1–J7")
        self._start_flash(group, f"J{slot+1} 极性", QUERY_CALIBRATION, board.flip(slot))

    def save_board_limits(self, group, limits):
        self._start_flash(group, "七轴板端软限位", SET_SOFT_LIMITS, board_limits_payload(limits))

    def _start_flash(self, group, name, command=None, payload=b""):
        arm = self.arms[group]
        frame = self._frame(arm)
        if self.mode != "hardware" or frame is None or (arm.identity and frame.identity != arm.identity):
            raise ValueError("请在硬件页连接 H7 并等待读到反馈")
        if self.preview is not None or arm.flash_job:
            raise ValueError("请退出档案标定预览并等候当前 Flash 操作完成")
        before = self._board_report(arm)
        if command is not None:
            if not arm.device or not arm.identity:
                raise ValueError("请先登记支持 0x84 的 H7 板卡")
            if before is None:
                raise ValueError("请先读取板卡 Flash 配置")
            self._calibration_feedback(arm)
        self.stop(group)
        arm.confirmed = False
        capture = command == QUERY_CALIBRATION and payload == CAPTURE_HANGING
        arm.flash_job = (name, arm.serial.flash(command, payload, before), capture)
        arm.status = f"正在处理 {name}，请等待板卡回读"

    def _flash_epoch_file(self, arm):
        return self.archive.root / "invalidations" / (identifier(arm.identity or self._board(arm)) + ".flash.txt")

    def _board_zero_is_current(self, arm):
        epoch = self._zero_epoch(arm)
        if not epoch:
            return True
        try:
            return self._flash_epoch_file(arm).read_text(encoding="utf-8").strip() == epoch
        except FileNotFoundError:
            return False

    def _finish_flash(self, arm):
        name, future, capture = arm.flash_job
        if not future.done():
            return
        arm.flash_job = None
        try:
            future.result()
            if capture and (epoch := self._zero_epoch(arm)):
                atomic_write(self._flash_epoch_file(arm), epoch.encode())
        except (OSError, ValueError) as error:
            arm.status = f"{name}失败：{error}。请核对板卡和反馈后重新读取。"
        else:
            arm.status = f"{name}已收到板卡回读，请在标定页核对"

    def import_board_calibration(self, group, margin_deg):
        arm = self.arms[group]
        if self.scene.name != "arm4" or group != "arm":
            raise ValueError("达妙下垂标定对应内置 arm4 单臂 CAD 坐标")
        if self.preview is not None or not arm.device or arm.flash_job:
            raise ValueError("请结束标定预览并登记当前板卡")
        frame = self._calibration_feedback(arm)
        report = self._board_report(arm)
        if not report or not report.calibrated:
            raise ValueError("缺少身份匹配的达妙 Flash 下垂标定，请重新读取或采集下垂零位")
        epoch = self._zero_epoch(arm)
        if not self._board_zero_is_current(arm):
            raise ValueError("电机已重新存零，请先在标定页重新采集 Flash 下垂零位")
        fields = dict(device=arm.device, model_ref=self.scene.model_ref, group=group,
                      joint_sig=self.scene.registry.signature(group), q0=H7_HANGING_Q0_RAD,
                      m0=report.zero_deg, direction=report.direction, ratio=(1.,)*7,
                      motor_min=report.min_deg, motor_max=report.max_deg,
                      margin=(float(np.deg2rad(margin_deg)),)*7, zero_epoch=epoch,
                      board_reference=report.reference)
        candidate = Calibration("", **fields)
        self._check_board_mapping(group, arm, candidate)
        for joint in arm.axes:
            slot = joint.motor
            lo, hi = candidate.bounds(joint)
            if not lo <= candidate.to_model(frame.states[slot].position_deg, slot) <= hi:
                raise ValueError(f"{joint.key} 当前角度越出标定有效行程")
        self.stop(group)
        ref = self.archive.save("calibrations", arm.device.split("/")[0], fields)
        self._reset_hardware_pose(arm)
        arm.calibration = Calibration(ref, **fields)
        arm.confirmed = False
        self.status = f"已保存 H7 运动标定 {ref}，请确认本次零位"
        return ref


    def movable(self, arm):
        return [i for i, j in enumerate(arm.axes) if i not in arm.locks and
                (self.mode == "simulation" or j.motor is not None)]

    def spatial_indices(self, arm):
        return [i for i in self.movable(arm) if arm.axes[i].spatial]

    def feedback_complete(self):
        return all(arm.complete_feedback for arm in self.arms.values())

    def _check_ready(self, arm, indices):
        if self.preview is not None:
            raise ValueError("标定预览期间运动锁定")
        if self.mode == "hardware" and not arm.calibration and self._live_board_mapping(arm):
            raise ValueError("当前为 H7 Flash 实时姿态，运动前须保存并确认运动标定")
        q, v = self.actual(arm)
        lo, hi, _, _ = self.limits(arm)
        if any(not lo[i]-1e-7 <= q[i] <= hi[i]+1e-7 or not np.isfinite(v[i]) for i in indices):
            raise ValueError("实际关节反馈无效或已超限")
        if self.mode == "hardware":
            if not self.feedback_complete():
                raise ValueError("当前场景的实体臂需要新鲜反馈；单台设备请选择单臂场景")
            if not arm.confirmed or not arm.calibration or self._board(arm) != arm.identity:
                raise ValueError("设备身份、标定或本次机械零位未确认")
            for i in indices:
                j = arm.axes[i]
                if (j.motor is None or not arm.raw or arm.raw[j.motor].state != 1 or
                        max(arm.raw[j.motor].mos_temp, arm.raw[j.motor].coil_temp) >= 80):
                    raise ValueError(f"{j.key} 未安装、失能或触发电机保护")
            if arm.active_goal is not None and any(abs(arm.reference.q[i]-q[i]) > FOLLOW_ERROR
                                                   for i in indices):
                raise ValueError("实机跟随偏差超过阈值")
        return q, v

    def _collides(self, groups):
        self.collision_data.qpos[:] = self.data.qpos
        for arm, q in groups:
            for i, j in enumerate(arm.axes):
                if np.isfinite(q[i]):
                    self.collision_data.qpos[j.qpos] = q[i]
        mj.mj_kinematics(self.scene.model, self.collision_data)
        return self.scene.collision(self.collision_data)

    def _plan(self, arm, goal, source, indices):
        if not indices:
            raise ValueError("没有可参与运动的关节")
        goal = np.asarray(goal, dtype=float).copy()
        if goal.shape != arm.user_goal.shape:
            raise ValueError("目标关节序列维度不匹配")
        q, v = self._check_ready(arm, indices)
        lower, upper, speed, acc = self.limits(arm)
        base = np.where(np.isfinite(q), q, [self.data.qpos[j.qpos] for j in arm.axes])
        start = Reference.stationary(base)
        if arm.curve is not None or arm.active_goal is not None:
            if np.any(abs(arm.reference.q[indices]-q[indices]) > FOLLOW_ERROR):
                raise ValueError("参考与实测偏差过大，请停止后重新起步")
            start.q[indices] = arm.reference.q[indices]
            start.v[indices] = arm.reference.v[indices]
            start.a[indices] = arm.reference.a[indices]
        else:
            if np.any(abs(v[indices]) > STATIONARY_START):
                raise ValueError("请等待关节稳定后再起步")
            start.q[indices] = np.clip(start.q[indices], lower[indices], upper[indices])
            start.v[indices] = v[indices]
        rest = sorted(set(range(len(q)))-set(indices))
        lower[rest] = upper[rest] = goal[rest] = start.q[rest]
        jerk = JERK
        if self.mode == "simulation" and source == "PSO":
            speed[indices], acc[indices], jerk = SIM_PSO_V, SIM_PSO_A, SIM_PSO_JERK
        curve = plan(start, goal, lower, upper, speed, acc, jerk,
                     collision=lambda sample: self._collides([(arm, sample)]))
        arm.owner, arm.active_goal, arm.moving = source, goal, tuple(indices)
        arm.curve, arm.elapsed, arm.reference = curve, 0., start
        arm.status = f"轨迹执行中，规划时长 {curve.duration:.2f} s"

    def set_joint(self, group, index, degrees):
        self.set_joints(group, {index: degrees})

    def set_joints(self, group, degrees):
        arm = self.arms[group]
        if arm.owner not in ("空闲", "手动"):
            raise ValueError("请先停止当前算法或示教")
        movable = self.movable(arm)
        if not degrees or any(i not in movable for i in degrees):
            raise ValueError("该轴已固定或未安装")
        q, _ = self.actual(arm)
        goal = arm.active_goal.copy() if arm.active_goal is not None and arm.owner == "手动" else q.copy()
        q0 = self.q0(arm)
        for i, value in degrees.items():
            goal[i] = q0[i]+np.deg2rad(value)
        indices = [i for i in movable if i in degrees or i in arm.moving and arm.owner == "手动"]
        self._plan(arm, goal, "手动", indices)
        for i in degrees:
            arm.user_goal[i] = goal[i]

    def move_pose(self, group, values=None):
        arm = self.arms[group]
        if arm.owner not in ("空闲", "手动"):
            raise ValueError("请先停止当前控制源")
        goal = self.q0(arm) if values is None else np.asarray(values, dtype=float)
        indices = self.movable(arm)
        self._plan(arm, goal, "手动", indices)
        arm.user_goal[indices] = goal[indices]

    def fix(self, group, index, locked):
        arm = self.arms[group]
        self.stop(group)
        if locked:
            j = arm.axes[index]
            q = self.data.qpos[j.qpos] if j.motor is None and self.mode == "hardware" else self.actual(arm)[0][index]
            if not np.isfinite(q):
                raise ValueError("关节缺少可用于固定的反馈")
            arm.locks[index] = float(q)
        else:
            arm.locks.pop(index, None)

    def save_pose(self, group, label):
        arm = self.arms[group]
        q = self.actual(arm)[0]
        if any(not np.isfinite(q[i]) for i in self.movable(arm)):
            raise ValueError("可动关节的实际角度尚不可用")
        q = np.where(np.isfinite(q), q, [self.data.qpos[j.qpos] for j in arm.axes])
        payload = {"model": self.scene.model_ref, "group": group,
                   "joint_keys": [j.key for j in arm.axes], "q_rad": q.tolist()}
        path = self.archive.root / "poses" / f"{identifier(label)}.json"
        atomic_write(path, json.dumps(payload).encode())
        return str(path)

    def _check_motion_file(self, group, source):
        if (source["model"], source["group"], source["joint_keys"]) != (
                self.scene.model_ref, group, [j.key for j in self.arms[group].axes]):
            raise ValueError("文件与当前模型或关节序列不同")

    def load_pose(self, group, path):
        source = json.loads(Path(path).read_text(encoding="utf-8"))
        self._check_motion_file(group, source)
        self.move_pose(group, source["q_rad"])

    def teach(self, group, active):
        arm = self.arms[group]
        self.stop(group)
        if active:
            if self.mode != "simulation":
                raise ValueError("失重示教仅用于仿真")
            arm.owner, arm.status = "示教", "失重示教中，使用外力按钮移动关节"
            arm.teach_samples = []
        else:
            arm.status = f"示教结束，共 {len(arm.teach_samples)} 个样本"

    def jog_teach(self, group, index, torque):
        arm = self.arms[group]
        if self.mode != "simulation" or arm.owner != "示教" or index not in self.movable(arm):
            raise ValueError("先开启纯仿真失重示教并选中可动轴")
        if not np.isfinite(torque) or abs(torque) > 3:
            raise ValueError("仿真外力上限 3 N·m")
        j = arm.axes[index]
        self.data.qfrc_applied[j.dof] += torque
        mj.mj_step(self.scene.model, self.data, nstep=5)

    def save_teach(self, group, path):
        arm = self.arms[group]
        if not arm.teach_samples:
            raise ValueError("尚无示教数据")
        payload = {"model": self.scene.model_ref, "group": group, "sample_interval_s": .20,
                   "joint_keys": [j.key for j in arm.axes], "q_rad": arm.teach_samples}
        atomic_write(path, json.dumps(payload).encode())

    def replay(self, group, path):
        arm = self.arms[group]
        self.stop(group)
        source = json.loads(Path(path).read_text(encoding="utf-8"))
        self._check_motion_file(group, source)
        samples = np.asarray(source["q_rad"], dtype=float)
        if not (samples.ndim == 2 and 0 < len(samples) <= 3000 and
                samples.shape[1] == len(arm.axes) and np.isfinite(samples).all()):
            raise ValueError("轨迹文件格式无效")
        selected = [samples[0]]
        for q in samples:
            if np.any(abs(q-selected[-1]) >= .025):
                selected.append(q)
        if np.any(samples[-1] != selected[-1]):
            selected.append(samples[-1])
        self._plan(arm, selected[0], "回放", self.movable(arm))
        arm.replay.extend(selected[1:])

    def set_target(self, group, xyz, quat=None, frame="world"):
        now = monotonic()
        if frame != "world":
            if self.mode == "hardware" and not self.feedback_complete():
                raise ValueError("坐标转换缺少实机动态反馈")
            frames = capture_frames(self.scene.model, self.data, self.session, now)
            xyz = frames.point(xyz, "world", frame)
            if quat is not None:
                rotation = np.empty(9)
                transformed = np.empty(4)
                mj.mju_quat2Mat(rotation, np.asarray(quat, dtype=float))
                world_rotation = frames.lookup("world", frame)[:3, :3] @ rotation.reshape(3, 3)
                mj.mju_mat2Quat(transformed, world_rotation.flatten())
                quat = transformed
        quaternion = None if quat is None else tuple(quat)
        self.targets.publish(group, Target(self.session, "manual", group, now, tuple(xyz), quaternion))
        self.data.mocap_pos[self.scene.marker(group)] = xyz
        if self.mode == "simulation":
            self.targets.publish(group, Target(self.session, "ball", group, now, tuple(xyz), quaternion))

    def edit_ball(self, session, group, *, xyz=None, quaternion=None):
        if (session != self.session or group not in self.arms
                or self.targets.sources.get(group, "manual") == "stereo"):
            return
        arm = self.arms[group]
        if self.mode == "hardware" and (len(self.arms) != 1 or arm.algorithm != "PSO"
                                        or self.preview is not None or self.tcp(arm) is None):
            return
        current = self.targets.get(group, monotonic(), source="manual")[1]
        if current is None or (quaternion is not None and current.quaternion is None):
            return
        self.set_target(group, current.xyz if xyz is None else xyz,
                        current.quaternion if quaternion is None else quaternion)

    def align_target(self, group):
        arm = self.arms[group]
        pose = self.tcp(arm)
        if arm.owner != "空闲" or pose is None:
            raise ValueError("只有待机且 TCP 有效时可对准")
        self.set_target(group, pose[:3, 3])

    def set_source(self, group, source):
        self.stop(group)
        self.targets.select(group, source)

    def publish_stereo(self, group, packet, session):
        if not packet or session != self.session or self.mode != "simulation":
            return
        target = tuple(packet["position_world_m"]) if packet.get("valid") else None
        self.targets.publish(group, Target(session, "stereo", packet.get("logical_target_id") or group,
                                           packet["capture_monotonic_ns"]/1e9, target,
                                           capture_frame=packet["coordinate_frame"], capture_id=packet["frame_id"]))

    def edit_vision_ball(self, session, xyz):
        marker = self.scene.stereo_mocap
        if session != self.session or self.mode != "simulation" or marker is None:
            return
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("感知球位置无效")
        self.data.mocap_pos[marker] = xyz

    def set_tcp(self, group, key):
        self.stop(group)
        arm = self.arms[group]
        if self.mode == "hardware" and key not in self.scene.hardware_tcps(group):
            raise ValueError("实机 TCP 需要已确认的实体工具及依赖关节")
        if self.mode == "simulation" and key not in self.scene.tcps[group] + self.scene.tcp_candidates(group):
            raise ValueError("TCP 锚点无效或属于其他控制组")
        arm.tcp, arm.policy = key, None

    def parameters(self, group, particles, iterations):
        arm = self.arms[group]
        if arm.owner != "空闲" or not 8 <= particles <= 80 or not 4 <= iterations <= 80:
            raise ValueError("待机时可设置粒子 8–80、迭代 4–80")
        arm.parameters = (int(particles), int(iterations))

    def choose_algorithm(self, group, algorithm):
        self.stop(group)
        if algorithm not in ("PSO", "PPO", "SAC"):
            raise ValueError("空间算法无效")
        self.arms[group].algorithm = algorithm

    def set_policy(self, group, algorithm, path, legacy=False):
        from .policy import load_policy
        self.choose_algorithm(group, algorithm)
        arm = self.arms[group]
        arm.policy = None
        policy = load_policy(self.scene, group, algorithm, path, archive=self.archive, legacy=legacy)
        arm.policy, arm.tcp = policy, policy.tcp
        self.status = f"{algorithm} 策略已加载，等待人工启动"

    def start_space(self, group):
        arm = self.arms[group]
        self.stop(group)
        if self.tcp(arm) is None:
            raise ValueError("尚未选择有效 TCP 或反馈不足")
        _, target = self.targets.get(group, monotonic(), real=self.mode == "hardware")
        if not target:
            raise ValueError("没有当前模式可用的新鲜目标")
        indices = self.spatial_indices(arm)
        if not indices:
            raise ValueError("没有可用空间定位轴")
        q, v = self._check_ready(arm, indices)
        if np.any(abs(v[indices]) > STATIONARY_START):
            raise ValueError("请等待位置稳定")
        if arm.algorithm in ("PPO", "SAC"):
            if self.mode == "hardware":
                raise ValueError("H7 实机链路尚无策略契约要求的 50 Hz 验证")
            if not arm.policy or arm.policy.algorithm != arm.algorithm:
                raise ValueError("请先加载匹配的策略包")
            if arm.locks or len(indices) != 7:
                raise ValueError("此策略需要顺序一致的七个定位轴")
            if bool(target.quaternion is not None) != arm.policy.pose_mode:
                raise ValueError("位置或位姿目标与策略契约不符")
        arm.reference = Reference.stationary(q)
        if arm.algorithm == "PSO":
            axes = [arm.axes[i] for i in indices]
            arm.reach = reach_sphere(self.scene, self.data, arm.tcp, axes)
            arm.pso_check = ik_controller(self.scene, axes, arm.tcp)
        arm.owner, arm.applied_version = arm.algorithm, -1
        arm.previous_action.fill(0.)
        arm.anneal = AdaptiveLRScheduler()
        arm.pso_target = None
        arm.pso_start, arm.retries = -np.inf, 0
        arm.status = "搜索中" if arm.owner == "PSO" else "策略运行中"

    def tcp(self, arm):
        if not arm.tcp:
            return None
        if self.mode == "hardware" and not arm.pose_valid:
            return None
        return self.scene.pose(self.data, arm.tcp)

    def _reset_hardware_pose(self, arm):
        arm.last = arm.actual = arm.velocity = arm.acceleration = arm.previous_sample = None
        arm.complete_feedback = arm.pose_valid = False
        for j in arm.axes:
            self.data.qpos[j.qpos] = self.scene.default_q[j.qpos]
            self.data.qvel[j.dof] = 0.

    def _pose_status(self, group, arm, q, flash_pose, legacy):
        if self.mode == "simulation":
            return "仿真姿态"
        if self.preview_group == group:
            return "标定预览"
        if arm.pose_valid and flash_pose:
            source = "0x81 只读" if legacy else "0x84 · 运动待确认"
            return f"已同步（H7 Flash · {source}）"
        if arm.pose_valid:
            return "已同步（实体轴）"
        had_pose = arm.last is not None and np.isfinite(arm.last).any()
        fallback = "保留最后有效角" if had_pose else "显示模型初始姿态"
        if not arm.serial or not arm.serial.live:
            return f"未连接，{fallback}"
        current = int(np.isfinite(q).sum())
        if current:
            axes = sum(j.motor is not None for j in arm.axes)
            if current == axes:
                return "轴间反馈时间差过大，整臂姿态未同步"
            missing = "、".join(f"J{j.motor+1}" for j, angle in zip(arm.axes, q)
                               if j.motor is not None and not np.isfinite(angle))
            return f"部分同步 {current}/{axes} 轴（{missing} 反馈无效，显示最后有效角或初始角）"
        if had_pose and arm.raw:
            return "反馈过期或无效，保留最后有效角"
        if arm.raw and not arm.calibration and not flash_pose:
            if self.scene.name == "arm4":
                return "等待可用的 H7 下垂零位，或加载已有标定档案"
            return "未加载标定，显示模型初始姿态"
        return f"等待有效反馈，{fallback}"

    def _refresh_hardware(self, now):
        for arm in self.arms.values():
            if arm.flash_job:
                self._finish_flash(arm)
            board = self._board_report(arm)
            calibration = arm.calibration
            if (not arm.flash_job and board is not None and calibration and calibration.board_reference is not None
                    and calibration.board_reference != board.reference):
                status = arm.status if "板卡回读" in arm.status else "Flash 零位或极性已变化"
                self._idle(arm, status + "，请核对实时姿态后重新保存运动标定")
                arm.calibration = calibration = None
                arm.confirmed = False
                arm.previous_sample = None
            count = len(arm.axes)
            last = arm.last if arm.last is not None else np.full(count, np.nan)
            q, v = np.full(count, np.nan), np.full(count, np.nan)
            frame = self._frame(arm)
            arm.raw = frame.states if frame else ()
            arm.stamp = frame.at if frame else None
            flash = self._live_board_mapping(arm) if calibration is None else None
            mapped_profile = (frame and calibration and arm.identity == frame.identity
                              and (calibration.board_reference is None
                                   or (board is not None and board.reference == calibration.board_reference)))
            arm.complete_feedback = bool(mapped_profile and frame.valid_group(now))
            arm.pose_valid = arm.complete_feedback
            if frame and (mapped_profile or flash):
                if mapped_profile:
                    origin, zero, multiplier = calibration.q0, calibration.m0, calibration.multiplier
                else:
                    origin, zero, multiplier = H7_HANGING_Q0_RAD, flash.zero_deg, flash.direction
                    arm.pose_valid = (frame.valid_group(now) if frame.ages is not None else
                                      all(frame.display_valid(now, slot) for slot in range(7)))
                for i, j in enumerate(arm.axes):
                    k = j.motor
                    if k is not None and frame.display_valid(now, k):
                        record = frame.states[k]
                        q[i] = last[i] = motor_to_model(record.position_deg, origin[k], zero[k], multiplier[k])
                        v[i] = record.velocity_rad_s/multiplier[k]
                        self.data.qpos[j.qpos], self.data.qvel[j.dof] = q[i], v[i]
                if arm.previous_sample is None or arm.previous_sample[0] != frame.at:
                    arm.acceleration = None
                    if arm.previous_sample and 0 < frame.at-arm.previous_sample[0] <= .20:
                        arm.acceleration = (v-arm.previous_sample[1])/(frame.at-arm.previous_sample[0])
                    arm.previous_sample = (frame.at, v)
            else:
                arm.acceleration = None
            arm.last, arm.actual, arm.velocity = last, q, v
        mj.mj_forward(self.scene.model, self.data)
        if len(self.arms) == 1:
            group, arm = next(iter(self.arms.items()))
            # Seed from the first calibrated TCP and preserve any operator target.
            if arm.complete_feedback and self.targets.get(group, now, source="manual")[1] is None:
                pose = self.tcp(arm)
                if pose is not None:
                    self.set_target(group, pose[:3, 3])


    def _run_pso(self, group, arm, now, version, target, excess):
        indices = self.spatial_indices(arm)
        q, v = self._check_ready(arm, indices)
        if arm.active_goal is not None and np.any(abs(arm.reference.q[indices]-q[indices]) > FOLLOW_ERROR):
            raise ValueError("参考与实测偏差过大，请停止后重新起步")
        if arm.applied_version != version and arm.status.startswith(("已到达", "已稳定跟踪")):
            arm.status = "正在更新跟踪轨迹"
        lower, upper, *_ = self.limits(arm)
        if arm.request:
            future, generation, old_version, old_q, old_target = arm.request
            moved = old_version != version
            valid = not moved or (now-arm.pso_start <= SOLVE_BUDGET + DT and nearby_target(old_target, target))
            if not valid:
                arm.cancel.set()
            if future.done():
                usable = valid and not arm.cancel.is_set() and generation == arm.generation
                arm.request = arm.cancel = None
                if not usable:
                    arm.pso_start = -np.inf
                else:
                    angles, _, _, iterations, elapsed, history = future.result()
                    limit = POSITION_ACCEPT + excess
                    arm.pso_check.set_joint_limits(lower[indices], upper[indices])
                    angles, error, angle = recheck(arm.pso_check, self.scene, self.data.qpos, arm.tcp,
                                                   angles, target, limit, moved)
                    arm.result = (error, angle, iterations, elapsed, tuple(history))
                    arm.anneal.observe(group, error, angles-q[indices])
                    if arm.active_goal is None and np.any(abs(v[indices]) > STATIONARY_START):
                        arm.status = "等待关节稳定后起步"
                    elif (error <= limit and (angle is None or angle <= ORIENTATION_ACCEPT)
                            and np.max(abs(q[indices]-old_q)) <= FOLLOW_ERROR):
                        goal = q.copy()
                        goal[indices] = angles
                        try:
                            self._plan(arm, goal, "PSO", indices)
                        except ValueError as error:
                            if arm.active_goal is None:
                                raise ValueError(f"逆解通过，轨迹被拒绝：{error}") from error
                            arm.retries += 1
                            arm.status = f"新轨迹被拒绝，沿已验证轨迹并重试：{error}"
                        else:
                            arm.applied_version, arm.retries = version, 0
                            arm.arrival_at = None
                            if excess > 0.:
                                arm.status = f"目标超范围 {excess*1000:.1f} mm，正在向可达边界运动"
                    else:
                        arm.retries += 1
                        arm.status = (f"本轮逆解未通过，残差 {error*1000:.1f} mm，"
                                      f"位置门限 {limit*1000:.1f} mm，等待重试")
        if arm.applied_version == version or arm.request or now-arm.pso_start < REQUEST_INTERVAL:
            return
        if arm.active_goal is None and np.any(abs(v[indices]) > STATIONARY_START):
            arm.status = "等待关节稳定后起步"
            return
        previous = arm.pso_target
        if (previous is None or previous.quaternion != target.quaternion
                or np.linalg.norm(np.subtract(previous.xyz, target.xyz)) > TARGET_RESET_DISTANCE):
            arm.anneal, arm.retries = AdaptiveLRScheduler(), 0
        arm.pso_target = target
        if arm.status == "等待关节稳定后起步":
            arm.status = "搜索中"
        arm.cancel = Event()
        job = IKJob(self.scene, tuple(arm.axes[i] for i in indices), self.data.qpos.copy(),
                    arm.tcp, target, lower[indices], upper[indices], arm.anneal.gain, arm.retries,
                    arm.cancel, *arm.parameters)
        arm.request = (self.pool.submit(solve, job), arm.generation, version, q[indices].copy(), target)
        arm.pso_start = now

    def _run_policy(self, arm, target):
        policy = arm.policy
        indices = self.spatial_indices(arm)
        q, v = self._check_ready(arm, indices)
        if bool(target.quaternion is not None) != policy.pose_mode:
            raise ValueError("位置或位姿目标与策略不匹配")
        quat = self.data.xquat[policy.orientation_body] if policy.pose_mode else None
        pose = self.tcp(arm)
        lo, hi, speed, acc = self.limits(arm)
        obs = observation(q[indices], v[indices], policy.lower, policy.upper,
                          pose[:3, 3], np.asarray(target.xyz), arm.previous_action,
                          quat, target.quaternion, qvel_scale=policy.velocity_scale)
        action = policy.predict(obs)
        proposed = action_target(action, q[indices], lo[indices], hi[indices], policy.delta)
        latest, velocity = constrain(arm.reference.q[indices], arm.reference.v[indices],
                                     proposed, lo[indices], hi[indices], DT, speed[indices], acc[indices])
        next_q, next_v = arm.reference.q.copy(), np.zeros_like(arm.reference.v)
        next_q[indices], next_v[indices] = latest, velocity
        arm.reference = Reference(next_q, next_v, (next_v-arm.reference.v)/DT)
        arm.active_goal = next_q.copy()
        arm.active_goal[indices] = proposed
        arm.previous_action[:] = np.clip(action, -1., 1.)
        arm.raw_action, arm.moving = action, tuple(indices)
        arm.status = "策略运行中"

    def _arrive(self, arm, version, target, now, excess):
        if arm.owner == "PSO" and arm.applied_version != version:
            arm.arrival_at = None
            return
        pose = self.tcp(arm)
        _, v = self.actual(arm)
        distance, angle = target_error(pose[:3, 3], pose[:3, :3], target)
        angular_ok = angle is None or angle <= ORIENTATION_ACCEPT
        speed = max(abs(v[i]) for i in self.spatial_indices(arm))
        settled = distance <= POSITION_ARRIVAL + excess and angular_ok and speed <= SETTLE_V
        arm.arrival_at = (arm.arrival_at or now) if settled else None
        if arm.arrival_at is not None and now-arm.arrival_at >= SETTLE_TIME:
            status = "已稳定跟踪超范围目标" if excess > 0. else "已到达并跟踪"
            arm.status = f"{status}，TCP 误差 {distance*1000:.1f} mm"

    def _tick_arm(self, group, arm, now, dt):
        spatial = arm.owner in ("PSO", "PPO", "SAC")
        if spatial:
            version, target = self.targets.get(group, now, real=self.mode == "hardware")
            if target is None:
                self._idle(arm, "目标无效或过期，任务已停止")
                return
            excess = arm.reach.excess(self.data, target.xyz) if arm.reach is not None else 0.
            if arm.owner == "PSO":
                self._run_pso(group, arm, now, version, target, excess)
            else:
                self._run_policy(arm, target)
            self._arrive(arm, version, target, now, excess)
        if arm.curve is not None:
            arm.elapsed = min(arm.curve.duration, arm.elapsed+dt)
            arm.reference = arm.curve.sample(arm.elapsed)
            q, v = self._check_ready(arm, arm.moving)
            if (arm.elapsed >= arm.curve.duration and not spatial and all(
                    abs(arm.active_goal[i]-q[i]) < .025 and abs(v[i]) < SETTLE_V for i in arm.moving)):
                if arm.owner == "回放" and arm.replay:
                    self._plan(arm, arm.replay.popleft(), "回放", self.movable(arm))
                else:
                    arm.owner, arm.status = "空闲", "已完成，保持轨迹参考"
                    arm.curve = None
        if arm.owner == "示教":
            q, _ = self.actual(arm)
            arm.reference = Reference.stationary(q)
            if len(arm.teach_samples) < 3000 and round(self.data.time/DT) % 10 == 0:
                arm.teach_samples.append(q.tolist())

    def tick(self, now=None, dt=DT):
        now = monotonic() if now is None else now
        if self.mode == "hardware":
            self._refresh_hardware(now)
        move = []
        previous = {group: arm.reference for group, arm in self.arms.items()}
        for group, arm in self.arms.items():
            try:
                self._tick_arm(group, arm, now, dt)
            except (ValueError, OSError, np.linalg.LinAlgError) as error:
                self._idle(arm, f"运动停止：{error}")
            if arm.active_goal is not None:
                move.append((arm, arm.reference.q))
        check = move and any(not np.allclose(previous[g].q, a.reference.q, equal_nan=True)
                             for g, a in self.arms.items())
        if check and self._collides(move):
            for arm, _ in move:
                self._idle(arm, "运动停止：场景碰撞或间距不足")
        for arm in self.arms.values():
            if self.mode == "simulation":
                q, _ = self.actual(arm)
                for i, j in enumerate(arm.axes):
                    value = arm.locks.get(i, arm.reference.q[i])
                    self.data.ctrl[j.actuator] = j.gear*(value if np.isfinite(value) else q[i])
            elif arm.active_goal is not None:
                try:
                    self._check_ready(arm, arm.moving)
                    board = self._board_report(arm)
                    arm.serial.command({arm.axes[i].motor: arm.calibration.encode(arm.reference.q[i], arm.axes[i], board)
                                        for i in arm.moving})
                except (ValueError, OSError) as error:
                    self._idle(arm, f"输出被拒绝：{error}")
        if self.mode == "simulation":
            steps = max(1, round(dt/self.scene.model.opt.timestep))
            # Single-arm policy retains the plant and no extra gravity feedforward of training.
            policy_active = any(arm.owner in ("PPO", "SAC") for arm in self.arms.values())
            for _ in range(steps):
                if policy_active:
                    self.data.qfrc_applied[:] = 0
                else:
                    self.scene.compensate(self.data)
                for arm in self.arms.values():
                    if arm.owner == "示教":
                        for i, j in enumerate(arm.axes):
                            if i not in arm.locks:
                                self.data.ctrl[j.actuator] = j.gear*self.data.qpos[j.qpos]
                mj.mj_step(self.scene.model, self.data)
            mj.mj_forward(self.scene.model, self.data)

    def snapshot(self, now=None):
        now = monotonic() if now is None else now
        arms = {}
        for group, arm in self.arms.items():
            q, v = self.actual(arm)
            last = arm.last if self.mode == "hardware" and arm.last is not None else q
            goal = arm.user_goal if arm.owner in ("空闲", "手动") else arm.active_goal
            if goal is None:
                goal = np.full(len(arm.axes), np.nan)
            tcp = self.tcp(arm)
            _, target = self.targets.get(group, now, real=self.mode == "hardware")
            _, manual = self.targets.get(group, now, source="manual")
            frame = self._frame(arm)
            flash_pose = arm.calibration is None and self._live_board_mapping(arm) is not None
            legacy = frame is not None and frame.ages is None
            arms[group] = ArmView(
                tuple(j.key for j in arm.axes), tuple(self.q0(arm)),
                tuple(zip(*self.limits(arm)[:2])), tuple(q), tuple(last), tuple(v), tuple(goal),
                tuple(arm.reference.q), arm.raw, arm.owner, arm.status,
                arm.serial.status if arm.serial else "未连接", self._pose_status(group, arm, q, flash_pose, legacy),
                None if tcp is None else tuple(tcp[:3, 3]), target, manual, tuple(arm.locks),
                arm.device, arm.calibration, arm.confirmed, self._board(arm), arm.result, arm.algorithm,
                self.targets.sources.get(group, "manual"), arm.tcp, arm.policy.reference if arm.policy else None,
                self._board_report(arm), arm.flash_job is not None, flash_pose, legacy)
        frames = None
        if self.mode == "simulation" or self.feedback_complete():
            frames = capture_frames(self.scene.model, self.data, self.session, now)
            self.frame_history.append(frames)
        model_data = self.preview if self.preview is not None else self.data
        return View(self.session, self.scene, self.mode, arms, immutable(model_data.qpos),
                    immutable(self.data.mocap_pos), frames, self.preview_group, self.draft, self.status)

    def frames_at(self, session, timestamp, _request_id=None):
        return self.frame_history.at(session, timestamp)

    def record(self, now):
        rows = []
        utc_ns = time_ns()
        for group, arm in self.arms.items():
            q, v = self.actual(arm)
            tcp = self.tcp(arm)
            _, target = self.targets.get(group, now, real=self.mode == "hardware")
            endpoint = None if tcp is None or target is None else float(np.linalg.norm(tcp[:3, 3]-target.xyz))
            previous_at = arm.previous_sample[0] if arm.previous_sample else None
            for i, j in enumerate(arm.axes):
                valid = bool(np.isfinite(q[i]))
                state = arm.raw[j.motor] if valid and j.motor is not None and arm.raw else None
                rows.append(dict(session=self.session, model=self.scene.model_ref, mode=self.mode,
                                 device=arm.device, calibration=arm.calibration.ref if arm.calibration else None,
                                 policy=arm.policy.reference if arm.policy else None,
                                 arm=group, joint=j.key, t_s=now, utc_ns=utc_ns,
                                 feedback_t_s=arm.stamp if valid else None,
                                 feedback_age_s=None if previous_at is None or not valid else now-previous_at,
                                 tcp_error_m=endpoint, valid=valid, source=arm.owner,
                                 goal_rad=(arm.user_goal[i] if arm.owner == "手动" else
                                           None if arm.active_goal is None else arm.active_goal[i]),
                                 ref_rad=arm.reference.q[i], actual_rad=q[i],
                                 ref_rad_s=arm.reference.v[i], actual_rad_s=v[i],
                                 ref_rad_s2=arm.reference.a[i],
                                 actual_accel_rad_s2=(self.data.qacc[j.dof] if self.mode == "simulation" else
                                                      None if arm.acceleration is None else arm.acceleration[i]),
                                 error_rad=arm.reference.q[i]-q[i],
                                 action_raw=None if arm.raw_action is None or i >= len(arm.raw_action)
                                 else arm.raw_action[i],
                                 torque_nm=(state.torque_nm if state else
                                            self.data.qfrc_actuator[j.dof] if self.mode == "simulation" else None),
                                 mos_c=state.mos_temp if state else None, coil_c=state.coil_temp if state else None,
                                 motor_state=state.state if state else None))
        self.telemetry.add(rows)
        return rows

    def export(self, path, all_sessions=False):
        rows = [r for r in self.telemetry.rows if all_sessions or r["session"] == self.session]
        Telemetry.export(path, rows)
        return str(path)

    def import_model(self, path):
        from .model import import_model
        return import_model(path, self.archive)

    def save_scene(self, identity, configuration):
        from .model import save_scene
        return save_scene(identity, configuration, self.archive)

    def preview_model(self, name, _request_id=None):
        self.stop_all()
        return Scene(name, self.archive)

    def preview_tcp(self, name, entry, _request_id=None):
        if any(arm.owner != "空闲" for arm in self.arms.values()):
            raise ValueError("请先停止运动再打开 TCP 草案")
        return Scene(name, self.archive, tcp_draft=entry)

    def preview_assembly(self, configuration, _request_id=None, instance=None):
        if any(arm.owner != "空闲" for arm in self.arms.values()):
            raise ValueError("请先停止运动再打开组件草案")
        candidate = Scene("assembly-draft", self.archive, assembly_draft=configuration)
        if instance in candidate.assembly.mounts:
            parent, child = candidate.assembly.mounts[instance]
            candidate.preview_mount = (instance, child, parent)
        return candidate

    def component_info(self, reference, _request_id=None):
        from .assembly import _source, interface_names
        _, model, _, _ = _source(reference, self.archive)
        return interface_names(model)

    def save_tcp(self, name, version_id, entry):
        from .model import save_tcp_model
        return save_tcp_model(name, version_id, entry, self.archive)

    def preview_joints(self, name, layout, _request_id=None):
        if any(a.owner != "空闲" for a in self.arms.values()):
            raise ValueError("请先停止运动再预览关节配置")
        return Scene(name, self.archive, joint_draft=layout)

    def save_joints(self, name, version_id, layout):
        from .model import save_joint_model
        return save_joint_model(name, version_id, layout, self.archive)

    def bundle_archive(self, kind, ref, path):
        return self.archive.bundle(kind, ref, path)

    def import_archive(self, path):
        return self.archive.import_bundle(path)

    def retire_archive(self, kind, ref):
        if self.scene.name in (f"model:{ref}", f"scene:{ref}") or any(
                ref in (a.device, a.calibration.ref if a.calibration else None,
                        a.policy.reference if a.policy else None) for a in self.arms.values()):
            raise ValueError("版本正在使用，请先切换场景或解除绑定")
        self.archive.retire(kind, ref)
        return ref


class Worker:
    """Events keep their session, continuous inputs coalesce at the control boundary."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.view = runtime.snapshot()
        self.events, self.results = Queue(), Queue()
        self.latest = OrderedDict()
        self.lock = Lock()
        self.fence = 0
        self.end = Event()
        self.thread = Thread(target=self.run, name="ArmControl", daemon=True)
        self.thread.start()

    def submit(self, method, *args, latest=None, **kwargs):
        with self.lock:
            stamp = (self.view.session, self.fence)
            task = (stamp, method, args, kwargs)
            if method in ("stop", "stop_all", "switch", "disconnect", "begin_calibration",
                          "finish_calibration", "capture_calibration_zero",
                          "set_source", "set_tcp", "choose_algorithm", "load_calibration",
                          "save_calibration", "import_board_calibration", "hardware_zero",
                          "refresh_board_calibration", "use_board_pose", "capture_board_hanging", "flip_board_polarity",
                          "save_board_limits"):
                self.latest.clear()
            if latest is None:
                self.events.put(task)
            else:
                self.latest[latest] = task

    def _execute(self, task):
        stamp, name, args, kwargs = task
        if stamp != (self.runtime.session, self.fence):
            return
        try:
            outcome = getattr(self.runtime, name)(*args, **kwargs)
            if outcome is not None:
                self.results.put_nowait(("result", (name, args, outcome)))
        except Exception as error:
            self.results.put_nowait(("error", str(error)))
        finally:
            if name in ("switch", "load_calibration", "save_calibration",
                        "import_board_calibration", "hardware_zero", "refresh_board_calibration",
                        "capture_board_hanging", "flip_board_polarity", "save_board_limits"):
                with self.lock:
                    self.fence += 1
                    self.latest.clear()

    def run(self):
        engine = self.runtime
        clock, last_record = monotonic(), monotonic()
        try:
            while not self.end.is_set():
                now = monotonic()
                if now < clock:
                    self.end.wait(clock-now)
                    continue
                for _ in range(16):
                    try:
                        item = self.events.get_nowait()
                    except Empty:
                        break
                    self._execute(item)
                with self.lock:
                    jobs = list(self.latest.values())
                    self.latest.clear()
                joints = {}
                for item in jobs:
                    stamp, method, args, _ = item
                    if method == "set_joint":
                        group, index, deg = args
                        joints.setdefault((stamp, group), {})[index] = deg
                    else:
                        self._execute(item)
                for (stamp, group), angles in joints.items():
                    self._execute((stamp, "set_joints", (group, angles), {}))
                engine.tick()
                sampled_at = monotonic()
                if now-last_record >= .05:
                    self.results.put_nowait(("rows", engine.record(sampled_at)))
                    last_record = now
                self.view = engine.snapshot(sampled_at)
                clock = max(clock+DT, monotonic())
        except Exception as error:
            self.results.put_nowait(("error", f"控制线程停止：{error}"))
            raise
        finally:
            engine.close()

    def close(self):
        self.end.set()
        self.thread.join(4.)
