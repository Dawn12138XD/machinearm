"""joint_app.py targets + pose_calibration.py + h7_link.py feedback
    -> ArmControl interlocks -> control_arm/trajectory.py quintic -> h7_link.py
    -> model-coordinate JointSnapshot for the actual sliders and viewport.

ArmControl is owned by the H7 polling thread. The UI posts the newest value per
axis or an interlock request and reads immutable snapshots.
"""
from dataclasses import dataclass
from math import degrees, isfinite, radians
from threading import Lock
from time import monotonic
from types import MappingProxyType

import numpy as np

from control_arm.hardware import MOTOR_ACCEL_MAX, MOTOR_SPEED_MAX
from control_arm.trajectory import Reference, plan

from .h7_link import STILL_RAD_S, feedback_axis

MODEL_SPEED, MODEL_ACCEL, MODEL_JERK = .35, .75, 12.  # rad/s, rad/s², rad/s³
FOLLOW_ERROR = .20  # rad from the executed model reference
ENABLE_TIMEOUT, STOP_TIMEOUT, STILL_TIME = 5., 3., .20  # seconds


@dataclass(frozen=True)
class JointState:
    actual: float | None
    target: float | None
    bounds: tuple
    fresh: bool
    enabled: bool | None
    status: str
    commanded: bool
    editable: bool


@dataclass(frozen=True)
class ArmSnapshot:
    phase: str
    status: str
    can_enable: bool
    can_disable: bool
    joints: object
    enable_hint: str


class ArmControl:
    def __init__(self, group, calibration):
        self.group = group
        section = calibration.arms[group]["mapping"]
        self.device = section[0] if section else None
        self.mapping = section[2] if section else {}
        self.axes = calibration.axes[group]
        limits = calibration.arms[group]["limits"]
        self.limits_device = limits[0] if limits else None
        self.has_local_limits = bool(limits and limits[2])
        self.calibrated = {
            key: calibration.get_joint_limits(group, key, device_id=self.device)["effective_control_limits"]
            for key in self.mapping} if limits and limits[0] == self.device else {}
        self.bounds = {}
        self.actual, self.targets = {}, {}
        self.board = None
        self.board_error = None
        self.phase, self.status = "idle", "等待反馈"
        self.verified_connection = False
        self.attempted = set()
        self.remaining = []
        self.curve = None
        self._settled_at = None
        self._deadline = 0.
        self._lock = Lock()
        self._intent = None
        self._pending = {}
        self.snapshot = self._snapshot(None, None, monotonic())

    def request(self, action):
        with self._lock:
            allowed = {"enable": self.snapshot.can_enable, "disable": self.snapshot.can_disable}.get(action)
            if self._intent is not None or not allowed:
                reason = self.snapshot.enable_hint if action == "enable" else "当前反馈或设备状态不满足失能条件"
                raise ValueError("已有操作正在处理" if self._intent is not None else reason)
            self._intent = action
            self._pending.clear()

    def target(self, key, value):
        with self._lock:
            state = self.snapshot.joints[key]
            if (self._intent is not None or not state.editable or not isfinite(value)
                    or not state.bounds[0] <= value <= state.bounds[1]):
                raise ValueError("目标超出有效关节限位，或当前轴无法运动")
            self._pending[key] = value

    def _snapshot(self, sample, identity, now):
        matching = self.device is not None and identity == self.device
        joints = {}
        for key, axis in self.axes.items():
            row = self.mapping.get(key)
            state = feedback_axis(sample, row[0], now) if row and matching else None
            bounds = self.bounds.get(key, (axis.minimum, axis.maximum))
            actual = self.actual.get(key)
            if state and actual is not None and not bounds[0] <= actual <= bounds[1]:
                status = "越界"
            elif state and key not in self.bounds:
                status = "运动限位待核验"
            elif state:
                status = "已使能" if state.state == 1 else "已失能"
            elif row and actual is not None:
                status = "反馈过期或无效"
            else:
                status = "等待有效反馈" if row else "未安装或未标定"
            joints[key] = JointState(actual, self.targets.get(key, actual), bounds, state is not None,
                                     state.state == 1 if state else None, status, key in self.targets,
                                     self.phase == "active" and key in self.bounds and state is not None
                                     and state.state == 1)
        blockers = self._enable_blockers(sample, matching, now)
        can_enable = not blockers and self.phase in ("idle", "locked")
        can_check_stop = sample is not None and (sample.ages is not None or self.board is not None)
        can_disable = bool(self.verified_connection and (self.attempted or
                           (can_check_stop and any(j.enabled for j in joints.values())))
                           and self.phase not in ("hold", "settle", "disable", "confirm"))
        status = self.status
        if self.phase == "idle":
            status = blockers[0] if blockers else "已失能 · 可使能"
        hint = ("；".join(blockers) or "校验通过，可使能当前臂") if self.phase in ("idle", "locked") else status
        protocol = "H7 原版 0x81 · " if sample and sample.ages is None else ""
        flash = "Flash 限位已读 · " if matching and self.board is not None else ""
        return ArmSnapshot(self.phase, status, can_enable, can_disable, MappingProxyType(joints),
                           protocol + flash + hint)

    def _enable_blockers(self, sample, matching, now):
        reasons = []
        if sample is None:
            reasons.append("等待有效反馈")
        elif sample.ages is None and not self.verified_connection:
            reasons.append("原版 H7 使能需要 USB 序列号与当前臂标定匹配")
        if not self.mapping:
            reasons.append("当前臂没有姿态映射，请先在标定页保存")
        elif sample is not None and not matching:
            reasons.append("板卡身份与标定不符，请核对所选臂和 COM，或重新绑定后重连")
        if self.mapping and not any(self.calibrated.values()):
            unverified = [str(motor) for motor, ref in self.mapping.values() if not ref.verified]
            if unverified:
                reasons.append(f"请先完成并确认映射验证（电机 ID {', '.join(unverified)}）")
            if self.limits_device is None or (self.limits_device == self.device and not self.has_local_limits):
                reasons.append("当前场景和臂未保存上位机限幅，请到 Control2 标定页保存上下限和安全余量")
            elif self.limits_device != self.device:
                reasons.append("上位机限幅和姿态映射绑定了不同板卡，请在 Control2 标定页核对")
            else:
                reasons.append("请核对上位机限幅的电机 ID、上下限、安全余量及参考姿态")
        if sample is None or not matching:
            return reasons
        if self.board is None:
            reasons.append(f"Flash 软限位读取失败，程序会重试（{self.board_error}）" if self.board_error else
                           "尚未读到 Flash 软限位，程序会重试")
            return reasons
        slots = self._slots()
        if not slots:
            if any(self.calibrated.values()):
                reasons.append("标定有效限位与板端软限位没有可用交集")
        elif not self._valid(sample, now, slots):
            invalid = [f"ID {slot+1}" for slot in slots if feedback_axis(sample, slot+1, now) is None]
            reasons.append(f"以下运动轴无有效 CAN 反馈：{', '.join(invalid)}" if invalid else "运动轴的 CAN 回读时间差过大")
        elif any(sample.states[slot].state == 1 for slot in slots):
            reasons.append("检测到硬件已使能。支撑实体后可先执行「保持后失能」")
        elif not self._inside():
            reasons.append("实测角超出有效范围，请核对当前位置和标定")
        elif not self._valid(sample, now, slots, still=True):
            reasons.append("等待运动轴静止")
        return reasons

    def _slots(self):
        return tuple(self.mapping[key][0] - 1 for key in self.bounds)

    def _stop_slots(self):
        # Recovery only targets explicitly mapped axes and this session's attempted axes.
        return tuple(sorted(self.attempted or {row[0] - 1 for row in self.mapping.values()}))

    @staticmethod
    def _valid(sample, now, slots, *, expected=None, still=False):
        if not sample or not slots or (sample.ages is not None and not sample.valid_group(now, slots)):
            return False
        for slot in slots:
            axis = feedback_axis(sample, slot + 1, now)
            if (axis is None or (expected is not None and axis.state != expected)
                    or (still and abs(axis.velocity_rad_s) > STILL_RAD_S)):
                return False
        return True

    def _inside(self):
        return all(key in self.actual and lo <= self.actual[key] <= hi for key, (lo, hi) in self.bounds.items())

    def _read_limits(self, wire):
        try:
            self.board = wire.limits()
        except (OSError, ValueError) as exc:
            self.board_error = str(exc)
            return
        self.board_error = None
        for key, effective in self.calibrated.items():
            if effective is None:
                continue
            motor, mapping = self.mapping[key]
            board = sorted((mapping.to_model(self.board.min_deg[motor-1]),
                            mapping.to_model(self.board.max_deg[motor-1])))
            lo, hi = max(board[0], effective["min"]), min(board[1], effective["max"])
            if lo < hi:
                self.bounds[key] = (lo, hi)

    def process(self, wire, sample, identity):
        now = monotonic()
        if sample:
            self.verified_connection = bool(self.device and identity == self.device
                                            and (sample.ages is not None or wire.legacy))
        with self._lock:
            intent, self._intent = self._intent, None
            pending, self._pending = self._pending, {}
        try:
            if identity == self.device and self.device:
                for key, (motor, mapping) in self.mapping.items():
                    state = feedback_axis(sample, motor, now)
                    if state:
                        self.actual[key] = mapping.to_model(state.position_deg)
            if (self.verified_connection and sample and self.board is None
                    and self.phase == "idle" and now >= self._deadline):
                self._deadline = now + 1.
                self._read_limits(wire)
            if intent == "disable":
                self._start_stop(wire, now)
            elif intent == "enable":
                self._start_enable(sample, now)
            if self.phase in ("enable", "enabling"):
                self._enable(wire, sample, now)
            elif self.phase in ("settle", "disable", "confirm"):
                self._disable(wire, sample, now)
            elif self.phase == "active":
                self._move(wire, sample, now, pending)
        except (ValueError, OSError, ArithmeticError) as exc:
            self._fault(wire, str(exc))
        except np.linalg.LinAlgError as exc:
            self._fault(wire, str(exc))
        self.snapshot = self._snapshot(sample, identity, monotonic())

    def _start_enable(self, sample, now):
        slots = self._slots()
        if not (self.verified_connection and self._valid(sample, now, slots, expected=0, still=True)
                and self._inside()):
            raise ValueError("使能前要求匹配板卡、有效限位和失能静止反馈")
        self.targets.clear()
        self.curve = None
        self.attempted.clear()
        self.remaining = list(slots)
        self._deadline = now + ENABLE_TIMEOUT
        self.phase, self.status = "enable", "正在使能并等待轴状态确认"

    def _enable(self, wire, sample, now):
        slots = self._slots()
        if not (now <= self._deadline and self.verified_connection
                and self._valid(sample, now, slots, still=True) and self._inside()):
            raise ValueError("使能中断：反馈失效、越界、仍在运动或等待超时")
        if self.remaining:
            if any(sample.states[slot].state != 1 for slot in self.attempted):
                return
            slot = self.remaining.pop(0)
            if sample.states[slot].state != 0:
                raise ValueError("待使能轴已由其他操作使能")
            self.attempted.add(slot)
            try:
                wire.enable(slot, self._lock, self._ordinary_allowed)
            except OSError as exc:
                raise OSError(f"电机 ID {slot+1} · {exc}") from exc
            self.phase = "enabling"
        elif self._valid(sample, now, slots, expected=1, still=True):
            self.phase, self.status = "active", "使能已确认，可拖动目标滑块"

    def _ordinary_allowed(self):
        return self._intent != "disable"

    def _move(self, wire, sample, now, pending):
        slots = self._slots()
        if not (self.verified_connection and self._valid(sample, now, slots, expected=1) and self._inside()):
            raise ValueError("反馈失效、故障或实际角越界，已撤销目标")
        if not pending and self.curve is None:
            return
        goal = self.targets | pending
        keys = tuple(key for key in self.bounds if key in goal)
        commanded_slots = tuple(self.mapping[key][0]-1 for key in keys)
        actual = np.radians([self.actual[key] for key in keys])
        scales = np.asarray([m.direction*m.ratio for _, m in (self.mapping[key] for key in keys)])
        velocity = np.array([sample.states[slot].velocity_rad_s for slot in commanded_slots]) / scales
        start = Reference(actual.copy(), velocity, np.zeros_like(velocity))
        if self.curve is not None:
            previous = self.curve.sample(now-self.curve_at)
            indices = [i for i, key in enumerate(keys) if key in self.targets]
            start.q[indices], start.v[indices], start.a[indices] = previous.q, previous.v, previous.a
        if np.any(np.abs(start.q-actual) > FOLLOW_ERROR):
            raise ValueError("实测角与执行参考偏差过大")
        if pending:
            lower, upper = np.radians([self.bounds[key] for key in keys]).T
            velocity = np.minimum(MODEL_SPEED, MOTOR_SPEED_MAX/abs(scales))
            acceleration = np.minimum(MODEL_ACCEL, MOTOR_ACCEL_MAX/abs(scales))
            self.curve = plan(start, np.radians([goal[key] for key in keys]), lower, upper,
                              velocity, acceleration, MODEL_JERK)
            self.targets = goal
            self.curve_at = now
        at = monotonic()
        if not self._valid(sample, at, slots, expected=1):
            raise ValueError("发送参考前反馈已过期")
        ref = self.curve.sample(at-self.curve_at).q
        positions = {slot: self.mapping[key][1].to_motor(degrees(q))
                     for key, slot, q in zip(keys, commanded_slots, ref, strict=True)}
        if any(not self.board.min_deg[slot] <= value <= self.board.max_deg[slot]
               for slot, value in positions.items()):
            raise ValueError("电机参考越出板载限位")
        wire.reference(positions, self._lock, self._ordinary_allowed, sample)

    def _start_stop(self, wire, now):
        self.targets.clear()
        self.curve = None
        if not self.verified_connection:
            raise ValueError("无法确认板卡身份，未发送失能")
        self.phase, self.status = "hold", "请求板端保持"
        self.remaining = list(self._stop_slots())
        wire.hold(self.remaining, self.board)
        self._hold_at = monotonic()
        self._stopping = tuple(self.remaining)
        self._deadline = now + STOP_TIMEOUT
        self._settled_at = None
        self.phase, self.status = "settle", "保持已应答，等待持续静止后失能"

    def _disable(self, wire, sample, now):
        if now > self._deadline or not self.verified_connection:
            raise ValueError("失能结果未确认，请保持支撑并核对台架")
        if not self._valid(sample, now, self._stopping, still=True) or sample.at < self._hold_at:
            self._settled_at = None
            if self.phase != "settle":
                raise ValueError("失能过程中静止反馈失效，剩余轴未发送失能")
            return
        if self.phase == "settle":
            if self._settled_at is None:
                self._settled_at = now
            if now-self._settled_at < STILL_TIME:
                return
            self.phase, self.status = "disable", "正在失能，等待轴状态确认"
        if self.remaining:
            slot = self.remaining.pop(0)
            if sample.states[slot].state != 0:
                wire.disable(slot)
        else:
            self.phase = "confirm"
            if all(sample.states[slot].state == 0 for slot in self._stopping):
                self.attempted.clear()
                self.phase, self.status = "idle", "失能已确认"

    def _fault(self, wire, reason):
        self.targets.clear()
        self.curve = None
        self.phase, self.status = "locked", reason
        if self.attempted and self.verified_connection:
            try:
                wire.hold(self._stop_slots(), self.board)
            except OSError as exc:
                self.status += " · " + self._hold_error(wire, exc)

    def release(self, wire):
        if self.attempted and self.verified_connection:
            try:
                wire.hold(self._stop_slots(), self.board)
                return "保持请求已应答"
            except OSError as exc:
                return self._hold_error(wire, exc)
        return None

    @staticmethod
    def _hold_error(wire, exc):
        return str(exc) if wire.legacy else "保持未确认，等待板端租约"
