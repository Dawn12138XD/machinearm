"""joint_app.py enable + pose_calibration.py axis IDs + h7_link.py feedback
    -> ArmControl board checks -> h7_link.py enable -> enabled_only / active.
joint_app.py latest targets + pose_calibration.py motion bounds
    -> control_arm/trajectory.py quintic -> h7_link.py ACKs -> ArmSnapshot.
Feedback error -> hold / locked -> explicit resume + stationary feedback -> active.

ArmControl is owned by the H7 polling thread. The UI posts the newest value per
axis or an interlock request and reads immutable snapshots.
curve_time is acknowledged trajectory time in seconds. sent_positions holds
the last acknowledged model angle in degrees for each commanded axis.
"""
from dataclasses import dataclass
from math import degrees, isfinite, radians
from threading import Lock
from time import monotonic
from types import MappingProxyType

import numpy as np

from control_arm.hardware import MOTOR_ACCEL_MAX, MOTOR_SPEED_MAX
from control_arm.trajectory import Reference, plan

from .h7_link import POLL_SECONDS, STILL_RAD_S, feedback_axis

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
    velocity: float | None = None  # model rad/s


@dataclass(frozen=True)
class ArmSnapshot:
    phase: str
    status: str
    can_enable: bool
    can_disable: bool
    position_ready: bool
    joints: object
    enable_hint: str
    can_resume: bool = False
    feedback_at: float | None = None  # monotonic seconds
    motion_idle: bool = False
    position_keys: tuple = ()  # effective limit axes, in trajectory order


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
        self.effective_keys = set()
        self.actual, self.targets, self.initial_targets = {}, {}, {}
        self.board = None
        self.board_error = None
        self.phase, self.status = "idle", "等待反馈"
        self.verified_connection = False
        self.attempted = set()
        self.disable_verified = False
        self.remaining = []
        self._offline_stopping = ()
        self.curve = None
        self.curve_time = 0.
        self.reference_at = None
        self.sent_positions = {}
        self.retarget = {}
        self._settled_at = None
        self._deadline = 0.
        self._lock = Lock()
        self._intent = None
        self._pending = {}
        self._collision = None
        self._dispatching = False
        self.snapshot = self._snapshot(None, None, monotonic())

    @property
    def safe_to_release(self):
        """Whether this session has no outstanding enable or unconfirmed shutdown."""
        with self._lock:
            return (self._intent is None and not self._dispatching and not self.attempted
                    and self.snapshot.phase == "idle" and not self._offline_stopping
                    and not any(axis.enabled for axis in self.snapshot.joints.values()))

    def request(self, action):
        with self._lock:
            allowed = {"enable": self.snapshot.can_enable, "disable": self.snapshot.can_disable,
                       "resume": self.snapshot.can_resume}.get(action)
            if self._intent is not None or not allowed:
                reason = ("当前反馈或设备状态不满足失能条件" if action == "disable"
                          else self.snapshot.enable_hint)
                raise ValueError("已有操作正在处理" if self._intent is not None else reason)
            self._intent = action
            self._pending.clear()

    def check_spatial_ready(self, keys, snapshot):
        """Check a model-axis group for an early UI hint, without reserving the controller."""
        with self._lock:
            self._check_spatial_ready(keys, snapshot)

    def _check_spatial_ready(self, keys, snapshot):
        if self._intent in ("hold", "fault_hold") or self.phase in ("hold", "resume"):
            raise ValueError("正在确认保持和静止反馈，请完成后重新提交目标")
        if snapshot.phase == "locked":
            if snapshot.can_resume:
                raise ValueError("目标控制已锁定 · 请点「恢复目标控制」，待恢复确认后重新提交目标")
            raise ValueError(snapshot.enable_hint)
        if snapshot.phase != "active":
            raise ValueError(snapshot.status)
        if snapshot is not self.snapshot or self.phase != "active":
            raise ValueError("控制状态已变化，请重新提交目标")
        if self._collision is not None:
            raise ValueError("已有空间任务占用目标控制")
        if self._intent is not None or self._pending or self._dispatching:
            raise ValueError("已有操作正在处理")
        if not snapshot.motion_idle:
            raise ValueError("当前臂仍有运动目标，请等待关节运动结束")
        missing = set(keys).difference(snapshot.position_keys)
        if missing:
            raise ValueError("参与轴缺少有效限位 · " + "、".join(sorted(missing)))
        if set(keys) != set(snapshot.position_keys):
            raise ValueError("有效限位轴与参与轴不一致")
        unavailable = [f"{key} {snapshot.joints[key].status}" for key in keys
                       if not snapshot.joints[key].editable]
        if unavailable:
            raise ValueError("参与轴无法发令 · " + "、".join(unavailable))

    def spatial_target(self, values, snapshot, collision):
        """Queue one complete model-degree goal with a radian trajectory collision check."""
        with self._lock:
            self._check_spatial_ready(values, snapshot)
            if not callable(collision):
                raise ValueError("空间目标缺少有效碰撞检查")
            for key, value in values.items():
                axis = snapshot.joints[key]
                if not isfinite(value) or not axis.bounds[0] <= value <= axis.bounds[1]:
                    raise ValueError(f"{key} 空间目标越界或反馈无效")
            self._collision = collision
            self._pending.update(values)

    def release_spatial(self):
        """Release the spatial source after confirmed arrival."""
        with self._lock:
            self._collision = None

    def hold(self, *, fault=False):
        """Cancel goals on the H7 thread. Fault holds require explicit recovery."""
        with self._lock:
            if self._intent != "disable":
                if fault or self._intent != "fault_hold":
                    self._intent = "fault_hold" if fault else "hold"
            self._pending.clear()

    def target(self, key, value):
        with self._lock:
            state = self.snapshot.joints[key]
            if self.phase != "active" or self._intent is not None or self._collision is not None or not state.editable or not isfinite(value):
                raise ValueError("当前轴无法发送位置目标，或角度无效")
            lo, hi = state.bounds
            self._pending[key] = min(max(value, lo), hi)

    def _snapshot(self, sample, identity, now):
        matching = self.device is not None and identity == self.device
        joints = {}
        for key, axis in self.axes.items():
            row = self.mapping.get(key)
            state = feedback_axis(sample, row[0], now) if row and matching else None
            bounds = self.bounds.get(key, (axis.minimum, axis.maximum))
            actual = self.actual.get(key)
            if state and key in self.bounds and actual is not None and not bounds[0] <= actual <= bounds[1]:
                status = "越界"
            elif state and key not in self.bounds:
                status = "已使能 · 目标锁定" if state.state == 1 else "已失能 · 目标锁定"
            elif state:
                status = "已使能" if state.state == 1 else "已失能"
            elif row and actual is not None:
                status = "反馈过期或无效"
            else:
                status = "等待有效反馈" if row else "未安装或未标定"
            target = (self.retarget.get(key, self.targets.get(key, self.initial_targets.get(key)))
                      if self.phase == "active" else None)
            joints[key] = JointState(actual, target, bounds, state is not None,
                                     state.state == 1 if state else None, status, key in self.targets,
                                     self.phase == "active" and key in self.bounds and state is not None
                                     and state.state == 1,
                                     state.velocity_rad_s / (row[1].direction * row[1].ratio) if state else None)
        blockers = self._enable_blockers(sample, matching, now)
        can_enable = not blockers and self.phase in ("idle", "locked")
        can_resume = self.phase == "locked" and self._resume_ready(sample, matching, now)
        can_check_stop = sample is not None and (sample.ages is not None or self.board is not None)
        can_disable = bool(self.verified_connection and (self.attempted or
                           (can_check_stop and any(j.enabled for j in joints.values())))
                           and self.phase not in ("hold", "settle", "disable", "confirm"))
        status = self.status
        all_effective = bool(self.bounds) and len(self.effective_keys) == len(self.bounds)
        if all_effective:
            ready_status = "校验通过，可使能当前臂"
        elif self.bounds:
            ready_status = "校验通过，可使能并拖动目标滑块（未标定限幅按 Flash ∩ 模型限位）"
        else:
            ready_status = "校验通过，可仅使能 · 目标仅暂存"
        if self.phase == "idle":
            status = blockers[0] if blockers else ready_status
        hint = ("；".join(blockers) or ready_status) if self.phase == "idle" else status
        if self.phase == "locked":
            hint += (" · 可点击「恢复目标控制」，再手动提交目标" if can_resume else
                     " · 恢复需本次会话使能的轴反馈有效、角度在限位内且静止")
        if matching and self.board is not None and self.mapping and not all_effective:
            hint += " · " + self._position_blocker()
        protocol = "H7 原版 0x81 · " if sample and sample.ages is None else ""
        flash = "Flash 限位已读 · " if matching and self.board is not None else ""
        return ArmSnapshot(self.phase, status, can_enable, can_disable, bool(self.bounds), MappingProxyType(joints),
                           protocol + flash + hint, can_resume, sample.at if sample else None,
                           not self.retarget and (self.curve is None or self.curve_time >= self.curve.duration),
                           tuple(self.bounds))

    def _resume_ready(self, sample, matching, now):
        slots = self._slots()
        return (matching and self.verified_connection and bool(slots)
                and set(slots) == self.attempted and self._valid(sample, now, slots, expected=1, still=True)
                and self._inside() and self._inside_board(sample, slots))

    def _position_blocker(self):
        if any(self.calibrated.values()) and not self.bounds:
            return "位置控制需要与 Flash 相交的有效限位"
        unverified = [str(motor) for motor, ref in self.mapping.values() if not ref.verified]
        reasons = []
        if unverified:
            reasons.append(f"请先确认映射验证（电机 ID {', '.join(unverified)}）")
        if self.limits_device is None or (self.limits_device == self.device and not self.has_local_limits):
            reasons.append("未保存上位机限幅，请保存上下限和安全余量")
        elif self.limits_device != self.device:
            reasons.append("上位机限幅和姿态映射绑定了不同板卡")
        else:
            reasons.append("请核对上位机限幅的电机 ID、上下限、安全余量及参考姿态")
        return "上位机限幅未标定 · " + "；".join(reasons)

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
        if sample is None or not matching:
            return reasons
        if self.board is None:
            reasons.append(f"Flash 软限位读取失败，程序会重试（{self.board_error}）" if self.board_error else
                           "尚未读到 Flash 软限位，程序会重试")
            return reasons
        slots = self._enable_slots()
        if not self._valid(sample, now, slots):
            invalid = [f"ID {slot+1}" for slot in slots if feedback_axis(sample, slot+1, now) is None]
            reasons.append(f"以下轴无有效 CAN 反馈：{', '.join(invalid)}" if invalid else "各轴的 CAN 回读时间差过大")
        elif any(sample.states[slot].state == 1 for slot in slots):
            reasons.append("检测到硬件已使能。支撑实体后可先执行「保持后失能」")
        elif not self._inside_board(sample, slots):
            reasons.append("实测电机角超出板端 Flash 软限位")
        elif not self._inside():
            reasons.append("实测角超出有效范围，请核对当前位置和标定")
        elif not self._valid(sample, now, slots, still=True):
            reasons.append("等待所选轴静止")
        return reasons

    def _slots(self):
        return tuple(self.mapping[key][0] - 1 for key in self.bounds)

    def _enable_slots(self):
        return self._slots() or tuple(motor - 1 for motor, _ in self.mapping.values())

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

    def _inside_board(self, sample, slots):
        return self.board is not None and all(
            self.board.min_deg[slot] <= sample.states[slot].position_deg <= self.board.max_deg[slot]
            for slot in slots)

    def _read_limits(self, wire):
        try:
            self.board = wire.limits()
        except (OSError, ValueError) as exc:
            self.board_error = str(exc)
            return
        self.board_error = None
        self.effective_keys = set()
        for key, (motor, mapping) in self.mapping.items():
            axis = self.axes[key]
            board = sorted((mapping.to_model(self.board.min_deg[motor-1]),
                            mapping.to_model(self.board.max_deg[motor-1])))
            effective = self.calibrated.get(key)
            if effective is not None:
                lo, hi = max(board[0], effective["min"]), min(board[1], effective["max"])
                if lo < hi:
                    self.bounds[key] = (lo, hi)
                    self.effective_keys.add(key)
                    continue
            lo, hi = max(axis.minimum, board[0]), min(axis.maximum, board[1])
            if lo < hi:
                self.bounds[key] = (lo, hi)

    def process(self, wire, sample, identity):
        now = monotonic()
        if sample:
            self.verified_connection = bool(self.device and identity == self.device
                                            and (sample.ages is not None or wire.legacy))
        with self._lock:
            intent, self._intent = self._intent, None
            stopping = intent == "hold" and self.phase == "active"
            if stopping:
                # Keep both target APIs closed while the H7 hold call waits for its ACK.
                self.phase = "hold"
            pending, self._pending = self._pending, {}
            self._dispatching = bool(pending or intent)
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
            if stopping:
                slots = self._slots()
                if not (self.verified_connection and self._valid(sample, now, slots, expected=1)
                        and self._inside() and self._inside_board(sample, slots)):
                    raise ValueError("停止时反馈无效、轴状态异常或位置越界")
                self._clear_motion()
                self.initial_targets.clear()
                self._confirm_hold(wire, "停止已应答，等待静止反馈")
            elif intent == "fault_hold" and self.phase != "locked":
                self._fault(wire, "空间执行安全检查失败 · 已请求保持")
            elif intent == "disable":
                self._start_stop(wire, sample, now)
            elif intent == "enable":
                self._start_enable(sample, now)
            elif intent == "resume":
                if not self._resume_ready(sample, identity == self.device, now):
                    raise ValueError("恢复条件已变化，请核对反馈后重试")
                self._confirm_hold(wire, "保持已应答，等待新鲜静止反馈")
            if self.phase in ("enable", "enabling"):
                self._enable(wire, sample, now)
            elif self.phase in ("settle", "disable", "confirm"):
                self._disable(wire, sample, now)
            elif self.phase == "active":
                self._move(wire, sample, now, pending)
            elif self.phase == "resume":
                if now > self._deadline:
                    raise ValueError("恢复超时，请检查各轴状态后重试")
                if now >= self._hold_at:
                    slots = self._slots()
                    if not (self.verified_connection and self._valid(sample, now, slots, expected=1)
                            and self._inside() and self._inside_board(sample, slots)):
                        raise ValueError("保持后反馈无效、轴状态异常或位置越界")
                    if sample.at >= self._hold_at and self._resume_ready(sample, identity == self.device, now):
                        self._activate()
            elif self.phase == "enabled_only":
                slots = tuple(self.attempted)
                if not (self.verified_connection and self._valid(sample, now, slots, expected=1)
                        and self._inside_board(sample, slots)):
                    raise ValueError("仅使能状态失去确认：反馈失效、轴状态异常或超出板端限位")
        except (ValueError, OSError, ArithmeticError) as exc:
            self._fault(wire, str(exc))
        except np.linalg.LinAlgError as exc:
            self._fault(wire, str(exc))
        snapshot = self._snapshot(sample, identity, monotonic())
        with self._lock:
            self.snapshot = snapshot
            self._dispatching = False

    def _start_enable(self, sample, now):
        self.disable_verified = False
        slots = self._enable_slots()
        if not (self.verified_connection and self._valid(sample, now, slots, expected=0, still=True)
                and self._inside_board(sample, slots) and self._inside()):
            raise ValueError("使能前要求匹配板卡、位置在允许范围内、轴失能且静止")
        self._clear_motion()
        self.initial_targets.clear()
        self.attempted.clear()
        self.remaining = list(slots)
        self._deadline = now + ENABLE_TIMEOUT
        self.phase, self.status = "enable", "正在使能并等待轴状态确认"

    def _enable(self, wire, sample, now):
        slots = self._enable_slots()
        if not (now <= self._deadline and self.verified_connection
                and self._valid(sample, now, slots, still=True)
                and self._inside_board(sample, slots) and self._inside()):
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
            if self.bounds:
                self._activate()
            else:
                self.phase, self.status = "enabled_only", "使能已确认 · 目标仅暂存"

    def _ordinary_allowed(self):
        return self._intent not in ("disable", "hold", "fault_hold")

    def _confirm_hold(self, wire, status):
        wire.hold(self._slots(), self.board)
        self._hold_at = monotonic()
        self._deadline = self._hold_at + STOP_TIMEOUT
        self.phase, self.status = "resume", status

    def _activate(self):
        self.initial_targets = {key: self.actual[key] for key in self.bounds}
        self.phase, self.status = "active", "使能已确认，可拖动目标滑块"

    def _move(self, wire, sample, now, pending):
        slots = self._slots()
        if not (self.verified_connection and self._valid(sample, now, slots, expected=1) and self._inside()):
            raise ValueError("反馈失效、故障或实际角越界，已撤销目标")
        lagging = any(abs(radians(self.actual[key] - sent)) > FOLLOW_ERROR
                      for key, sent in self.sent_positions.items())
        if self.retarget:
            self.retarget.update(pending)
            if now > self._deadline:
                self.retarget.clear()
                self.status = "等待静止超时 · 已保持，可重新提交目标"
                return
            if sample.at < self._hold_at or not self._valid(sample, now, slots, expected=1, still=True):
                return
            pending, self.retarget = self.retarget, {}
        if not pending and self.curve is None:
            return
        goal = self.targets | pending
        keys = tuple(key for key in self.bounds if key in goal)
        commanded_slots = tuple(self.mapping[key][0]-1 for key in keys)
        actual = np.radians([self.actual[key] for key in keys])
        if pending and (lagging or self.status.startswith("实测角跟随较慢")):
            self._hold_for_retarget(wire, commanded_slots, goal)
            return
        scales = np.asarray([m.direction*m.ratio for _, m in (self.mapping[key] for key in keys)])
        velocity = np.array([sample.states[slot].velocity_rad_s for slot in commanded_slots]) / scales
        start = Reference(actual.copy(), velocity, np.zeros_like(velocity))
        if self.curve is not None:
            previous = (self.curve.sample(self.curve_time) if self.curve_time < self.curve.duration
                        else Reference.stationary(self.curve.sample(self.curve.duration).q))
            indices = [i for i, key in enumerate(keys) if key in self.targets]
            start.q[indices], start.v[indices], start.a[indices] = previous.q, previous.v, previous.a
        if pending:
            lower, upper = np.radians([self.bounds[key] for key in keys]).T
            velocity = np.minimum(MODEL_SPEED, MOTOR_SPEED_MAX/abs(scales))
            acceleration = np.minimum(MODEL_ACCEL, MOTOR_ACCEL_MAX/abs(scales))
            options = {"collision": self._collision} if self._collision is not None else {}
            try:
                curve = plan(start, np.radians([goal[key] for key in keys]), lower, upper,
                             velocity, acceleration, MODEL_JERK, **options)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if self.curve is None or self.curve_time >= self.curve.duration:
                    self.status = f"目标未执行，请调整后重试 · {exc}"
                    return
                # A reversal can be infeasible from the current derivatives.
                # Cancel the old goal before waiting for a stationary restart.
                self._hold_for_retarget(wire, commanded_slots, goal)
                return
            self.curve = curve
            self.targets = goal
            self.curve_time = 0.
            self.reference_at = now
            self.status = "正在跟踪最新目标"
        at = monotonic()
        if not self._valid(sample, at, slots, expected=1):
            return
        next_time = min(self.curve.duration, self.curve_time + min(now-self.reference_at, POLL_SECONDS))
        self.reference_at = now
        ref = self.curve.sample(next_time).q
        if np.any(np.abs(ref - actual) > FOLLOW_ERROR):
            # Keep refreshing the same bounded reference while the motors catch up.
            next_time = self.curve_time
            ref = self.curve.sample(next_time).q
            self.status = "实测角跟随较慢 · 暂停推进，可修改目标"
        elif self.status.startswith("实测角跟随较慢"):
            self.status = "正在跟踪最新目标"
        model_positions = dict(zip(commanded_slots, map(degrees, ref), strict=True))
        axis_keys = dict(zip(commanded_slots, keys, strict=True))
        positions = {}
        for slot, key in axis_keys.items():
            lo, hi = self.bounds[key]
            model_positions[slot] = min(max(model_positions[slot], lo), hi)
            angle = self.mapping[key][1].to_motor(model_positions[slot])
            positions[slot] = min(max(angle, self.board.min_deg[slot]), self.board.max_deg[slot])

        def acknowledged(slot):
            self.sent_positions[axis_keys[slot]] = model_positions[slot]

        try:
            if wire.reference(positions, self._lock, self._ordinary_allowed, sample, acknowledged):
                self.curve_time = next_time
        except TimeoutError:
            return

    def _hold_for_retarget(self, wire, slots, goal):
        wire.hold(slots, self.board)
        collision = self._collision
        self._clear_motion()
        self._collision = collision
        self.retarget = goal
        self._hold_at = monotonic()
        self._deadline = self._hold_at + STOP_TIMEOUT
        self.status = "正在保持并等待静止，随后执行最新目标"

    def _clear_motion(self):
        self._collision = None
        self.targets.clear()
        self.sent_positions.clear()
        self.retarget.clear()
        self.curve = None

    def _start_stop(self, wire, sample, now):
        self._clear_motion()
        self.initial_targets.clear()
        if not self.verified_connection:
            raise ValueError("无法确认板卡身份，未发送失能")
        stop_slots = self._stop_slots()
        online = [slot for slot in stop_slots if feedback_axis(sample, slot + 1, now) is not None]
        self._offline_stopping = tuple(slot for slot in stop_slots if slot not in online)
        self.remaining = list(online or stop_slots)
        if self.bounds or not self.attempted:
            self.phase, self.status = "hold", "请求板端保持"
            wire.hold(self.remaining, self.board)
            settle_status = "保持已应答，等待持续静止后失能"
        else:
            # The session sent enable only. Preserve the firmware's initialized goal.
            settle_status = "仅使能 · 等待持续静止后失能"
        self._hold_at = monotonic()
        self._stopping = tuple(self.remaining)
        self._deadline = now + STOP_TIMEOUT
        self._settled_at = None
        self.phase, self.status = "settle", settle_status

    def _disable(self, wire, sample, now):
        if now > self._deadline or not self.verified_connection:
            raise ValueError("失能结果未确认，请保持支撑并核对台架")
        check_slots = self._stopping if self.phase == "settle" else tuple(self.remaining)
        if check_slots and (not self._valid(sample, now, check_slots, still=True) or sample.at < self._hold_at):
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
                if self._offline_stopping:
                    missing = ", ".join(f"ID {slot+1}" for slot in self._offline_stopping)
                    self.phase, self.status = "idle", f"在线轴失能已确认（{missing} 无反馈未确认）"
                else:
                    self.disable_verified = True
                    self.phase, self.status = "idle", "失能已确认"

    def _fault(self, wire, reason):
        with self._lock:
            self.phase, self.status = "locked", reason
            self._pending.clear()
        self._clear_motion()
        self.initial_targets.clear()
        if self.attempted and self.verified_connection and self.bounds:
            try:
                wire.hold(self._stop_slots(), self.board)
            except OSError as exc:
                self.status += " · " + self._hold_error(wire, exc)

    def release(self, wire):
        if self.attempted and not self.bounds:
            return "已停止回读，电机仍可能处于使能状态"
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
