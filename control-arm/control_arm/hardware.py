"""H7 serial feedback -> age-checked snapshots -> model angles.
q_ref -> calibration and float32 guards -> latest mailbox -> H7 ACK.

Calibration: q0 radians, motor angles degrees, speed rad/s, margin radians.
SerialArm: one owner for each COM port. Feedback is immutable.
POLL=.04 s, MAX_AGE=.20 s, COMMAND_AGE=.16 s, ACK_WAIT=.14 s.
"""
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from .backend.dm_motor_serial import DmMotorSerial, JOINT_COUNT
from .backend.dm_motor_serial.h7 import (ACK_WAIT, GUARDED_ENABLE, GUARDED_HOLD, GUARDED_POSITION,
                                         GUARDED_ZERO, MOTOR_POSITION_MAX, QUERY_TIMED, TIMED_STATE,
                                         Feedback, FeedbackReader, decode_timed, guarded_payload,
                                         read_board_calibration)
from .backend.dual_arm_hardware import MotorCalibration

POLL = .04
COMMAND_AGE = .16
MOTOR_SPEED_MAX = 1.5
MOTOR_ACCEL_MAX = 3.5
STILL = .025  # rad/s, reported motor coordinates
# arm_kin_dyn.c applies these CAD angles at the measured hanging reference.
H7_HANGING_Q0_DEG = (-69., -88., 0., 0., 0., 0., 0.)


@dataclass(frozen=True)
class Calibration:
    ref: str
    device: str
    model_ref: str
    group: str
    joint_sig: str
    q0: tuple
    m0: tuple
    direction: tuple
    ratio: tuple
    motor_min: tuple
    motor_max: tuple
    margin: tuple
    zero_epoch: str | None = None

    @property
    def multiplier(self):
        return np.asarray(self.direction) * self.ratio

    def to_model(self, m, slot):
        return self.q0[slot] + np.deg2rad(m-self.m0[slot])/self.multiplier[slot]

    def to_motor(self, q, slot):
        return self.m0[slot] + np.rad2deg((q-self.q0[slot])*self.multiplier[slot])

    def bounds(self, joint):
        k = joint.motor
        lo, hi = sorted(self.to_model(x, k) for x in (self.motor_min[k], self.motor_max[k]))
        return max(joint.lower, lo+self.margin[k]), min(joint.upper, hi-self.margin[k])

    def check(self, scene, group, device):
        if (self.device, self.model_ref, self.group, self.joint_sig) != (
                device, scene.model_ref, group, scene.registry.signature(group)):
            raise ValueError("标定与设备、模型版本或关节顺序不匹配")
        for key in ("q0", "m0", "direction", "ratio", "motor_min", "motor_max", "margin"):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (JOINT_COUNT,) or not np.isfinite(value).all():
                raise ValueError(f"标定字段 {key} 需要七个有限数")
        if (not np.isin(self.direction, [-1, 1]).all() or np.any(np.asarray(self.ratio) <= 0)
                or np.any(np.asarray(self.margin) <= 0) or
                np.any(np.abs([self.motor_min, self.motor_max]) > MOTOR_POSITION_MAX)
                or not np.all(np.less(self.motor_min, self.motor_max))):
            raise ValueError("方向、倍率、实测行程或制动余量无效")
        axes = [j for j in scene.axes[group] if j.motor is not None]
        if [j.motor for j in axes] != list(range(JOINT_COUNT)):
            raise ValueError("当前模型没有与 H7 相容的七轴映射")
        for j in axes:
            lo, hi = self.bounds(j)
            if not lo <= self.q0[j.motor] <= hi or not lo < hi:
                raise ValueError(f"{j.key} 有效行程为空或软件零位超限")
        return self

    def encode(self, q, joint):
        slot = joint.motor
        lo, hi = self.bounds(joint)
        if not np.isfinite(q) or not lo-1e-8 <= q <= hi+1e-8:
            raise ValueError(f"{joint.key} 发送层位置越限")
        # Nudge by one float if rounding moves a boundary target out of range.
        low, high = sorted((self.to_motor(lo, slot), self.to_motor(hi, slot)))
        encoded = np.float32(np.clip(self.to_motor(q, slot), low, high))
        if encoded < low:
            encoded = np.nextafter(encoded, np.float32(np.inf))
        if encoded > high:
            encoded = np.nextafter(encoded, np.float32(-np.inf))
        if not low <= encoded <= high:
            raise ValueError(f"{joint.key} 无法用 float32 表示安全角")
        return float(encoded)

    @classmethod
    def read(cls, archive, ref, scene, group, device):
        fields, _ = archive.load("calibrations", ref)
        return cls(ref, **fields).check(scene, group, device)


def legacy_seed(path, side, q0):
    old = MotorCalibration.load(Path(path))[side]
    m0 = [old.to_motor(q, k) for k, q in enumerate(q0)]
    return m0, old.direction, old.ratio, old.min_deg, old.max_deg


class SerialArm:
    """Thread-safe latest feedback and reference; discrete maintenance operations are ordered."""

    def __init__(self, port, expected_identity=None, transport=DmMotorSerial):
        self.port = port
        self.feedback = None
        self.board_calibration = None
        self.status = "正在打开串口"
        self._transport = transport
        self.expected_identity = expected_identity
        self._ops = Queue()
        self._lock = Lock()
        self._end = Event()
        self._reference = None
        self._generation = 0
        self._hold = None
        self._armed_by_us = False
        self._sent_motion = False
        self._thread = Thread(target=self._run, name=f"H7-{port}", daemon=True)
        self._thread.start()

    @property
    def live(self):
        return self._thread.is_alive()

    def command(self, positions):
        with self._lock:
            self._reference = (monotonic(), self._generation, dict(positions))

    def stop(self):
        with self._lock:
            had_reference = self._reference is not None or self._armed_by_us or self._sent_motion
            self._reference = None
            self._generation += 1
            if had_reference:
                self._hold = self._generation

    def request(self, enable, slots):
        if not slots or any(not 0 <= k < JOINT_COUNT for k in slots):
            raise ValueError("实机使能轴索引无效")
        with self._lock:
            self._reference = None
            self._generation += 1
            self._ops.put((enable, tuple(slots), self._generation))

    def zero(self, slot):
        self.request("zero", (slot,))

    def close(self, wait=False):
        self.stop()
        self._end.set()
        if wait:
            self._thread.join(2.)

    def _ack(self, link, command, payload, timeout=ACK_WAIT):
        link.send(command, payload)
        link.wait_for_ack(command, timeout)

    def _run(self):
        reader = FeedbackReader()
        queried_calibration = False
        try:
            with self._transport(self.port) as link:
                while not self._end.is_set():
                    started = monotonic()
                    sample = reader.read(link)
                    if sample is not None and sample.identity is not None and not queried_calibration:
                        queried_calibration = True
                        try:
                            report = read_board_calibration(link)
                        except (TimeoutError, ValueError):
                            pass
                        else:
                            self.board_calibration = (sample.identity, report)
                        # The flash query may have consumed the current sample's age budget.
                        sample = reader.read(link)
                    if sample is not None:
                        self.feedback = sample
                    if sample is None:
                        self.status = "等待状态反馈，运动锁定"
                    elif sample.ages is None:
                        self.status = "旧版 0x81 角度只读，运动锁定"
                    else:
                        self.status = "已连接" if sample.valid_group(monotonic()) else "等待有效 CAN 反馈"
                    identified = (sample is not None and sample.identity is not None
                                  and sample.identity == self.expected_identity)
                    if sample and sample.identity and self.expected_identity and not identified:
                        self.status = "板卡身份与设备档案不符"
                    with self._lock:
                        generation = self._generation
                        hold, self._hold = self._hold, None
                        entry, self._reference = self._reference, None
                    if hold == generation or (entry and sample is None):
                        if identified:
                            self._ack(link, GUARDED_HOLD, b"")
                            self._sent_motion = False
                    try:
                        enable, slots, ticket = self._ops.get_nowait()
                    except Empty:
                        enable, slots, ticket = None, (), None
                    if ticket == generation:
                        if enable == "zero":
                            slot = slots[0]
                            if (not identified or not sample.valid(monotonic(), slot)
                                    or sample.states[slot].state != 0
                                    or abs(sample.states[slot].velocity_rad_s) > STILL):
                                raise ValueError("电机存零被拒绝：反馈失效或电机未静止失能")
                            with self._lock:
                                if self._end.is_set() or ticket != self._generation:
                                    continue
                                link.send(GUARDED_ZERO, bytes([slot]))
                            link.wait_for_ack(GUARDED_ZERO, ACK_WAIT)
                            self.board_calibration = None
                            self.status = "存零请求已应答，请核对电机反馈并重新标定"
                            self._end.wait(.5)
                        elif enable:
                            if not identified or not sample.valid_group(monotonic(), slots) or any(
                                    sample.states[k].state not in (0, 1) for k in slots):
                                self.status = "使能拒绝：CAN 反馈过期或电机故障"
                            else:
                                self._armed_by_us = True
                                for slot in slots:
                                    with self._lock:
                                        if self._end.is_set() or ticket != self._generation:
                                            break
                                        link.send(GUARDED_ENABLE, bytes([slot]))
                                    link.wait_for_ack(GUARDED_ENABLE, .42)
                        else:
                            # Board support remains independent of newer timed feedback.
                            for slot in slots:
                                cmd = link.set_enabled(False, slot)
                                link.wait_for_ack(cmd, .25)
                    elif entry and identified:
                        at, ticket, positions = entry
                        now = monotonic()
                        slots = tuple(positions)
                        if (now-at <= COMMAND_AGE and sample.valid_group(now, slots)
                                and all(sample.states[k].state == 1 for k in slots)):
                            with self._lock:
                                if ticket == self._generation and not self._end.is_set():
                                    link.send(GUARDED_POSITION, guarded_payload(positions))
                                    self._sent_motion = True
                                else:
                                    continue
                            link.wait_for_ack(GUARDED_POSITION, ACK_WAIT)
                        else:
                            self._ack(link, GUARDED_HOLD, b"")
                            self.status = "目标未发送：命令或使能反馈已失效"
                    self._end.wait(max(0, POLL-(monotonic()-started)))
                if self._armed_by_us or self._sent_motion:
                    self._ack(link, GUARDED_HOLD, b"")
                self.status = "已断开"
        except (OSError, ValueError) as error:
            self.status = f"串口故障：{error}"
