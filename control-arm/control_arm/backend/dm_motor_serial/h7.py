"""H7 USART query -> matched feedback -> hardware.py interlocks.
pages.py / runtime.py -> motor-h7 Flash payloads -> ACK and 0x83 readback.

Feedback keeps degrees, rad/s, per-axis CAN age and board identity.
FeedbackReader recognizes protected motion only by a full nonce-matched timed
reply. Legacy 0x81 reports feed display only, using host age and CAN-offline status.
Defaults: ACK_WAIT=.14 s, CAN_AGE_MAX=.15 s, MAX_AGE=.20 s, MAX_SKEW=.08 s,
LEGACY_REPROBE=.50 s. Motor position fields cover +/-12.5 rad in degrees.
Flash writes allow 3 s for erase/program. Limits use 0.1 deg in [-360, 360],
with width > 5 deg. Flash zero offsets can reach +/-720 deg. Hanging zero
readback must match live angles within 2 deg.
"""
from dataclasses import dataclass
from math import degrees, floor, isfinite
from secrets import token_bytes
from struct import Struct
from time import monotonic

if __package__:
    from . import JOINT_COUNT, STATE_RECORD, decode_joint_states
else:
    from __init__ import JOINT_COUNT, STATE_RECORD, decode_joint_states

QUERY_TIMED, TIMED_STATE = 0x32, 0x84
GUARDED_POSITION, GUARDED_ENABLE, GUARDED_HOLD, GUARDED_ZERO = 0x2A, 0x2B, 0x2C, 0x2D
SET_SOFT_LIMITS, QUERY_CALIBRATION, CALIBRATION_STATE = 0x18, 0x19, 0x83
CAPTURE_HANGING, SET_POLARITY, READ_CALIBRATION = b"\x01", b"\x02", b"\x03"
ACK_WAIT = .14
FLASH_ACK_WAIT = 3.
HANGING_TOLERANCE_DEG = 2.
CAN_AGE_MAX, MAX_AGE, MAX_SKEW = .15, .20, .08
LEGACY_REPROBE = .50
MOTOR_POSITION_MAX = degrees(12.5)
FLASH_ZERO_MAX_DEG = 720.
CAN_OFFLINE = 0x0F
NONCE_SIZE = 4
STATE_SIZE = STATE_RECORD.size * JOINT_COUNT
AGE_RECORD = Struct(f"<{JOINT_COUNT}H")
BOARD_ID = Struct("<I")
MOTORS = Struct(f"<{JOINT_COUNT}f")
TIMED_SIZE = NONCE_SIZE + STATE_SIZE + AGE_RECORD.size + BOARD_ID.size
CALIBRATION_RECORD = Struct("<B7b7f7h7h")
POLARITY_RECORD = Struct("<7b7f")
SOFT_LIMITS_RECORD = Struct("<14h")


@dataclass(frozen=True)
class BoardCalibration:
    calibrated: bool
    direction: tuple
    zero_deg: tuple
    min_deg: tuple
    max_deg: tuple
    arm_side: int = 0  # 0 unset, 1 right, 2 left, 3 reserved

    @property
    def reference(self):
        return POLARITY_RECORD.pack(*self.direction, *self.zero_deg).hex() if self.calibrated else None

    def flip(self, slot):
        signs = list(self.direction)
        signs[slot] *= -1
        return SET_POLARITY + POLARITY_RECORD.pack(*signs, *self.zero_deg)


def board_limits_payload(limits):
    values = tuple(limits)
    if len(values) != JOINT_COUNT:
        raise ValueError("Flash 限位需要 J1–J7 的七组上下限")
    encoded = []
    for slot, (low, high) in enumerate(values, 1):
        if not (isfinite(low) and isfinite(high) and -360 <= low < high <= 360):
            raise ValueError(f"J{slot} 限位须位于 -360° 至 360° 内且下限小于上限")
        low, high = floor(low*10 + .5), floor(high*10 + .5)
        if high-low <= 50:
            raise ValueError(f"J{slot} 限位跨度须大于 5°")
        encoded.extend((low, high))
    return SOFT_LIMITS_RECORD.pack(*encoded)


def check_flash_write(command, payload, before, after, sample):
    """Check the same fields motor-h7 edits and ensure the others survived."""
    limits = tuple(zip(before.min_deg, before.max_deg))
    reference = before.reference
    if command == SET_SOFT_LIMITS:
        raw = SOFT_LIMITS_RECORD.unpack(payload)
        limits = tuple((low/10, high/10) for low, high in zip(raw[::2], raw[1::2]))
    elif payload[:1] == SET_POLARITY:
        expected = POLARITY_RECORD.unpack(payload[1:])
        if (not after.calibrated or after.direction != expected[:7]
                or any(abs(a-b) > .001 for a, b in zip(after.zero_deg, expected[7:], strict=True))):
            raise ValueError("Flash 极性或零偏回读与写入内容不符")
        reference = after.reference
    else:
        if (not after.calibrated or before.direction != after.direction
                or any(abs(z-s.position_deg) > HANGING_TOLERANCE_DEG
                       for z, s in zip(after.zero_deg, sample.states, strict=True))):
            raise ValueError("Flash 下垂零位回读与采样姿态或极性不符")
        reference = after.reference
    if (after.reference != reference or after.calibrated != (reference is not None)
            or tuple(zip(after.min_deg, after.max_deg)) != limits):
        raise ValueError("Flash 回读与写入内容不符")


def read_board_calibration(link, timeout=ACK_WAIT):
    """Read the dm-motor-h7 Flash report. Subcommand 03 has no write side effect."""
    link.send(QUERY_CALIBRATION, READ_CALIBRATION)
    deadline = monotonic() + timeout
    while (remaining := deadline-monotonic()) > 0:
        cmd, body = link.read_frame(timeout=remaining)
        if cmd == CALIBRATION_STATE and len(body) == CALIBRATION_RECORD.size:
            status, *fields = CALIBRATION_RECORD.unpack(body)
            direction, zero = tuple(fields[:7]), tuple(fields[7:14])
            low, high = (tuple(n / 10 for n in fields[start:start+7]) for start in (14, 21))
            if (status & ~0x31 or any(d not in (-1, 1) for d in direction)
                    or any(not isfinite(z) or abs(z) > FLASH_ZERO_MAX_DEG for z in zero)
                    or any(a < -3600 or b > 3600 or b-a <= 50
                           for a, b in zip(fields[14:21], fields[21:], strict=True))):
                raise ValueError("H7 Flash 标定格式或范围错误")
            link.wait_for_ack(QUERY_CALIBRATION, max(0, deadline-monotonic()))
            return BoardCalibration(bool(status & 1), direction, zero, low, high, (status >> 4) & 3)
    raise TimeoutError("未收到 H7 Flash 标定")


@dataclass(frozen=True)
class Feedback:
    at: float
    states: tuple
    ages: tuple | None
    identity: str | None = None

    def display_valid(self, now, motor):
        state = self.states[motor]
        return (0 <= now-self.at <= MAX_AGE and state.state != CAN_OFFLINE
                and isfinite(state.position_deg) and isfinite(state.velocity_rad_s)
                and (self.ages is None or self.valid(now, motor)))

    def valid(self, now, motor):
        state = self.states[motor]
        return (self.ages is not None and self.ages[motor] <= CAN_AGE_MAX
                and 0 <= now-self.at and now-self.at+self.ages[motor] <= MAX_AGE
                and state.state != CAN_OFFLINE
                and isfinite(state.position_deg) and isfinite(state.velocity_rad_s))

    def valid_group(self, now, slots=tuple(range(JOINT_COUNT))):
        return (bool(slots) and all(self.valid(now, slot) for slot in slots)
                and max(self.ages[slot] for slot in slots)-min(self.ages[slot] for slot in slots) <= MAX_SKEW)


def decode_timed(body, nonce, at):
    if len(body) != TIMED_SIZE or body[:NONCE_SIZE] != nonce:
        raise ValueError("H7 状态回复序号或载荷错误")
    age_at = NONCE_SIZE + STATE_SIZE
    states = decode_joint_states(body[NONCE_SIZE:age_at])
    ages = tuple(age/1000 for age in AGE_RECORD.unpack_from(body, age_at))
    identity = BOARD_ID.unpack_from(body, age_at+AGE_RECORD.size)[0]
    return Feedback(at, states, ages, f"{identity:08X}")


class FeedbackReader:
    """The connection owns its capability state; timed feedback cannot downgrade."""

    def __init__(self, *, timeout=ACK_WAIT, legacy_timeout=None):
        self.timeout = timeout
        self.legacy_timeout = timeout if legacy_timeout is None else legacy_timeout
        self.timed_seen = False
        self._probe_after = float("-inf")

    def read(self, link):
        if self.timed_seen or monotonic() >= self._probe_after:
            sample = self._read_timed(link)
            if sample is not None:
                self.timed_seen = True
                return sample
            if self.timed_seen:
                return None
            self._probe_after = monotonic() + LEGACY_REPROBE
        sent = monotonic()
        try:
            states = link.query_joint_states(timeout=self.legacy_timeout)
        except TimeoutError:
            return None
        return Feedback(sent, states, None)

    def _read_timed(self, link):
        nonce = token_bytes(NONCE_SIZE)
        sent = monotonic()
        link.send(QUERY_TIMED, nonce)
        deadline = sent + self.timeout
        while (remaining := deadline-monotonic()) > 0:
            try:
                cmd, body = link.read_frame(timeout=remaining)
            except TimeoutError:
                break
            if cmd == TIMED_STATE and len(body) == TIMED_SIZE and body[:NONCE_SIZE] == nonce:
                return decode_timed(body, nonce, sent)
        return None


def guarded_payload(positions):
    if not positions or not all(isinstance(slot, int) and 0 <= slot < JOINT_COUNT
                                for slot in positions):
        raise ValueError("实机电机索引无效")
    if any(not isfinite(q) or abs(q) > MOTOR_POSITION_MAX for q in positions.values()):
        raise ValueError("实机电机角无效")
    mask = sum(1 << slot for slot in positions)
    return bytes([mask]) + MOTORS.pack(*(positions.get(i, 0.) for i in range(JOINT_COUNT)))
