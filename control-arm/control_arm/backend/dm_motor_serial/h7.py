"""H7 USART query -> matched feedback -> hardware.py interlocks.

Feedback keeps degrees, rad/s, per-axis CAN age and board identity.
FeedbackReader recognizes protected motion only by a full nonce-matched timed
reply. Legacy boards report raw angles through an explicit 0x30 query.
Defaults: ACK_WAIT=.14 s, CAN_AGE_MAX=.15 s, MAX_AGE=.20 s, MAX_SKEW=.08 s,
LEGACY_REPROBE=.50 s. Motor position fields cover +/-12.5 rad in degrees.
"""
from dataclasses import dataclass
from math import degrees, isfinite
from secrets import token_bytes
from struct import Struct
from time import monotonic

if __package__:
    from . import JOINT_COUNT, STATE_RECORD, decode_joint_states
else:
    from __init__ import JOINT_COUNT, STATE_RECORD, decode_joint_states

QUERY_TIMED, TIMED_STATE = 0x32, 0x84
GUARDED_POSITION, GUARDED_ENABLE, GUARDED_HOLD, GUARDED_ZERO = 0x2A, 0x2B, 0x2C, 0x2D
QUERY_CALIBRATION, CALIBRATION_STATE = 0x19, 0x83
ACK_WAIT = .14
CAN_AGE_MAX, MAX_AGE, MAX_SKEW = .15, .20, .08
LEGACY_REPROBE = .50
MOTOR_POSITION_MAX = degrees(12.5)
NONCE_SIZE = 4
STATE_SIZE = STATE_RECORD.size * JOINT_COUNT
AGE_RECORD = Struct(f"<{JOINT_COUNT}H")
BOARD_ID = Struct("<I")
MOTORS = Struct(f"<{JOINT_COUNT}f")
TIMED_SIZE = NONCE_SIZE + STATE_SIZE + AGE_RECORD.size + BOARD_ID.size
CALIBRATION_RECORD = Struct("<B7b7f7h7h")


@dataclass(frozen=True)
class BoardCalibration:
    calibrated: bool
    direction: tuple
    zero_deg: tuple
    min_deg: tuple
    max_deg: tuple


def read_board_calibration(link, timeout=ACK_WAIT):
    """Read the dm-motor-h7 Flash report. Subcommand 03 has no write side effect."""
    link.send(QUERY_CALIBRATION, b"\x03")
    deadline = monotonic() + timeout
    while (remaining := deadline-monotonic()) > 0:
        cmd, body = link.read_frame(timeout=remaining)
        if cmd == CALIBRATION_STATE and len(body) == CALIBRATION_RECORD.size:
            calibrated, *fields = CALIBRATION_RECORD.unpack(body)
            direction, zero = tuple(fields[:7]), tuple(fields[7:14])
            low, high = (tuple(n / 10 for n in fields[start:start+7]) for start in (14, 21))
            if (calibrated not in (0, 1) or any(d not in (-1, 1) for d in direction)
                    or any(not isfinite(z) or abs(z) > MOTOR_POSITION_MAX for z in zero)
                    or any(not -360 <= a < b-5 <= 355 for a, b in zip(low, high, strict=True))):
                raise ValueError("H7 Flash 标定格式或范围错误")
            link.wait_for_ack(QUERY_CALIBRATION, max(0, deadline-monotonic()))
            return BoardCalibration(bool(calibrated), direction, zero, low, high)
    raise TimeoutError("未收到 H7 Flash 标定")


@dataclass(frozen=True)
class Feedback:
    at: float
    states: tuple
    ages: tuple | None
    identity: str | None = None

    def valid(self, now, motor):
        state = self.states[motor]
        return (self.ages is not None and self.ages[motor] <= CAN_AGE_MAX
                and 0 <= now-self.at and now-self.at+self.ages[motor] <= MAX_AGE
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
        try:
            states = link.query_joint_states(timeout=self.legacy_timeout)
        except TimeoutError:
            return None
        return Feedback(monotonic(), states, None)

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
