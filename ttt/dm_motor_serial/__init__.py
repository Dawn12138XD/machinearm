"""USART1 transport for dm-motor-h7.

调用方 -> 帧编码 / 串口写入 -> STM32
STM32 -> 串口读取 / 流式拆帧 -> 调用方

FrameDecoder: 缓存字节流并提取校验通过的帧。
JointState: 保存单个关节的遥测字段。
DmMotorSerial: 管理串口、收发帧及常用命令。

参数速查
- BAUD_RATE = 921600，固件固定值，两端必须一致。
- timeout = 0.05 s，可按实测往返延迟调整，过短容易超时。
- MAX_PAYLOAD = 128 字节，与固件接收上限一致。
"""

from dataclasses import dataclass
from functools import reduce
import math
from operator import xor
import struct
from time import monotonic

BAUD_RATE = 921600
HEADER = b"\xaa\x55"
MAX_PAYLOAD = 128
JOINT_COUNT = 7
STATE_RECORD = struct.Struct("<BfffBB")
PONG = 0xF1
ALL_STATE = 0x81
ACK = 0x82


def encode_frame(command: int, payload: bytes = b"") -> bytes:
    """Build a firmware-compatible frame."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload exceeds 128 bytes")
    body = bytes((command, len(payload))) + payload
    return HEADER + body + bytes((reduce(xor, body, 0),))


class FrameDecoder:
    """属性 _buffer 为 bytearray，保存尚未解析的串口数据。"""

    def __init__(self):
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> None:
        self._buffer.extend(chunk)

    def pop(self) -> tuple[int, bytes] | None:
        while True:
            start = self._buffer.find(HEADER)
            if start < 0:
                self._buffer[:] = HEADER[:1] if self._buffer.endswith(HEADER[:1]) else b""
                return None
            del self._buffer[:start]
            if len(self._buffer) < 4:
                return None
            length = self._buffer[3]
            if length > MAX_PAYLOAD:
                del self._buffer[0]
                continue
            end = 5 + length
            if len(self._buffer) < end:
                return None
            if reduce(xor, self._buffer[2:end], 0) == 0:
                command = self._buffer[2]
                payload = bytes(self._buffer[4:end - 1])
                del self._buffer[:end]
                return command, payload
            del self._buffer[0]


@dataclass(frozen=True)
class JointState:
    """属性对应固件状态、角度、角速度、力矩及两路温度。"""

    state: int
    position_deg: float
    velocity_rad_s: float
    torque_nm: float
    mos_temp: int
    coil_temp: int


def decode_joint_states(payload: bytes) -> tuple[JointState, ...]:
    if len(payload) != JOINT_COUNT * STATE_RECORD.size:
        raise ValueError("expected 105 bytes of joint state")
    return tuple(JointState(*record) for record in STATE_RECORD.iter_unpack(payload))


class DmMotorSerial:
    """属性 _port 为 pySerial 串口，_decoder 为该串口的收包缓存，
    _timeout 为一次读帧的总等待时间。每个端口由单一调用方管理。
    """

    def __init__(self, port: str, *, timeout: float = 0.05):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        import serial

        self._port = serial.Serial(port, BAUD_RATE, timeout=timeout, write_timeout=timeout)
        self._decoder = FrameDecoder()
        self._timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._port.close()

    def send(self, command: int, payload: bytes = b"") -> None:
        frame = encode_frame(command, payload)
        if self._port.write(frame) != len(frame):
            raise OSError("incomplete USART frame write")

    def read_frame(self) -> tuple[int, bytes]:
        """Read the next frame, including unsolicited 0x81 state reports."""
        deadline = monotonic() + self._timeout
        while True:
            frame = self._decoder.pop()
            if frame is not None:
                return frame
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("waiting for a USART frame")
            self._port.timeout = remaining
            self._decoder.feed(self._port.read(min(self._port.in_waiting or 1, 256)))

    def ping(self) -> None:
        self.send(0xF0)

    def request_joint_states(self) -> None:
        self.send(0x30)

    def send_positions_deg(self, positions) -> None:
        """Send seven finite motor-coordinate angles, ordered J1 to J7."""
        angles = tuple(positions)
        if len(angles) != JOINT_COUNT or not all(map(math.isfinite, angles)):
            raise ValueError("expected seven finite angles in degrees")
        self.send(0x14, struct.pack("<7f", *angles))

    def disable_all(self) -> None:
        self.send(0x04)
