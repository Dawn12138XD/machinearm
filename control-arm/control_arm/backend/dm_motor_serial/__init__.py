"""USART1 transport for dm-motor-h7.

ASCII: explicit COM or USB discovery -> pySerial -> USART1 -> STM32
       caller <- response matching <- frame decoder <- pySerial

FrameDecoder: 缓存字节流并提取校验通过的帧。
JointState: 保存单个关节的遥测字段。
DmMotorSerial: 管理串口、收发帧及常用命令。

参数速查
- BAUD_RATE = 921600，固定 8N1、无流控，与网页及固件一致。
- CONTROL_USB_ID = 2E88:4603，供默认串口发现使用。其他适配器手动选 COM。
- IO_TIMEOUT = 0.05 s，默认帧等待与写超时，建议 0.03–0.10 s。
- READ_IDLE = 0.001 s，串口无待读字节时的轮询间隔。
- PROBE_TIMEOUT = 1.0 s，默认只读连通单项等待，建议 0.5–2 s。
- MAX_PAYLOAD = 128 字节，与固件接收上限一致。
"""

from dataclasses import dataclass
from functools import reduce
import math
from operator import xor
import struct
from time import monotonic, sleep

BAUD_RATE = 921600
CONTROL_USB_ID = (0x2E88, 0x4603)
IO_TIMEOUT = 0.05
READ_IDLE = 0.001
PROBE_TIMEOUT = 1.0
HEADER = b"\xaa\x55"
MAX_PAYLOAD = 128
JOINT_COUNT = 7
STATE_RECORD = struct.Struct("<BfffBB")
PONG = 0xF1
ALL_STATE = 0x81
ACK = 0x82
PING = 0xF0
QUERY_ALL = 0x30
ENABLE_JOINT = 0x01
DISABLE_JOINT = 0x02
ENABLE_ALL = 0x03
DISABLE_ALL = 0x04
POSITION_JOINT = 0x10
POSITION_ALL = 0x14
SET_COMPLIANCE = 0x15
RESPONSE_LENGTHS = {PONG: 0, ALL_STATE: JOINT_COUNT * STATE_RECORD.size, ACK: 2}


def list_serial_ports() -> dict[str, tuple[str, bool]]:
    """List COM names, descriptions and control board USB matches without opening ports."""
    from serial.tools.list_ports import comports

    return {port.device.upper(): (port.description, (port.vid, port.pid) == CONTROL_USB_ID)
            for port in comports()}


def detect_control_port() -> str:
    """Find the single matching USB CDC port without opening any port."""
    ports = sorted(name for name, (_, matches) in list_serial_ports().items() if matches)
    if not ports:
        vid, pid = CONTROL_USB_ID
        raise OSError(f"未找到 USB 串口设备 {vid:04X}:{pid:04X}，请连接控制板或手动指定 COM 口")
    if len(ports) > 1:
        raise OSError(f"找到多个匹配的 USB 串口（{', '.join(ports)}），请手动指定对应的 COM 口")
    return ports[0]


def encode_frame(command: int, payload: bytes = b"") -> bytes:
    """Build a firmware-compatible frame."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload exceeds 128 bytes")
    body = bytes((command, len(payload))) + payload
    return HEADER + body + bytes((reduce(xor, body, 0),))


class FrameDecoder:
    """_buffer 缓存未解析的字节，_payload_lengths 记录已知命令的载荷长度。"""

    def __init__(self, payload_lengths: dict[int, int] | None = None):
        self._buffer = bytearray()
        self._payload_lengths = payload_lengths or {}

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
            command, length = self._buffer[2:4]
            if length > MAX_PAYLOAD or length != self._payload_lengths.get(command, length):
                del self._buffer[0]
                continue
            end = 5 + length
            if len(self._buffer) < end:
                return None
            if reduce(xor, self._buffer[2:end], 0) == 0:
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


class CommandRejectedError(OSError):
    """控制板已应答，但返回了非零结果码。"""


class DmMotorSerial:
    """属性 _port 为 pySerial 串口，_decoder 为该串口的收包缓存，
    _timeout 为一次读帧的总等待时间。每个端口由单一调用方管理。
    """

    def __init__(self, port: str, *, timeout: float = IO_TIMEOUT):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        import serial

        self._port = serial.Serial(
            port=port, baudrate=BAUD_RATE, bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE, xonxoff=False, rtscts=False, dsrdtr=False,
            timeout=0, write_timeout=timeout,
        )
        self._decoder = FrameDecoder(RESPONSE_LENGTHS)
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

    def read_frame(self, *, timeout: float | None = None) -> tuple[int, bytes]:
        """Read one frame, including unsolicited 0x81 state reports."""
        deadline = monotonic() + (self._timeout if timeout is None else timeout)
        while True:
            frame = self._decoder.pop()
            if frame is not None:
                return frame
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("waiting for a USART frame")
            waiting = self._port.in_waiting
            if waiting:
                self._decoder.feed(self._port.read(min(waiting, 256)))
            else:
                # Updating pySerial timeout during reception reconfigures the Windows COM port.
                sleep(min(READ_IDLE, remaining))

    def _wait_for_reply(self, response: int, timeout: float, *, ack_for: int | None = None) -> bytes:
        deadline = monotonic() + timeout
        while (remaining := deadline - monotonic()) > 0:
            try:
                command, payload = self.read_frame(timeout=remaining)
            except TimeoutError:
                break
            if command == response and (ack_for is None or payload[0] == ack_for):
                return payload
        expected = f"0x{response:02X}" if ack_for is None else f"0x{response:02X} / 命令 0x{ack_for:02X}"
        raise TimeoutError(f"{timeout:g} s 内未收到 {expected} 应答")

    def discard_input(self) -> None:
        """Discard buffered telemetry before a new configuration or feedback transaction."""
        self._port.reset_input_buffer()
        self._decoder = FrameDecoder(RESPONSE_LENGTHS)

    def ping(self) -> None:
        self.send(PING)

    def request_joint_states(self) -> None:
        self.send(QUERY_ALL)

    def handshake(self, timeout: float = PROBE_TIMEOUT) -> None:
        self.discard_input()
        self.ping()
        self._wait_for_reply(PONG, timeout)

    def query_joint_states(self, timeout: float = PROBE_TIMEOUT) -> tuple[JointState, ...]:
        """Receive the next seven-axis report after discarding queued telemetry."""
        self.discard_input()
        self.request_joint_states()
        return decode_joint_states(self._wait_for_reply(ALL_STATE, timeout))

    def wait_for_ack(self, command: int, timeout: float = PROBE_TIMEOUT) -> None:
        payload = self._wait_for_reply(ACK, timeout, ack_for=command)
        if payload[1] != 0:
            raise CommandRejectedError(f"控制板拒绝 0x{command:02X} 指令（结果码 {payload[1]}）")

    def send_positions_deg(self, positions) -> None:
        """Send seven finite motor-coordinate angles, ordered J1 to J7."""
        angles = tuple(positions)
        if len(angles) != JOINT_COUNT or not all(map(math.isfinite, angles)):
            raise ValueError("expected seven finite angles in degrees")
        self.send(POSITION_ALL, struct.pack("<7f", *angles))

    def set_enabled(self, enabled: bool, joint: int | None = None) -> int:
        """Send an enable/disable command and return the command expected in ACK."""
        if joint is None:
            command = ENABLE_ALL if enabled else DISABLE_ALL
            self.send(command)
        else:
            if not 0 <= joint < JOINT_COUNT:
                raise ValueError("invalid joint index")
            command = ENABLE_JOINT if enabled else DISABLE_JOINT
            self.send(command, bytes((joint,)))
        return command

    def send_joint_position_deg(self, joint: int, position: float) -> None:
        if not 0 <= joint < JOINT_COUNT or not math.isfinite(position):
            raise ValueError("invalid joint index or position")
        self.send(POSITION_JOINT, struct.pack("<Bf", joint, position))

    def set_compliance(self, kp: float, kd: float, max_vel: float = 1.5, joint: int | None = None) -> int:
        """Send MIT compliance parameters (kp, kd, max_vel) to one joint or all (0xFF)."""
        if not all(math.isfinite(v) and v >= 0 for v in (kp, kd, max_vel)):
            raise ValueError("compliance parameters must be finite and non-negative")
        if joint is None:
            idx = 0xFF
        else:
            if not 0 <= joint < JOINT_COUNT:
                raise ValueError("invalid joint index")
            idx = joint
        self.send(SET_COMPLIANCE, struct.pack("<Bfff", idx, kp, kd, max_vel))
        return SET_COMPLIANCE

    def disable_all(self) -> None:
        self.set_enabled(False)
