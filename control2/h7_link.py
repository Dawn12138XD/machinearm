"""dm-motor-h7 -> DmMotorSerial / FeedbackReader -> calibration_app.py / joint_control.py.

H7Link owns one polling thread and publishes immutable reads. When a control
session is supplied, the same thread serializes its guarded commands and ACKs.
"""
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

from serial.tools.list_ports import comports

from control_arm.backend.dm_motor_serial import CONTROL_USB_ID, DmMotorSerial
from control_arm.backend.dm_motor_serial.h7 import (ACK_WAIT, GUARDED_ENABLE, GUARDED_HOLD,
                                                      GUARDED_POSITION, MOTOR_POSITION_MAX, Feedback,
                                                      FeedbackReader, guarded_payload, read_board_calibration)

POLL_SECONDS = .05
STILL_RAD_S = .025


@dataclass(frozen=True)
class Port:
    name: str
    description: str
    usb_id: str | None
    h7_usb: bool


def ports():
    result = []
    for port in comports():
        vid_pid = (port.vid, port.pid)
        usb_id = (f"usb:{port.vid:04x}:{port.pid:04x}:{port.serial_number}"
                  if None not in vid_pid and port.serial_number else None)
        result.append(Port(port.device.upper(), port.description, usb_id, vid_pid == CONTROL_USB_ID))
    return sorted(result, key=lambda port: (not port.h7_usb, port.name))


@dataclass(frozen=True)
class Read:
    status: str
    sample: Feedback | None = None
    device_id: str | None = None


class H7Link:
    def __init__(self, port, motion=None):
        self.port = port
        self.read = Read("正在打开串口")
        self.motion = motion
        self._stop = Event()
        self._thread = Thread(target=self._run, name=f"Control2-H7-{port.name}", daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join()

    def _run(self):
        try:
            with DmMotorSerial(self.port.name) as link:
                self.read = Read("等待 H7 反馈")
                reader = FeedbackReader()
                guarded = GuardedH7(link, self._stop)
                try:
                    while not self._stop.is_set():
                        started = monotonic()
                        sample = reader.read(link)
                        if sample:
                            if sample.ages is not None:
                                self.read = Read("已连接 · 0x84", sample, f"h7:{sample.identity}")
                            else:
                                self.read = Read("已连接 · 0x81", sample, self.port.usb_id)
                        if self.motion is not None and not self._stop.is_set():
                            self.motion.process(guarded, sample, self.read.device_id)
                        self._stop.wait(max(0, POLL_SECONDS - (monotonic() - started)))
                finally:
                    if self.motion is not None:
                        self.motion.release(guarded)
        except (OSError, ValueError) as exc:
            self.read = Read(f"串口故障 · {exc}", device_id=self.read.device_id)


class GuardedH7:
    """Expose only the motion commands and read-only board limits used by the joint page."""

    def __init__(self, link, stop):
        self.link, self.stop = link, stop

    def _ack(self, command, payload, timeout=ACK_WAIT):
        self.link.send(command, payload)
        self.link.wait_for_ack(command, timeout)

    def hold(self):
        self._ack(GUARDED_HOLD, b"")

    def limits(self):
        return read_board_calibration(self.link)

    def _ordinary(self, command, payload, lock, allowed, timeout):
        with lock:
            if self.stop.is_set() or not allowed():
                return
            self.link.send(command, payload)
        self.link.wait_for_ack(command, timeout)

    def enable(self, slot, lock, allowed):
        self._ordinary(GUARDED_ENABLE, bytes([slot]), lock, allowed, .42)

    def disable(self, slot):
        if not self.stop.is_set():
            self.link.wait_for_ack(self.link.set_enabled(False, slot), .25)

    def reference(self, positions, lock, allowed):
        self._ordinary(GUARDED_POSITION, guarded_payload(positions), lock, allowed, ACK_WAIT)


def feedback_axis(sample, motor, now):
    if sample is not None and motor is not None and sample.display_valid(now, motor - 1):
        axis = sample.states[motor - 1]
        if axis.state in (0, 1) and abs(axis.position_deg) <= MOTOR_POSITION_MAX:
            return axis
    return None


def capture(read, motors, now, *, still=False):
    """Capture all requested IDs from one identified, valid frame."""
    if not read.device_id:
        raise ValueError("板卡身份未知。请连接能返回板卡 ID 或 USB 序列号的设备")
    result = {}
    for motor in motors:
        axis = feedback_axis(read.sample, motor, now)
        if axis is None:
            raise ValueError(f"电机 {motor} 的反馈无效，请检查供电、CAN 和串口")
        if still and abs(axis.velocity_rad_s) > STILL_RAD_S:
            raise ValueError(f"电机 {motor} 仍在移动，请等姿态稳定后重试")
        result[motor] = axis.position_deg
    sample = read.sample
    if sample and sample.ages is not None and not sample.valid_group(now, tuple(m - 1 for m in motors)):
        raise ValueError("所选电机的 CAN 反馈时间差过大，请重试")
    return result
