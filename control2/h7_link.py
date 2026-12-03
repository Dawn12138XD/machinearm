"""dm-motor-h7/main.c -> DmMotorSerial / FeedbackReader -> calibration_app.py.
joint_control.py -> H7Commands -> USART requests and matched ACKs -> joint_control.py.

H7Link owns the port and publishes immutable reads. H7Commands sends on the
same polling thread, using the protocol selected for the opened connection.
Polling targets 50 ms. Single-axis enable and disable ACK budgets are 420 ms
and 250 ms. Position and hold use the driver's 140 ms ACK budget.
"""
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

from serial.tools.list_ports import comports

from control_arm.backend.dm_motor_serial import (CONTROL_USB_ID, ENABLE_JOINT, POSITION_JOINT,
                                                 DmMotorSerial)
from control_arm.backend.dm_motor_serial.h7 import (ACK_WAIT, GUARDED_ENABLE, GUARDED_HOLD,
                                                      GUARDED_POSITION, MAX_AGE, MOTOR_POSITION_MAX, Feedback,
                                                      FeedbackReader, guarded_payload, read_board_calibration)

POLL_SECONDS = .05
STILL_RAD_S = .025
ENABLE_ACK_WAIT, DISABLE_ACK_WAIT = .42, .25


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
        self.release_status = None
        self.motion = motion
        self._stop = Event()
        self._thread = Thread(target=self._run, name=f"Control2-H7-{port.name}", daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join()
        return self.release_status

    def _run(self):
        try:
            with DmMotorSerial(self.port.name) as link:
                self.read = Read("等待 H7 反馈")
                reader = FeedbackReader()
                wire = H7Commands(link, self._stop)
                try:
                    while not self._stop.is_set():
                        started = monotonic()
                        sample = read_legacy(link) if wire.legacy else reader.read(link)
                        if sample:
                            if sample.ages is not None:
                                self.read = Read("已连接 · 0x84", sample, f"h7:{sample.identity}")
                            else:
                                self.read = Read("已连接 · 0x81", sample, self.port.usb_id)
                                if self.motion and self.port.usb_id and self.port.usb_id == self.motion.device:
                                    # Keep the USB identity and wire protocol fixed until reconnect.
                                    wire.legacy = True
                        if self.motion is not None and not self._stop.is_set():
                            self.motion.process(wire, sample, self.read.device_id)
                        self._stop.wait(max(0, POLL_SECONDS - (monotonic() - started)))
                finally:
                    if self.motion is not None:
                        self.release_status = self.motion.release(wire)
        except (OSError, ValueError) as exc:
            self.read = Read(f"串口故障 · {exc}", device_id=self.read.device_id)


def read_legacy(link):
    sent = monotonic()
    try:
        states = link.query_joint_states(timeout=ACK_WAIT)
    except TimeoutError:
        return None
    return Feedback(sent, states, None)


class H7Commands:
    """Use indexed original H7 commands or the extended guarded commands."""

    def __init__(self, link, stop):
        self.link, self.stop = link, stop
        self.legacy = False

    def hold(self, slots, board):
        if not self.legacy:
            self.link.send(GUARDED_HOLD)
            self.link.wait_for_ack(GUARDED_HOLD, ACK_WAIT)
            return
        # Original firmware keeps the previous position goal after a host timeout.
        # Replace it with the current motor angle only where feedback and limits allow.
        sample = read_legacy(self.link)
        unconfirmed = []
        for slot in slots:
            axis = feedback_axis(sample, slot + 1, monotonic())
            if axis is None:
                unconfirmed.append(f"ID {slot+1}")
            elif axis.state == 1:
                try:
                    if not board.min_deg[slot] <= axis.position_deg <= board.max_deg[slot]:
                        raise ValueError("实测角超出板端软限位")
                    self.link.discard_input()
                    self.link.send_joint_position_deg(slot, axis.position_deg)
                    self.link.wait_for_ack(POSITION_JOINT, ACK_WAIT)
                except (OSError, ValueError):
                    unconfirmed.append(f"ID {slot+1}")
        if unconfirmed:
            raise OSError(f"{', '.join(unconfirmed)} 保持未确认，原版 H7 可能继续执行上一目标")

    def limits(self):
        return read_board_calibration(self.link)

    def _ordinary(self, command, send, lock, allowed, timeout, deadline=float("inf")):
        with lock:
            if self.stop.is_set() or not allowed():
                return False
            if monotonic() > deadline:
                raise TimeoutError("发送参考前反馈已过期")
            if self.legacy:
                self.link.discard_input()
            send()
        self.link.wait_for_ack(command, timeout)
        return True

    def enable(self, slot, lock, allowed):
        if self.legacy:
            self._ordinary(ENABLE_JOINT, lambda: self.link.set_enabled(True, slot),
                           lock, allowed, ENABLE_ACK_WAIT)
        else:
            self._ordinary(GUARDED_ENABLE, lambda: self.link.send(GUARDED_ENABLE, bytes([slot])),
                           lock, allowed, ENABLE_ACK_WAIT)

    def disable(self, slot):
        if not self.stop.is_set():
            if self.legacy:
                self.link.discard_input()
            self.link.wait_for_ack(self.link.set_enabled(False, slot), DISABLE_ACK_WAIT)

    def reference(self, positions, lock, allowed, sample, acknowledged):
        if self.legacy:
            for slot, angle in positions.items():
                if not self._ordinary(POSITION_JOINT, lambda: self.link.send_joint_position_deg(slot, angle),
                                      lock, allowed, ACK_WAIT, sample.at + MAX_AGE):
                    return False
                acknowledged(slot)
        else:
            if not self._ordinary(GUARDED_POSITION,
                                  lambda: self.link.send(GUARDED_POSITION, guarded_payload(positions)),
                                  lock, allowed, ACK_WAIT):
                return False
            for slot in positions:
                acknowledged(slot)
        return True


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
