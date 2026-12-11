"""PSO reference -> dm_motor_serial -> calibrated, rate-limited motor positions.
Joint buttons / latest slider target -> single-axis position or power -> USART1.
USART1 -> dm_motor_serial -> raw angle/status -> both modes / simulation pose sync.

MotorCalibration validates one arm's port, axis mapping and motor limits.
HardwareSession streams the latest reference on a worker per configured arm.

Parameter index (model-side units):
  PERIOD .10 s (.08–.15): serial transaction/update period.
  MAX_SPEED .35 rad/s: commissioning rate limit, separate from simulation.
  ALIGNMENT .12 rad, FOLLOW_ERROR .20 rad: startup and running guards.
  MAX_AGE .30 s: stale UI command cut-off.
  CONNECT_TIMEOUT 1.0 s (.5–2.0): first seven-axis status after opening COM.
  REPLY_TIMEOUT .18 s (.15–.30): telemetry and position ACK.
  FEEDBACK_MAX_AGE .50 s (.30–.75): UI feedback freshness.
  ENABLE_ONE_TIMEOUT .4 s: single-axis power commands and disable-all ACK.
  ENABLE_ALL_TIMEOUT 3.0 s: board startup and seven sequential CAN enables.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

if __package__:
    from .dm_motor_serial import (DISABLE_ALL, ENABLE_ALL, JOINT_COUNT, POSITION_ALL, POSITION_JOINT,
                                  SET_COMPLIANCE, CommandRejectedError, DmMotorSerial)
    from .dual_arm_model import SIDES
else:
    from dm_motor_serial import (DISABLE_ALL, ENABLE_ALL, JOINT_COUNT, POSITION_ALL, POSITION_JOINT,
                                 SET_COMPLIANCE, CommandRejectedError, DmMotorSerial)
    from dual_arm_model import SIDES

PERIOD = .10
MAX_SPEED = .35
ALIGNMENT = .12
FOLLOW_ERROR = .20
MAX_AGE = .30
CONNECT_TIMEOUT = 1.
REPLY_TIMEOUT = .18
FEEDBACK_MAX_AGE = .50
ENABLE_ALL_TIMEOUT = 3.
ENABLE_ONE_TIMEOUT = .4
TEACH_KP = 0.
TEACH_KD = .35
HOLD_KP = 3.
HOLD_KD = .35
DEFAULT_MAX_VEL = 1.5
IDENTITY = {"zero_deg": 0., "direction": 1., "ratio": 1.}
STATE_LABELS = {0: "失能", 1: "使能"}


@dataclass(frozen=True)
class MotorCalibration:
    """port is one COM endpoint. The five arrays are J1–J7 in firmware order.
    zero_deg, direction and ratio map model angles to absolute motor angles.
    min_deg/max_deg are measured bounds in the motor coordinates.
    """

    port: str | None
    zero_deg: np.ndarray
    direction: np.ndarray
    ratio: np.ndarray
    min_deg: np.ndarray | None
    max_deg: np.ndarray | None

    @classmethod
    def load(cls, path):
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict) or not document or not document.keys() <= set(SIDES):
            raise ValueError("配置需包含 left 和/或 right")
        result = {}
        for side, row in document.items():
            try:
                port = row.get("port")
                if port is not None:
                    port = port.strip().upper()
                if port and port != "COMX" and not re.fullmatch(r"COM[1-9][0-9]*", port):
                    raise ValueError("串口应为 COM 端口")
                if port in ("", "COMX"):
                    port = None
                zero, direction, ratio = (
                    cls._angles(row.get(key, [default] * JOINT_COUNT)) for key, default in IDENTITY.items()
                )
                if not np.all(np.isin(direction, [-1, 1])) or np.any(ratio <= 0):
                    raise ValueError("direction 须为 ±1，ratio 须为正")
                lower, upper = row.get("min_deg"), row.get("max_deg")
                lower, upper = cls.parse_limits(lower, upper)
                result[side] = cls(port, zero, direction, ratio, lower, upper)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{side} 实机标定错误 ({exc})") from exc
        configured_ports = [c.port for c in result.values() if c.port]
        if len(set(configured_ports)) != len(configured_ports):
            raise ValueError("左右臂须使用不同的 COM 端口")
        return result

    @staticmethod
    def _angles(values):
        angles = np.asarray(values, dtype=float)
        if angles.shape != (JOINT_COUNT,) or not np.all(np.isfinite(angles)):
            raise ValueError("标定参数每项须包含七个有限数")
        return angles

    @staticmethod
    def parse_limits(lower, upper):
        if lower is None and upper is None:
            return None, None
        if not all(isinstance(values, list) and len(values) == JOINT_COUNT for values in (lower, upper)):
            raise ValueError("min_deg 和 max_deg 须各有七项")
        lows, highs = [], []
        for index, (lo, hi) in enumerate(zip(lower, upper), 1):
            if lo is None and hi is None:
                lows.append(np.nan)
                highs.append(np.nan)
                continue
            if lo is None or hi is None or not np.isfinite([float(lo), float(hi)]).all() or float(lo) >= float(hi):
                raise ValueError(f"J{index} 的 min_deg 和 max_deg 须成对填写，且下限小于上限")
            lows.append(float(lo))
            highs.append(float(hi))
        return np.array(lows), np.array(highs)

    def save(self, path, side):
        """Atomically update one arm, preserving the other arm's existing values."""
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        row = doc[side]
        row.update(zero_deg=self.zero_deg.tolist(), direction=self.direction.tolist(), ratio=self.ratio.tolist())
        for key in ("min_deg", "max_deg"):
            limits = getattr(self, key)
            row[key] = None if limits is None else [float(v) if np.isfinite(v) else None for v in limits]
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temp = Path(handle.name)
                json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            self.load(temp)
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def has_limits(self, joint):
        return self.min_deg is not None and np.isfinite(self.min_deg[joint])

    def require_limits(self, joint=None):
        axes = range(JOINT_COUNT) if joint is None else (joint,)
        missing = [f"J{i + 1}" for i in axes if not self.has_limits(i)]
        if missing:
            raise ValueError(f"请在「零位与行程」填写 {'、'.join(missing)} 的 min_deg 和 max_deg")

    def to_model(self, motor_deg, joint=None):
        index = slice(None) if joint is None else joint
        return np.deg2rad((motor_deg - self.zero_deg[index]) / (self.direction[index] * self.ratio[index]))

    def to_motor(self, q, joint=None):
        index = slice(None) if joint is None else joint
        return self.zero_deg[index] + self.direction[index] * self.ratio[index] * np.rad2deg(q)

    def model_limits(self, limits):
        lower, upper = limits
        if self.min_deg is None:
            return lower, upper
        a = self.to_model(self.min_deg)
        b = self.to_model(self.max_deg)
        return np.fmax(lower, np.minimum(a, b)), np.fmin(upper, np.maximum(a, b))

    def check_motor(self, position, joint=None):
        self.require_limits(joint)
        lower, upper = self.min_deg, self.max_deg
        if joint is not None:
            lower, upper = lower[joint], upper[joint]
        invalid = ~np.isfinite(position) | (position < lower) | (position > upper)
        if np.any(invalid):
            axes = np.flatnonzero(invalid)
            labels = "、".join(f"J{i + 1}" for i in axes) if joint is None else f"J{joint + 1}"
            raise ValueError(f"{labels} 位置超过实机标定行程")

    def encode_motor(self, value, joint=None):
        index = slice(None) if joint is None else joint
        lower, upper = self.min_deg[index], self.max_deg[index]
        encoded = np.asarray(value, dtype=np.float32)
        encoded = np.where(encoded < lower, np.nextafter(encoded, np.float32(np.inf)), encoded)
        encoded = np.where(encoded > upper, np.nextafter(encoded, np.float32(-np.inf)), encoded)
        self.check_motor(encoded, joint)
        return encoded


class HardwareSession:
    """calibration/limits define the selected arm's maps. latest is a copied,
    timestamped command from the UI. stop/thread own worker lifecycle.
    status is the last connection, hold or fault message shown to the user.
    ready is set after the first 0x81. tracking requests PSO output on the same
    worker. mode records the active operation. telemetry holds a timestamp and
    raw JointState records. requests holds one explicit button command.
    _live_targets coalesces pending slider values by axis under _live_lock.
    """

    def __init__(self, calibration, lower, upper):
        self.calibration = calibration
        self.limits = lower, upper
        self.latest = None
        self.stop = Event()
        self.ready = Event()
        self.tracking = Event()
        self.thread = None
        self.mode = None
        self.telemetry = None
        self.requests = Queue(maxsize=1)
        self._live_lock = Lock()
        self._live_enabled = False
        self._live_targets = {}
        self.auto_disable = True
        self.teach_mode = False
        self.status = self.port_status()

    def port_status(self):
        port = self.calibration.port
        return f"{port} 等待实机连接" if port else "请先选择 COM 口"

    def is_opening_or_connected(self):
        return self.thread is not None and self.thread.is_alive()

    def select_port(self, port):
        if self.is_opening_or_connected():
            raise RuntimeError("请先断开该臂串口")
        self.calibration = replace(self.calibration, port=port or None)
        self.status = self.port_status()

    def publish(self, q):
        self.latest = monotonic(), q.copy()

    def start(self, q):
        if not self.joint_connected:
            raise RuntimeError("请先连接实机并等待七轴反馈，或等待上一段实机输出结束")
        self.set_realtime(False)
        self.publish(q)
        self.tracking.set()
        try:
            self._enqueue("tracking", None, self.latest[1])
        except RuntimeError:
            self.tracking.clear()
            raise

    def connect(self):
        if self.is_opening_or_connected():
            raise RuntimeError("等待上一条实机连接退出")
        if self.calibration.port is None:
            raise ValueError("请先在窗口顶部选择 COM 口")
        self.mode = "joints"
        self.stop.clear()
        self.ready.clear()
        self.tracking.clear()
        self.teach_mode = False
        self.set_realtime(False)
        self.telemetry = None
        self.requests = Queue(maxsize=1)
        self.status = f"{self.calibration.port} 正在打开串口"
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def cancel(self):
        self.stop.set()
        self.stop_tracking()
        self.set_realtime(False)

    def stop_tracking(self):
        self.tracking.clear()

    @property
    def joint_connected(self):
        return (self.mode == "joints" and self.ready.is_set()
                and not self.stop.is_set() and not self.tracking.is_set())

    def request(self, operation, joint=None, value=None):
        if not self.joint_connected:
            raise RuntimeError("请先连接实机并等待七轴反馈，或先停止实机点位输出")
        if operation in ("enable", "disable"):
            self.set_realtime(False)
        self._enqueue(operation, joint, value)

    def _enqueue(self, operation, joint, value):
        try:
            self.requests.put_nowait((operation, joint, value))
        except Full as exc:
            raise RuntimeError("请等待上一条关节指令处理") from exc

    def set_realtime(self, enabled):
        with self._live_lock:
            if enabled and not self.joint_connected:
                raise RuntimeError("请先连接实机并等待七轴反馈")
            self._live_enabled = enabled
            self._live_targets.clear()

    @property
    def realtime_enabled(self):
        with self._live_lock:
            return self._live_enabled

    def request_live_position(self, joint, value):
        with self._live_lock:
            if self._live_enabled and self.joint_connected:
                self._live_targets[joint] = value

    def _take_live_position(self):
        with self._live_lock:
            joint = next(iter(self._live_targets), None)
            if joint is not None:
                return "position", joint, self._live_targets.pop(joint)

    def _read_states(self, link, timeout=REPLY_TIMEOUT):
        states = link.query_joint_states(timeout)
        self.telemetry = monotonic(), states
        return states

    def fresh_states(self):
        packet = self.telemetry
        if packet is not None and self.ready.is_set() and monotonic() - packet[0] <= FEEDBACK_MAX_AGE:
            return packet[1]

    def model_feedback_pose(self):
        """Map a recent feedback snapshot to model radians for display and pose sync."""
        states = self.fresh_states()
        if not self.joint_connected or states is None:
            raise ValueError("请先连接实机并等待有效七轴反馈")
        return self._model_pose([state.position_deg for state in states])

    def model_feedback_pose_clamped(self):
        """Map recent feedback to model radians, clamping out-of-range axes for 3D mirroring."""
        states = self.fresh_states()
        if not self.joint_connected or states is None:
            raise ValueError("请先连接实机并等待有效七轴反馈")
        motor_deg = [state.position_deg for state in states]
        if not np.all(np.isfinite(motor_deg)):
            raise ValueError("实际角度反馈无效")
        q = self.calibration.to_model(np.asarray(motor_deg))
        if not np.all(np.isfinite(q)):
            raise ValueError("实际角度反馈无效")
        lower, upper = self.limits
        clamped = bool(np.any(q < lower) or np.any(q > upper))
        return np.clip(q, lower, upper), clamped

    def tracking_setup(self):
        """Return the live start pose and the model/physical range intersection."""
        states = self.fresh_states()
        if not self.joint_connected or states is None:
            raise RuntimeError("请先连接实机并等待七轴反馈，或等待上一段实机输出结束")
        pose = self._model_pose(self._checked_motor_feedback(states))
        bounds = self.calibration.model_limits(self.limits)
        if np.any(bounds[0] >= bounds[1]):
            raise ValueError("标定行程与模型关节限位没有有效交集，请核对零位与行程")
        return pose, bounds

    def _model_pose(self, motor_deg):
        if not np.all(np.isfinite(motor_deg)):
            raise ValueError("实际角度反馈无效")
        q = self.calibration.to_model(np.asarray(motor_deg))
        lower, upper = self.limits
        if not np.all(np.isfinite(q)) or np.any(q < lower) or np.any(q > upper):
            raise ValueError("实机反馈映射后超过模型关节限位，请检查零偏、方向和倍率")
        return q

    def _feedback(self, link):
        return self._checked_motor_feedback(self._read_states(link))

    def _checked_motor_feedback(self, states):
        disabled = [f"J{i}" for i, state in enumerate(states, 1) if state.state != 1]
        if disabled:
            raise ValueError(f"请先在关节角度页使能所有轴。尚未使能：{'、'.join(disabled)}")
        position = np.array([state.position_deg for state in states])
        for index in range(JOINT_COUNT):
            if self.calibration.has_limits(index):
                self.calibration.check_motor(position[index], index)
        return position

    @staticmethod
    def _send(link, motor_deg):
        link.send_positions_deg(motor_deg)
        link.wait_for_ack(POSITION_ALL, REPLY_TIMEOUT)

    def _command(self):
        timestamp, q = self.latest
        if monotonic() - timestamp > MAX_AGE:
            raise TimeoutError("上位机指令更新超时")
        lower, upper = self.calibration.model_limits(self.limits)
        if not np.all(np.isfinite(q)) or np.any(q < lower - 1e-12) or np.any(q > upper + 1e-12):
            raise ValueError("PSO 目标超过模型与实机共同限位")
        return np.clip(q, lower, upper)

    def _run(self):
        port = self.calibration.port
        opened = False
        try:
            with DmMotorSerial(port) as link:
                opened = True
                self._monitor(link)
        except (ImportError, OSError, ValueError) as exc:
            phase = "串口已断开" if opened else "打开串口失败"
            self.status = f"{port} {phase}（{exc}）"
        finally:
            self.ready.clear()
            self.tracking.clear()
            self.teach_mode = False
            self.set_realtime(False)
            self.telemetry = None

    def _monitor(self, link):
        port = self.calibration.port
        self.status = f"{port} 已打开，等待 STM32 七轴反馈（0x81）"
        try:
            states = self._read_states(link, CONNECT_TIMEOUT)
        except TimeoutError as exc:
            raise TimeoutError("已打开 COM，但未收到 STM32 七轴反馈（0x81），请检查 USART1 端口和接线") from exc
        self.ready.set()
        self.status = f"{port} 已连接，收到七轴反馈"
        disconnected_msg = f"{port} 已断开"
        try:
            while not self.stop.is_set():
                try:
                    request = self.requests.get(timeout=PERIOD)
                except Empty:
                    request = self._take_live_position()
                if self.stop.is_set():
                    break
                if request is not None:
                    try:
                        if request[0] == "tracking":
                            if self.teach_mode:
                                self._joint_command(link, states, "teach", None, False)
                            self.mode = "tracking"
                            try:
                                self._stream(link, request[2])
                            finally:
                                self.tracking.clear()
                                self.mode = "joints"
                        else:
                            self._joint_command(link, states, *request)
                    except (CommandRejectedError, ValueError, TimeoutError) as exc:
                        self.status = f"{port} {exc}"
                if not self.stop.is_set():
                    states = self._read_states(link)
        finally:
            if self.auto_disable:
                try:
                    link.set_enabled(False, None)
                    link.wait_for_ack(DISABLE_ALL, ENABLE_ONE_TIMEOUT)
                    disconnected_msg = f"{port} 已断开（已自动失能）"
                except (OSError, TimeoutError):
                    disconnected_msg = f"{port} 已断开（未确认失能）"
        self.status = disconnected_msg

    def _joint_command(self, link, states, operation, joint, value):
        label = "全部电机" if joint is None else f"J{joint + 1}"
        if operation == "position":
            self.status = f"{label} 发送目标角，等待控制板应答"
            if states[joint].state != 1:
                raise ValueError(f"{label} 尚未使能")
            if not np.isfinite(states[joint].position_deg):
                raise ValueError(f"{label} 实际角度反馈无效")
            lower, upper = self.calibration.model_limits(self.limits)
            if not np.isfinite(value) or not lower[joint] - 1e-12 <= value <= upper[joint] + 1e-12:
                raise ValueError(f"{label} 目标超过模型与实机共同的标定行程")
            motor = self.calibration.to_motor(value, joint)
            if self.calibration.has_limits(joint):
                motor = np.clip(motor, self.calibration.min_deg[joint], self.calibration.max_deg[joint])
                angle = float(self.calibration.encode_motor(motor, joint))
            else:
                angle = float(np.float32(motor))
            link.send_joint_position_deg(joint, angle)
            link.wait_for_ack(POSITION_JOINT, REPLY_TIMEOUT)
            self.status = f"{label} 关节目标 {np.rad2deg(value):+.2f}°（电机 {angle:+.2f}°）已下发"
        elif operation in ("enable", "disable"):
            enabled = operation == "enable"
            action = "使能" if enabled else "失能"
            self.status = f"{label} {action}中，等待控制板应答"
            command = link.set_enabled(enabled, joint)
            timeout = ENABLE_ALL_TIMEOUT if command == ENABLE_ALL else ENABLE_ONE_TIMEOUT
            result = "控制板已应答"
            try:
                link.wait_for_ack(command, timeout)
            except CommandRejectedError as exc:
                result = str(exc)
            except TimeoutError as exc:
                raise TimeoutError(f"{label} {action}未确认（{exc}）") from exc
            feedback = self._read_states(link)
            axes = range(JOINT_COUNT) if joint is None else (joint,)
            pending = [f"J{i + 1} {STATE_LABELS.get(feedback[i].state, feedback[i].state)}"
                       for i in axes if feedback[i].state != int(enabled)]
            measured = f"未确认{action}：{'、'.join(pending)}" if pending else f"反馈已{action}"
            if not enabled and not pending:
                self.teach_mode = False
            self.status = f"{label} {result}，{measured}"
        elif operation == "teach":
            enabled = bool(value)
            if enabled:
                self.set_realtime(False)
                link.set_compliance(TEACH_KP, TEACH_KD, DEFAULT_MAX_VEL, None)
                link.wait_for_ack(SET_COMPLIANCE, REPLY_TIMEOUT)
                self.teach_mode = True
                self.status = "已开启牵引示教（Kp=0，可手动拖动各关节）"
            else:
                feedback = self._read_states(link)
                positions = [s.position_deg for s in feedback]
                if all(np.isfinite(positions)):
                    self._send(link, np.asarray(positions, dtype=np.float32))
                link.set_compliance(HOLD_KP, HOLD_KD, DEFAULT_MAX_VEL, None)
                link.wait_for_ack(SET_COMPLIANCE, REPLY_TIMEOUT)
                self.teach_mode = False
                self.status = "已退出牵引示教，恢复位置保持"
        else:
            raise ValueError("无法识别的关节指令")

    def _stream(self, link, initial_q):
        port = self.calibration.port
        if not self.tracking.is_set() or self.stop.is_set():
            return
        q_sent = self._model_pose(self._feedback(link))
        if np.max(np.abs(initial_q - q_sent)) > ALIGNMENT:
            raise ValueError(f"实机与仿真起始姿态相差超过 {ALIGNMENT:g} rad，请先用实机姿态同步仿真")
        self.status = f"{port} 正在输出实机点位"
        attempted = False
        resync = False
        status = "已停止"
        try:
            while self.tracking.is_set() and not self.stop.is_set():
                started = monotonic()
                q_actual = self._model_pose(self._feedback(link))
                if np.max(np.abs(q_actual - q_sent)) > FOLLOW_ERROR:
                    raise ValueError("实机与已发送指令的偏差超过 0.20 rad")
                target = self._command()
                q_sent += np.clip(target - q_sent, -MAX_SPEED * PERIOD, MAX_SPEED * PERIOD)
                motor_deg = self.calibration.to_motor(q_sent)
                encoded = np.asarray(motor_deg, dtype=np.float32)
                for index in range(JOINT_COUNT):
                    if self.calibration.has_limits(index):
                        clipped = np.clip(motor_deg[index], self.calibration.min_deg[index],
                                          self.calibration.max_deg[index])
                        encoded[index] = self.calibration.encode_motor(clipped, index)
                motor_deg = encoded
                if not self.tracking.is_set() or self.stop.is_set():
                    break
                attempted = True
                self._send(link, motor_deg)
                self.stop.wait(max(0., PERIOD - monotonic() + started))
        except (OSError, ValueError) as exc:
            resync = isinstance(exc, OSError) and not isinstance(exc, CommandRejectedError)
            status = f"已停止 ({exc})"
        finally:
            if attempted:
                try:
                    if resync:
                        link.handshake(REPLY_TIMEOUT)
                    self._send(link, self._feedback(link))
                    status += "，已下发当前位置保持"
                except (OSError, ValueError):
                    status += "，未确认实机保持"
            self.status = f"{port} {status}"
