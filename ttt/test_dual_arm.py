"""Regression coverage for moving target tracking and seven-axis serial guards."""

from collections import deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import mujoco as mj
import numpy as np

from .dm_motor_serial import (CommandRejectedError, DmMotorSerial, JointState, STATE_RECORD,
                              detect_control_port, encode_frame, list_serial_ports)
from .dual_arm_control import DualArmControl, MAX_SPEED, UPDATE_HZ
from .dual_arm_hardware import HardwareSession, MotorCalibration, MAX_SPEED as MOTOR_SPEED, PERIOD


class DualArmTests(unittest.TestCase):
    def test_sync_uses_calibrated_feedback_for_one_simulation_arm(self):
        sim = DualArmControl()
        arm = sim.arms["left"]
        right = sim.arms["right"]
        data = sim.data
        ones = np.ones(7)
        cal = MotorCalibration("COM11", np.arange(7), -ones, 2 * ones, None, None)
        session = HardwareSession(cal, arm.ik.q_min_rad, arm.ik.q_max_rad)
        q = np.linspace(-.30, .30, 7)
        states = tuple(JointState(0, angle, 0., 0., 25, 25) for angle in cal.to_motor(q))
        session.mode = "joints"
        session.ready.set()
        session.telemetry = monotonic() - 1, states
        with self.assertRaisesRegex(ValueError, "有效七轴反馈"):
            session.model_feedback_pose()
        session.telemetry = monotonic(), states
        data.qvel[arm.ik.dof_ids] = 1
        other_pose = data.qpos[right.ik.qpos_ids].copy()
        arm.sync_pose(data, session.model_feedback_pose())
        np.testing.assert_allclose(data.qpos[arm.ik.qpos_ids], q)
        np.testing.assert_allclose(data.ctrl[arm.ids], q)
        np.testing.assert_array_equal(data.qvel[arm.ik.dof_ids], 0.)
        np.testing.assert_array_equal(data.qpos[right.ik.qpos_ids], other_pose)
        np.testing.assert_allclose(data.site_xpos[arm.ik.ee_site_id], arm.ik.forward_kinematics(q))
        outside = JointState(0, 500., 0., 0., 25, 25)
        session.telemetry = monotonic(), (outside,) + states[1:]
        with self.assertRaisesRegex(ValueError, "模型关节限位"):
            session.model_feedback_pose()

    def test_moving_targets_and_independent_stop(self):
        rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, rng_state)
        np.random.seed(23)
        sim = DualArmControl()
        model, data = sim.model, sim.data
        starts = data.mocap_pos.copy()
        left, right = sim.arms.values()
        self.assertEqual((model.nu, model.nmocap), (16, 2))
        for arm in (left, right):
            arm.set_active(data, True)

        def advance():
            ctrl = data.ctrl.copy()
            sim.update()
            self.assertLessEqual(np.max(np.abs(data.ctrl - ctrl)), MAX_SPEED / UPDATE_HZ + 1e-12)
            mj.mj_step(model, data, nstep=round(1 / (UPDATE_HZ * model.opt.timestep)))
            mj.mj_forward(model, data)

        def error(arm):
            return np.linalg.norm(data.site_xpos[arm.ik.ee_site_id] - data.mocap_pos[arm.mocap])

        for k in range(1, 81):
            ratio = k / 80
            data.mocap_pos[left.mocap] = starts[left.mocap] + ratio * np.array([.08, -.05, .03])
            data.mocap_pos[right.mocap] = starts[right.mocap] + ratio * np.array([-.065, .075, .04])
            advance()
            if k in (30, 60, 80):
                self.assertLess(max(error(left), error(right)), .025)
        for _ in range(60):
            advance()
        self.assertLess(max(error(left), error(right)), .006)
        np.testing.assert_array_equal(data.ctrl[[7, 15]], 0)
        right.set_active(data, False)
        hold = data.ctrl[right.ids].copy()
        data.mocap_pos[right.mocap] += [.1, .1, .1]
        data.mocap_pos[left.mocap] += [.035, -.04, -.025]
        for _ in range(65):
            advance()
        np.testing.assert_array_equal(data.ctrl[right.ids], hold)
        self.assertLess(error(left), .006)
        self.assertGreater(error(right), .12)

    def test_tracking_solver_respects_calibrated_range_and_can_restore_model_limits(self):
        sim = DualArmControl()
        arm = sim.arms["left"]
        data = sim.data
        start = data.ctrl[arm.ids].copy()
        data.mocap_pos[arm.mocap] += [.025, -.009, .016]
        low, high = start - .01, start + .01
        arm.set_hardware_limits((low, high))
        arm.set_active(data, True)
        for _ in range(8):
            sim.update()
            self.assertTrue(np.all(data.ctrl[arm.ids] >= low))
            self.assertTrue(np.all(data.ctrl[arm.ids] <= high))
        arm.set_hardware_limits()
        np.testing.assert_array_equal(arm.ik.q_min_rad, arm.model_limits[0])
        np.testing.assert_array_equal(arm.ik.q_max_rad, arm.model_limits[1])


class HardwareTests(unittest.TestCase):
    def test_port_discovery_marks_supported_board_without_hiding_other_ports(self):
        board = SimpleNamespace(device="com11", description="USB CDC", vid=0x2E88, pid=0x4603)
        generic = SimpleNamespace(device="COM2", description="UART", vid=None, pid=None)
        with patch("serial.tools.list_ports.comports", return_value=[board, generic]):
            self.assertEqual(list_serial_ports(), {"COM11": ("USB CDC", True), "COM2": ("UART", False)})
            self.assertEqual(detect_control_port(), "COM11")

    def test_web_serial_frames_and_interleaved_replies(self):
        payload = b"".join(STATE_RECORD.pack(1, index + .25, -.5, .75, 30, 40) for index in range(7))
        telemetry = encode_frame(0x81, payload)
        bad_checksum = telemetry[:-1] + bytes((telemetry[-1] ^ 1,))
        replies = {
            0xF0: telemetry + bytes.fromhex("aa 55 f1 00 f1"),
            0x30: bytes.fromhex("00 aa 55 81 80") + bad_checksum + telemetry,
            0x10: encode_frame(0x82, b"\x14\x00") + telemetry + encode_frame(0x82, b"\x10\x01"),
            0x14: telemetry + encode_frame(0x82, b"\x14\x00"),
        }

        class FragmentedPort:
            def __init__(self):
                self.writes = []
                self.incoming = deque()
                self.closed = False

            @property
            def in_waiting(self):
                return len(self.incoming)

            def reset_input_buffer(self):
                self.incoming.clear()

            def write(self, frame):
                self.writes.append(frame)
                self.incoming.extend(replies.get(frame[2], b""))
                return len(frame)

            def read(self, size):
                return bytes(self.incoming.popleft() for _ in range(min(size, 3, self.in_waiting)))

            def close(self):
                self.closed = True

        port = FragmentedPort()
        with patch("serial.Serial", return_value=port) as serial_open, DmMotorSerial("COM11") as link:
            self.assertEqual(serial_open.call_args.kwargs, dict(
                port="COM11", baudrate=921600, bytesize=8, parity="N", stopbits=1,
                xonxoff=False, rtscts=False, dsrdtr=False, timeout=.05, write_timeout=.05,
            ))
            link.handshake()
            states = link.query_joint_states()
            self.assertEqual(states[6], JointState(1, 6.25, -.5, .75, 30, 40))
            link.send_joint_position_deg(1, 12.)
            with self.assertRaisesRegex(CommandRejectedError, "0x10.*1"):
                link.wait_for_ack(0x10)
            link.send_positions_deg([0.] * 7)
            link.wait_for_ack(0x14)
            with self.assertRaisesRegex(TimeoutError, "0x82.*0x10"):
                link.wait_for_ack(0x10, .01)
        self.assertTrue(port.closed)
        self.assertEqual(port.writes[:3], [bytes.fromhex(frame) for frame in (
            "aa 55 f0 00 f0", "aa 55 30 00 30", "aa 55 10 05 01 00 00 40 41 15",
        )])
        self.assertEqual(port.writes[3], bytes.fromhex("aa 55 14 1c") + bytes(28) + b"\x08")

    def test_identity_calibration_can_read_and_enable_before_limits_are_known(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"left": {"port": "COM3"}}), encoding="utf-8")
            calibration = MotorCalibration.load(path)["left"]
        np.testing.assert_allclose(calibration.to_motor(np.deg2rad(np.arange(7))), np.arange(7))
        session = HardwareSession(calibration, -np.ones(7), np.ones(7))
        session.mode = "joints"
        session.ready.set()
        session.telemetry = monotonic(), (JointState(1, 0., 0., 0., 20, 20),) * 7
        pose, bounds = session.tracking_setup()
        np.testing.assert_array_equal(pose, np.zeros(7))
        np.testing.assert_array_equal(bounds[0], -np.ones(7))
        np.testing.assert_array_equal(bounds[1], np.ones(7))
        fake = Mock()
        fake.set_enabled.return_value = 3
        fake.query_joint_states.return_value = (JointState(1, 0., 0., 0., 20, 20),) * 7
        session._joint_command(fake, (), "enable", None, None)
        fake.set_enabled.assert_called_once_with(True, None)
        fake.wait_for_ack.assert_called_once_with(3, 3.)
        self.assertIn("反馈已使能", session.status)
        fake.wait_for_ack.side_effect = CommandRejectedError("控制板拒绝")
        fake.query_joint_states.return_value = ((JointState(0, 0., 0., 0., 20, 20),)
                                                + (JointState(1, 0., 0., 0., 20, 20),) * 6)
        session._joint_command(fake, (), "enable", None, None)
        self.assertIn("控制板拒绝，未确认使能：J1 失能", session.status)
        fake.wait_for_ack.side_effect = None
        session._joint_command(fake, [JointState(1, 0., 0., 0., 20, 20)], "position", 0, np.deg2rad(15.))
        fake.send_joint_position_deg.assert_called_once_with(0, 15.)

    def test_joint_command_ids_and_target_limit(self):
        link = object.__new__(DmMotorSerial)
        link.send = Mock()
        link.set_enabled(True, 1)
        link.set_enabled(False, 1)
        link.set_enabled(True)
        link.set_enabled(False)
        self.assertEqual(link.send.call_args_list,
                         [call(1, b"\x01"), call(2, b"\x01"), call(3), call(4)])
        ones = np.ones(7)
        session = HardwareSession(MotorCalibration("COM2", np.zeros(7), ones, ones, -30*ones, 30*ones),
                                  -ones, ones)
        states = [JointState(1, 0., 0., 0., 20, 20)] * 7
        link.wait_for_ack = Mock()
        session._joint_command(link, states, "position", 1, np.deg2rad(12.))
        link.send.assert_called_with(0x10, b"\x01\x00\x00\x40\x41")
        with self.assertRaisesRegex(ValueError, "标定行程"):
            session._joint_command(link, states, "position", 1, np.deg2rad(31.))
        states[1] = JointState(1, float("nan"), 0., 0., 20, 20)
        with self.assertRaisesRegex(ValueError, "实际角度反馈无效"):
            session._joint_command(link, states, "position", 1, 12.)
        self.assertEqual(link.send.call_count, 5)

    def test_partial_calibration_persists_and_shared_zero_controls_single_axis(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "arm4_calibration.json"
            original = {"left": {"port": "COM11", "zero_deg": [15, 0, 0, 0, 0, 0, 0],
                                 "direction": [-1, 1, 1, 1, 1, 1, 1],
                                 "ratio": [2, 1, 1, 1, 1, 1, 1],
                                 "min_deg": [-20] + [None] * 6, "max_deg": [55] + [None] * 6},
                        "right": {"port": "COM12"}}
            path.write_text(json.dumps(original), encoding="utf-8")
            MotorCalibration.load(path)["left"].save(path, "left")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)
            calibration = MotorCalibration.load(path)["left"]
        ones = np.ones(7)
        session = HardwareSession(calibration, -ones, ones)
        feedback = (JointState(1, 15., 0., 0., 25, 25),) * 7
        session.mode = "joints"
        session.ready.set()
        session.telemetry = monotonic(), feedback
        self.assertEqual(session.model_feedback_pose()[0], 0.)
        link = Mock()
        session._joint_command(link, feedback, "position", 0, np.deg2rad(2.))
        link.send_joint_position_deg.assert_called_once_with(0, 11.)
        session._joint_command(link, feedback, "position", 1, np.deg2rad(5.))
        link.send_joint_position_deg.assert_called_with(1, 5.)
        pose, bounds = session.tracking_setup()
        self.assertEqual(pose[0], 0.)
        self.assertAlmostEqual(bounds[0][0], np.deg2rad(-20))
        self.assertAlmostEqual(bounds[1][1], 1.)
        lower, upper = calibration.model_limits((-ones, ones))
        self.assertAlmostEqual(lower[0], np.deg2rad(-20))
        self.assertAlmostEqual(upper[0], np.deg2rad(17.5))

    def test_calibrated_stream_and_hold(self):
        zeros, ones = np.zeros(7), np.ones(7)
        cal = MotorCalibration("COM5", np.arange(7.), np.array([1, -1, 1, -1, 1, -1, 1]),
                               2 * ones, -120 * ones, 120 * ones)
        feedback = cal.to_motor(zeros)
        positions = []
        session = HardwareSession(cal, -ones, ones)
        stop = Event()
        session.stop = stop

        class Link:
            def handshake(self, timeout):
                pass

            def query_joint_states(self, timeout):
                return tuple(JointState(1, angle, 0., 0., 25, 25) for angle in feedback)

            def send_positions_deg(self, angles):
                positions.append(angles.copy())
                stop.set()

            def wait_for_ack(self, command, timeout):
                if command != 0x14:
                    raise AssertionError("expected batch position ACK")

        initial = .01 * ones
        session.publish(.15 * ones)
        session.tracking.set()
        session._stream(Link(), initial)
        np.testing.assert_allclose(cal.to_model(positions[0].astype(float)), MOTOR_SPEED * PERIOD, atol=1e-8)
        np.testing.assert_allclose(positions[1], feedback)
        self.assertEqual(len(positions), 2)
        self.assertIn("已下发当前位置保持", session.status)
        positions.clear()
        stop.clear()
        session.publish(.2 * ones)
        with self.assertRaisesRegex(ValueError, "0.12 rad"):
            session._stream(Link(), .2 * ones)
        self.assertFalse(positions)

    def test_lost_position_ack_requires_handshake_before_hold(self):
        zeros, ones = np.zeros(7), np.ones(7)
        cal = MotorCalibration("COM5", zeros, ones, ones, -120 * ones, 120 * ones)
        session = HardwareSession(cal, -ones, ones)
        session.publish(.09 * ones)
        session.tracking.set()
        link = Mock()
        link.query_joint_states.return_value = (JointState(1, 0., 0., 0., 25, 25),) * 7
        link.wait_for_ack.side_effect = [TimeoutError("lost ACK"), None]

        session._stream(link, .09 * ones)

        self.assertEqual([operation[0] for operation in link.method_calls], [
            "query_joint_states", "query_joint_states", "send_positions_deg", "wait_for_ack",
            "handshake", "query_joint_states", "send_positions_deg", "wait_for_ack",
        ])
        np.testing.assert_array_equal(link.send_positions_deg.call_args.args[0], zeros)
        self.assertIn("lost ACK", session.status)
        self.assertIn("已下发当前位置保持", session.status)

    def test_first_state_gates_commands_and_live_targets_coalesce(self):
        ones = np.ones(7)
        cal = MotorCalibration("COM2", np.zeros(7), ones, ones, -30 * ones, 30 * ones)
        session = HardwareSession(cal, -ones, ones)
        first_query = Event()
        release_feedback = Event()
        motor_enabled = Event()
        release_ack = Event()
        feedback = [JointState(0, 0., 0., 0., 20, 20)] * 7
        link = Mock()
        link.__enter__ = Mock(return_value=link)
        link.__exit__ = Mock(return_value=False)

        def query(timeout):
            if not first_query.is_set():
                first_query.set()
                if not release_feedback.wait(2.):
                    raise TimeoutError("test feedback was not released")
            return tuple(feedback)

        def enable(enabled, joint):
            if joint is None:
                for i in range(7):
                    feedback[i] = JointState(int(enabled), 0., 0., 0., 20, 20)
                return 4
            feedback[joint] = JointState(int(enabled), 0., 0., 0., 20, 20)
            motor_enabled.set()
            return 1

        link.query_joint_states.side_effect = query
        link.set_enabled.side_effect = enable
        link.wait_for_ack.side_effect = lambda *_: release_ack.wait(2.)
        with patch("ttt.dual_arm_hardware.DmMotorSerial", return_value=link):
            session.connect()
            try:
                self.assertTrue(first_query.wait(2.))
                with self.assertRaisesRegex(RuntimeError, "等待七轴反馈"):
                    session.request("enable", 0)
                release_feedback.set()
                self.assertTrue(session.ready.wait(2.))
                session.request("enable", 0)
                self.assertTrue(motor_enabled.wait(2.))
                session.set_realtime(True)
                session.request_live_position(0, 1.)
                session.request_live_position(0, 2.)
                self.assertEqual(session._take_live_position(), ("position", 0, 2.))
                session.request_live_position(0, 3.)
                session.set_realtime(False)
                self.assertIsNone(session._take_live_position())
            finally:
                release_feedback.set()
                release_ack.set()
                session.cancel()
                session.thread.join(2.)
        link.handshake.assert_not_called()
        self.assertFalse(session.joint_connected)
        self.assertIn("已自动失能", session.status)

    def test_teach_mode_clamped_mirror_and_disconnect_disable(self):
        ones = np.ones(7)
        cal = MotorCalibration("COM2", np.zeros(7), ones, ones, -30 * ones, 30 * ones)
        session = HardwareSession(cal, -.5 * ones, .5 * ones)
        feedback = (JointState(1, 45., 0., 0., 25, 25),) + (JointState(1, 0., 0., 0., 25, 25),) * 6
        session.mode = "joints"
        session.ready.set()
        session.telemetry = monotonic(), feedback
        with self.assertRaisesRegex(ValueError, "模型关节限位"):
            session.model_feedback_pose()
        q_clamped, was_clamped = session.model_feedback_pose_clamped()
        self.assertTrue(was_clamped)
        self.assertAlmostEqual(q_clamped[0], .5)

        link = Mock()
        link.set_compliance.return_value = 0x15
        link.query_joint_states.return_value = feedback
        session._joint_command(link, feedback, "teach", None, True)
        self.assertTrue(session.teach_mode)
        link.set_compliance.assert_called_with(0., .35, 1.5, None)
        session._joint_command(link, feedback, "teach", None, False)
        self.assertFalse(session.teach_mode)
        link.send_positions_deg.assert_called_once()
        link.set_compliance.assert_called_with(3., .35, 1.5, None)


if __name__ == "__main__":
    unittest.main()
