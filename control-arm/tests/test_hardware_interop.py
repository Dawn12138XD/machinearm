"""Exercise the stock host stack over an injected bidirectional byte stream."""
from contextlib import redirect_stdout
from functools import reduce
import io
from operator import xor
from pathlib import Path
from struct import pack, unpack
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from control_arm.backend.dm_motor_serial.__main__ import main as probe
from control_arm.hardware import SerialArm
from control_arm.records import Archive
from control_arm.runtime import Runtime
from test_control_arm import wait_for


class SimulatedPort:
    """Board-side canned transport. Motor response is a software fixture."""

    def __init__(self, identity):
        self.identity = identity
        self.serial_options = None
        self.timeout = .05
        self.rx = bytearray()
        self.sent = []
        self.position = [0.] * 7
        self.enabled = [0] * 7
        self.ages_ms = [3]*7
        self.reply_uid = True
        self.flash = pack("<B7b7f14h", 1, -1, *([1]*6), *([0.]*7), *([-600]*7), *([600]*7))
        self.inject_noise = False
        self.reject = None
        self.closed = False

    @staticmethod
    def frame(command, payload):
        body = bytes([command, len(payload)]) + payload
        return b"\xaa\x55" + body + bytes([reduce(xor, body)])

    def feedback(self, positions=None):
        return b"".join(pack("<BfffBB", enabled, position, .0, .25, 29, 31)
                        for enabled, position in zip(self.enabled, positions or self.position, strict=True))

    def write(self, data):
        assert data[:2] == b"\xaa\x55" and len(data) == data[3]+5 and reduce(xor, data[2:]) == 0
        command, payload = data[2], data[4:-1]
        self.sent.append((command, payload))
        if command == 0x30:
            self.rx.extend(self.frame(0x81, self.feedback()))
        elif command == 0xF0:
            self.rx.extend(self.frame(0xF1, b""))
        elif command == 0x32:
            if self.reply_uid:
                tail = pack("<7HI", *self.ages_ms, self.identity)
                if self.inject_noise:
                    damaged = self.frame(0x84, payload + self.feedback([98.]*7) + tail)
                    self.rx.extend(b"\x00\xaa" + damaged[:-1] + bytes([damaged[-1] ^ 1]))
                    wrong_nonce = bytes([payload[0] ^ 1]) + payload[1:]
                    self.rx.extend(self.frame(0x84, wrong_nonce + self.feedback([99.]*7) + tail))
                    self.rx.extend(self.frame(0x83, self.flash))
                self.rx.extend(self.frame(0x84, payload + self.feedback() + tail))
            else:
                self.rx.extend(self.frame(0x81, self.feedback()))
        elif command == 0x19:
            assert payload == b"\x03"
            self.rx.extend(self.frame(0x83, self.flash))
            self.rx.extend(self.frame(0x82, b"\x19\x00"))
        elif command in (0x02, 0x2A, 0x2B, 0x2C):
            result = 4 if command == self.reject else 0
            if not result:
                if command in (0x02, 0x2B):
                    self.enabled[payload[0]] = int(command == 0x2B)
                if command == 0x2A:
                    angles = unpack("<7f", payload[1:])
                    for slot, value in enumerate(angles):
                        if payload[0] & 1 << slot:
                            self.position[slot] = value
            self.rx.extend(self.frame(0x82, bytes([command, result])))
        return len(data)

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, count):
        count = min(count, 7)
        data = bytes(self.rx[:count])
        del self.rx[:count]
        return data

    def reset_input_buffer(self):
        self.rx.clear()

    def close(self):
        self.closed = True


class TestHardwareInterop(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Archive(Path(directory.name))
        self.ports = {"COM801": SimulatedPort(42), "COM802": SimulatedPort(91)}
        serial = patch("serial.Serial", side_effect=self.open_port)
        serial.start()
        self.addCleanup(serial.stop)

    def open_port(self, **options):
        board = self.ports[options["port"]]
        board.serial_options = options
        return board

    def test_read_only_cli_queries_and_pings_through_framed_transport(self):
        board = self.ports["COM801"]
        board.position[2] = -12.25
        board.reply_uid = False
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(probe(["COM801"]), 0)
        self.assertEqual(board.serial_options["baudrate"], 921600)
        self.assertEqual([command for command, _ in board.sent], [0xF0, 0x32, 0x30])
        self.assertTrue(board.closed)
        self.assertIn("PONG", output.getvalue())
        self.assertIn("J3 失能 | 实际角 -12.25 °", output.getvalue())

    def test_host_position_ack_feedback_hold_and_disable_roundtrip(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("arm4", "hardware")
        board = self.ports["COM801"]
        board.position[0], board.inject_noise = 12., True
        runtime.connect("arm", "COM801")
        arm = runtime.arms["arm"]
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        self.assertEqual(arm.serial.feedback.states[0].position_deg, 12.)
        device = runtime.register_device("arm", "loopback")
        runtime.begin_calibration("arm")
        runtime.adjust_preview("arm", [5., 0., 0., 0., 0., 0., 0.])
        runtime.capture_mapping("arm")
        calibration = runtime.save_calibration("arm", [-1, 1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1, 1],
                                               [-60]*7, [60]*7, [2]*7)
        runtime.tick()
        runtime.enable("arm", True, 0)
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].state == 1))
        runtime.tick()
        runtime.set_joint("arm", 0, 5.)

        def near_target():
            runtime.tick()
            return abs(board.position[0] - 2.) < .02 and abs(np.rad2deg(runtime.actual(arm)[0][0])-10.) < .02

        self.assertTrue(wait_for(near_target, timeout=4.))
        position_frames = [payload for command, payload in board.sent if command == 0x2A]
        self.assertTrue(position_frames)
        self.assertTrue(all(payload[0] == 1 and unpack("<7f", payload[1:])[1:] == (0.,)*6
                            for payload in position_frames))
        row = runtime.record(arm.stamp)[0]
        self.assertAlmostEqual(np.rad2deg(row["actual_rad"]), 10., delta=.02)
        self.assertEqual((row["torque_nm"], row["mos_c"], row["coil_c"]), (.25, 29, 31))
        runtime.stop("arm")
        self.assertTrue(wait_for(lambda: any(command == 0x2C for command, _ in board.sent)))
        runtime.enable("arm", False, 0)
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].state == 0))
        runtime.disconnect("arm", wait=True)
        self.assertTrue(board.closed)
        changed_port = self.ports["COM803"] = SimulatedPort(42)
        changed_port.position[:] = board.position
        runtime.connect("arm", "COM803", device)
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        runtime.load_calibration("arm", calibration)
        with self.assertRaisesRegex(ValueError, "确认实机标定"):
            runtime.enable("arm", True, 0)
        runtime.confirm_hardware("arm")
        self.assertTrue(arm.confirmed)
        self.assertTrue(all(command == 0x32 or (command, payload) == (0x19, b"\x03")
                            for command, payload in changed_port.sent))

    def test_board_calibration_and_pso_share_guarded_motor_degrees(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("arm4", "hardware")
        group = "arm"
        arm = runtime.arms[group]
        board = self.ports["COM801"]
        runtime.connect(group, "COM801")
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        runtime.register_device(group, "reference-h7")
        ref = runtime.import_board_calibration(group, 2.)
        self.assertFalse(arm.confirmed)
        self.assertEqual(arm.calibration.ref, ref)
        np.testing.assert_allclose(np.rad2deg(arm.calibration.q0), [-69., -88., 0., 0., 0., 0., 0.])
        self.assertEqual(arm.calibration.direction, (-1, 1, 1, 1, 1, 1, 1))
        self.assertEqual(arm.calibration.motor_min, (-60.,)*7)
        self.assertTrue(all(cmd in (0x32, 0x19) for cmd, _ in board.sent))

        runtime.confirm_hardware(group)
        runtime.tick()
        for axis in range(1, 7):
            runtime.fix(group, axis, True)
        runtime.enable(group, True, 0)
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].state == 1))
        runtime.tick()
        q, _ = runtime.actual(arm)
        goal = q.copy()
        goal[0] += np.deg2rad(3.)
        runtime.collision_data.qpos[:] = runtime.data.qpos
        runtime.collision_data.qpos[arm.axes[0].qpos] = goal[0]
        mj.mj_forward(runtime.scene.model, runtime.collision_data)
        point = runtime.scene.pose(runtime.collision_data, arm.tcp)[:3, 3]
        runtime.set_target(group, point)
        runtime.start_space(group)

        def moved():
            runtime.tick()
            return board.position[0] < -.25 and runtime.actual(arm)[0][0] > q[0]

        self.assertTrue(wait_for(moved, timeout=4.), arm.status)
        positions = [payload for cmd, payload in board.sent if cmd == 0x2A]
        self.assertTrue(positions and all(payload[0] == 1 for payload in positions))
        self.assertAlmostEqual(np.rad2deg(runtime.actual(arm)[0][0]),
                               -69. - arm.raw[0].position_deg, places=5)
        runtime.stop(group)
        runtime.enable(group, False, 0)
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].state == 0))

    def test_board_calibration_requires_valid_flash_and_compatible_scene(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("arm4", "hardware")
        board = self.ports["COM801"]
        board.flash = bytes([0]) + board.flash[1:]
        runtime.connect("arm", "COM801")
        self.assertTrue(wait_for(lambda: runtime._board(runtime.arms["arm"]) == "0000002A"))
        runtime.register_device("arm", "unconfigured-h7")
        with self.assertRaisesRegex(ValueError, "缺少身份匹配"):
            runtime.import_board_calibration("arm", 2.)
        self.assertEqual(self.archive.list("calibrations"), [])
        runtime.switch("dual", "hardware")
        with self.assertRaisesRegex(ValueError, "内置 arm4"):
            runtime.import_board_calibration("left", 2.)

    def test_link_drops_wrong_identity_and_rejects_nonzero_board_ack(self):
        other = SerialArm("COM802", "0000002A")
        self.addCleanup(other.close, wait=True)
        blocked = self.ports["COM802"]
        self.assertTrue(wait_for(lambda: "身份" in other.status))
        other.command({0: 5.})
        other.close(wait=True)
        self.assertFalse(any(command == 0x2A for command, _ in blocked.sent))

        port = self.ports["COM801"]
        port.enabled[0], port.reject = 1, 0x2A
        link = SerialArm("COM801", "0000002A")
        self.addCleanup(link.close, wait=True)
        self.assertTrue(wait_for(lambda: link.feedback is not None))
        link.command({0: 6.})
        self.assertTrue(wait_for(lambda: "结果码 4" in link.status and not link.live))
        self.assertEqual(port.position[0], 0.)
        self.assertTrue(port.closed)

    def test_dual_links_bind_separate_board_identities_and_reject_duplicates(self):
        runtime = Runtime("dual", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("dual", "hardware")
        runtime.connect("left", "COM801")
        with self.assertRaisesRegex(ValueError, "不得共用"):
            runtime.connect("right", "COM801")
        runtime.connect("right", "COM802")
        self.assertTrue(wait_for(lambda: all(runtime._board(arm) for arm in runtime.arms.values())))
        left = runtime.register_device("left", "left-loopback")
        right = runtime.register_device("right", "right-loopback")
        left_fields, _ = self.archive.load("devices", left)
        right_fields, _ = self.archive.load("devices", right)
        self.assertEqual((left_fields["identity"], right_fields["identity"]), ("0000002A", "0000005B"))
        self.ports["COM802"].identity = 42
        self.assertTrue(wait_for(lambda: runtime._board(runtime.arms["right"]) == "0000002A"))
        with self.assertRaisesRegex(ValueError, "同一板卡身份"):
            runtime.register_device("right", "duplicate")

    def test_legacy_state_without_timed_reply_is_readable_but_cannot_move(self):
        board = self.ports["COM801"]
        board.reply_uid = False
        board.enabled[0], board.position[0] = 1, 14.5
        link = SerialArm("COM801", "0000002A")
        self.addCleanup(link.close, wait=True)
        self.assertTrue(wait_for(lambda: link.feedback is not None))
        self.assertEqual(link.feedback.states[0].position_deg, 14.5)
        self.assertIsNone(link.feedback.identity)
        self.assertIsNone(link.feedback.ages)
        link.command({0: 6.})
        self.assertTrue(wait_for(lambda: "运动锁定" in link.status))
        self.assertTrue(wait_for(lambda: sum(command == 0x32 for command, _ in board.sent) >= 3))
        self.assertFalse(any(command in (0x2A, 0x2B, 0x2C, 0x2D) for command, _ in board.sent))
