"""Exercise the stock host stack over an injected bidirectional byte stream."""
from contextlib import redirect_stdout
from functools import reduce
import io
from operator import xor
from pathlib import Path
from struct import pack, unpack
import tempfile
from time import monotonic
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
        self.reply_feedback = True
        self.flash = pack("<B7b7f14h", 1, -1, *([1]*6), *([0.]*7), *([-600]*7), *([600]*7))
        self.inject_noise = False
        self.reject = None
        self.ignore_flash_write = False
        self.drop_flash_ack = False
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
        if command == 0x30 and self.reply_feedback:
            self.rx.extend(self.frame(0x81, self.feedback()))
        elif command == 0xF0:
            self.rx.extend(self.frame(0xF1, b""))
        elif command == 0x32:
            if self.reply_uid and self.reply_feedback:
                tail = pack("<7HI", *self.ages_ms, self.identity)
                if self.inject_noise:
                    damaged = self.frame(0x84, payload + self.feedback([98.]*7) + tail)
                    self.rx.extend(b"\x00\xaa" + damaged[:-1] + bytes([damaged[-1] ^ 1]))
                    wrong_nonce = bytes([payload[0] ^ 1]) + payload[1:]
                    self.rx.extend(self.frame(0x84, wrong_nonce + self.feedback([99.]*7) + tail))
                    self.rx.extend(self.frame(0x83, self.flash))
                self.rx.extend(self.frame(0x84, payload + self.feedback() + tail))
        elif command in (0x18, 0x19):
            self.flash_command(command, payload)
        elif command in (0x02, 0x2A, 0x2B, 0x2C, 0x2D):
            result = 4 if command == self.reject else 0
            if not result:
                if command in (0x02, 0x2B):
                    self.enabled[payload[0]] = int(command == 0x2B)
                if command == 0x2A:
                    angles = unpack("<7f", payload[1:])
                    for slot, value in enumerate(angles):
                        if payload[0] & 1 << slot:
                            self.position[slot] = value
                if command == 0x2D:
                    self.position[payload[0]] = 0.
            self.rx.extend(self.frame(0x82, bytes([command, result])))
        return len(data)

    def flash_command(self, command, payload):
        if command == 0x19 and payload == b"\x03":
            self.rx.extend(self.frame(0x83, self.flash))
            self.rx.extend(self.frame(0x82, b"\x19\x00"))
            return
        result = 1 if command == self.reject else 0
        if not result and not self.ignore_flash_write:
            calibrated, *fields = unpack("<B7b7f14h", self.flash)
            if command == 0x18:
                interleaved = unpack("<14h", payload)
                fields[14:] = (*interleaved[::2], *interleaved[1::2])
            elif payload == b"\x01":
                calibrated, fields[7:14] = 1, self.position
            else:
                assert payload[0] == 2 and len(payload) == 36
                calibrated, fields[:14] = 1, unpack("<7b7f", payload[1:])
            self.flash = pack("<B7b7f14h", calibrated, *fields)
        if command == 0x19:
            self.rx.extend(self.frame(0x83, self.flash))
        if not self.drop_flash_ack:
            self.rx.extend(self.frame(0x82, bytes([command, result])))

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

    def registered_runtime(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("arm4", "hardware")
        runtime.connect("arm", "COM801")
        arm = runtime.arms["arm"]
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        runtime.register_device("arm", "board-flash")
        self.assertIsNotNone(runtime._board_report(arm))
        return runtime, arm, self.ports["COM801"]

    def finish_flash(self, runtime, arm):
        def completed():
            runtime.tick()
            return arm.flash_job is None
        self.assertTrue(wait_for(completed))

    def test_motor_h7_flash_roundtrip_drives_existing_control_arm_limits(self):
        runtime, arm, board = self.registered_runtime()
        board.position[0] = 5.
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].position_deg == 5.))
        runtime.capture_board_hanging("arm")
        self.finish_flash(runtime, arm)
        self.assertEqual(runtime._board_report(arm).zero_deg[0], 5.)
        runtime.tick()
        np.testing.assert_allclose(np.rad2deg(runtime.snapshot().qpos[:7]), [-69., -88., 0., 0., 0., 0., 0.])
        self.assertIsNone(arm.calibration)
        ref = runtime.import_board_calibration("arm", 2.)
        self.assertEqual(arm.calibration.m0[0], 5.)
        runtime.confirm_hardware("arm")

        limits = [(-60., 60.)]*7
        limits[0] = (-10.2, 12.3)
        runtime.save_board_limits("arm", limits)
        self.finish_flash(runtime, arm)
        self.assertIn("已收到板卡回读", arm.status)
        self.assertFalse(arm.confirmed)
        self.assertEqual(arm.calibration.ref, ref)
        effective = runtime._board_report(arm)
        self.assertEqual((effective.min_deg[0], effective.max_deg[0]), limits[0])
        self.assertEqual(effective.min_deg[1:], (-60.,)*6)
        # J1's negative direction reverses the mapped limits. Both use the new board bounds.
        lower, upper, *_ = runtime.limits(arm)
        np.testing.assert_allclose(np.rad2deg([lower[0], upper[0]]), [-74.3, -55.8])
        with self.assertRaisesRegex(ValueError, "发送层位置越限"):
            arm.calibration.encode(np.deg2rad(-75), arm.axes[0], effective)
        limits[0] = (-75., 20.)
        runtime.save_board_limits("arm", limits)
        self.finish_flash(runtime, arm)
        self.assertGreater(np.rad2deg(runtime.limits(arm)[1][0]), 0.)

        runtime.flip_board_polarity("arm", 0)
        self.finish_flash(runtime, arm)
        self.assertEqual(runtime._board_report(arm).direction[0], 1)
        self.assertIsNone(arm.calibration)
        self.assertTrue(runtime.snapshot().arms["arm"].flash_pose)
        board.position[0] = 11.
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].position_deg == 11.))
        runtime.tick()
        self.assertAlmostEqual(np.rad2deg(runtime.snapshot().qpos[0]), -63.)
        with self.assertRaisesRegex(ValueError, "重新导入"):
            runtime.load_calibration("arm", ref)
        commands = [(command, payload) for command, payload in board.sent if command in (0x18, 0x19)]
        self.assertEqual([command for command, _ in commands],
                         [0x19, 0x19, 0x19, 0x18, 0x19, 0x18, 0x19, 0x19, 0x19])
        self.assertEqual(commands[1], (0x19, b"\x01"))
        self.assertEqual(unpack("<14h", commands[3][1]), (-102, 123, *([-600, 600]*6)))
        self.assertEqual(commands[7], (0x19, b"\x02" + pack("<7b7f", *([1]*7), 5., *([0.]*6))))
        self.assertFalse(any(command in (0x2A, 0x2B, 0x2D) for command, _ in board.sent))

    def test_flash_rejection_readback_mismatch_disconnect_and_retry(self):
        runtime, arm, board = self.registered_runtime()
        archived = runtime.import_board_calibration("arm", 2.)
        limits = [(-45., 50.)]*7
        with self.assertRaisesRegex(ValueError, "跨度"):
            runtime.save_board_limits("arm", [(-2.5, 2.5)]*7)
        board.enabled[1] = 1
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[1].state == 1))
        with self.assertRaisesRegex(ValueError, "失能"):
            runtime.save_board_limits("arm", limits)
        board.enabled[1] = 0
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[1].state == 0))
        board.ages_ms[0] = 500
        self.assertTrue(wait_for(lambda: arm.serial.feedback.ages[0] == .5))
        with self.assertRaisesRegex(ValueError, "新鲜"):
            runtime.save_board_limits("arm", limits)
        board.ages_ms[0] = 3
        self.assertTrue(wait_for(lambda: arm.serial.feedback.ages[0] == .003))
        self.assertFalse(any(command == 0x18 for command, _ in board.sent))

        # A board-side rejection and an ACK with wrong readback both leave control locked.
        for reject, ignore, message in ((0x18, False, "拒绝"), (None, True, "回读与写入内容不符")):
            board.reject, board.ignore_flash_write = reject, ignore
            runtime.save_board_limits("arm", limits)
            self.finish_flash(runtime, arm)
            self.assertIn(message, arm.status)
            self.assertIsNone(runtime._board_report(arm))
            with self.assertRaisesRegex(ValueError, "重新读取"):
                runtime.confirm_hardware("arm")
            self.assertEqual(self.archive.list("calibrations"), [archived])
            runtime.refresh_board_calibration("arm")
            self.finish_flash(runtime, arm)
            self.assertIsNotNone(runtime._board_report(arm))
            with self.assertRaisesRegex(ValueError, "重试写入"):
                runtime.confirm_hardware("arm")

        board.ignore_flash_write = False
        board.drop_flash_ack = True
        with patch("control_arm.hardware.FLASH_ACK_WAIT", .08):
            runtime.save_board_limits("arm", limits)
            self.finish_flash(runtime, arm)
        self.assertIn("应答", arm.status)
        self.assertEqual(sum(command == 0x18 for command, _ in board.sent), 3)
        board.drop_flash_ack = False
        runtime.refresh_board_calibration("arm")
        self.finish_flash(runtime, arm)
        self.assertEqual(runtime._board_report(arm).max_deg, (50.,)*7)
        device = arm.device
        runtime.save_board_limits("arm", limits)
        self.finish_flash(runtime, arm)
        runtime.disconnect("arm", wait=True)
        self.assertIsNone(runtime._board_report(arm))
        runtime.connect("arm", "COM801", device)
        self.assertTrue(wait_for(lambda: runtime._board_report(arm) is not None))
        self.assertEqual(runtime._board_report(arm).max_deg, (50.,)*7)
        runtime.load_calibration("arm", archived)
        self.assertFalse(arm.confirmed)

    def test_motor_zero_requires_new_hanging_flash_reference_before_import(self):
        runtime, arm, board = self.registered_runtime()
        ref = runtime.import_board_calibration("arm", 2.)
        runtime.hardware_zero("arm", 0)
        self.assertTrue(wait_for(lambda: (0x2D, b"\x00") in board.sent))
        self.assertTrue(wait_for(lambda: arm.serial.feedback.valid_group(monotonic())))
        runtime.tick()
        self.assertFalse(runtime.snapshot().arms["arm"].flash_pose)
        with self.assertRaisesRegex(ValueError, "重新采集"):
            runtime.import_board_calibration("arm", 2.)
        runtime.capture_board_hanging("arm")
        self.finish_flash(runtime, arm)
        new = runtime.import_board_calibration("arm", 2.)
        self.assertNotEqual(new, ref)
        self.assertEqual(arm.calibration.zero_epoch, runtime._zero_epoch(arm))

    def test_arm4_original_firmware_applies_hanging_mount_and_live_motor_mapping(self):
        board = self.ports["COM801"]
        board.reply_uid = False
        board.flash = pack("<B7b7f14h", 1, -1, 1, -1, 1, -1, 1, -1,
                           5., -3., 10., 0., 0., 1., -2., *([-120]*7), *([120]*7))
        board.position = [5., -3., 10., 0., 0., 1., -2.]
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        simulation_mount = runtime.scene.model.body("base_link").quat.copy()
        runtime.switch("arm4", "hardware")
        runtime.connect("arm", "COM801")
        arm = runtime.arms["arm"]
        self.assertTrue(wait_for(lambda: runtime._board_report(arm) is not None))
        runtime.tick()
        view = runtime.snapshot()
        np.testing.assert_allclose(np.rad2deg(view.qpos[:7]), [-69., -88., 0., 0., 0., 0., 0.])
        # Web panel arm4 URDF J7 origin in Z-up world, at the hanging zero.
        np.testing.assert_allclose(view.arms["arm"].tcp, [.133776, -.035048, .159607], atol=2e-6)
        self.assertIn("0x81 只读", view.arms["arm"].pose_status)
        self.assertIsNone(view.frames)
        self.assertFalse(arm.complete_feedback)
        self.assertEqual(self.archive.list("calibrations"), [])
        with self.assertRaisesRegex(ValueError, "达妙网页"):
            runtime.enable("arm", True, 0)
        with self.assertRaisesRegex(ValueError, "登记"):
            runtime.capture_board_hanging("arm")

        board.position = [8., 9., 14., -6., 5., 8., 1.]
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[1].position_deg == 9.))
        runtime.tick()
        moved = runtime.snapshot().qpos.copy()
        np.testing.assert_allclose(np.rad2deg(moved[:7]), [-72., -76., -4., -6., -5., 7., -3.])
        np.testing.assert_allclose(runtime.tcp(arm)[:3, 3], [.227751, -.036624, .167323], atol=2e-6)
        board.enabled[1], board.position[1] = 0x0F, 0.
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[1].state == 0x0F))
        runtime.tick()
        self.assertIn("部分同步 6/7", runtime.snapshot().arms["arm"].pose_status)
        self.assertIsNone(runtime.tcp(arm))
        self.assertEqual(runtime.data.qpos[1], moved[1])
        board.reply_feedback = False
        runtime.tick(now=arm.serial.feedback.at + .21)
        self.assertIn("反馈过期", runtime.snapshot().arms["arm"].pose_status)
        np.testing.assert_array_equal(runtime.data.qpos, moved)
        self.assertTrue(all(cmd in (0x30, 0x32, 0x19) for cmd, _ in board.sent))

        runtime.disconnect("arm", wait=True)
        self.assertIsNone(runtime._board_report(arm))
        fresh = self.ports["COM801"] = SimulatedPort(59)
        fresh.reply_uid = False
        fresh.flash = pack("<B7b7f14h", 0, *([1]*7), *([0.]*7), *([-600]*7), *([600]*7))
        runtime.connect("arm", "COM801")
        self.assertTrue(wait_for(lambda: runtime._board_report(arm) is not None))
        runtime.tick()
        self.assertFalse(runtime.snapshot().arms["arm"].flash_pose)
        self.assertIsNone(runtime.tcp(arm))
        np.testing.assert_array_equal(runtime.data.qpos, runtime.scene.default_q)
        runtime.switch("arm4", "simulation")
        np.testing.assert_array_equal(runtime.scene.model.body("base_link").quat, simulation_mount)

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
        runtime.capture_calibration_zero("arm", [5., 0., 0., 0., 0., 0., 0.])
        zero = tuple(board.position)
        for slot, slope in enumerate((-2., 1., 1., 1., 1., 1., 1.)):
            for joint_deg in (4., -3.):
                board.position[slot] = zero[slot] + joint_deg * slope
                self.assertTrue(wait_for(lambda: arm.serial.feedback.states[slot].position_deg == board.position[slot]))
                runtime.capture_calibration_direction("arm", slot, joint_deg)
            board.position[slot] = zero[slot]
            self.assertTrue(wait_for(lambda: arm.serial.feedback.states[slot].position_deg == zero[slot]))
        calibration = runtime.save_calibration("arm", [-60]*7, [60]*7, [2]*7)
        self.assertTrue(all(cmd in (0x32, 0x19) for cmd, _ in board.sent))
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

    def test_manual_calibration_discards_draft_on_disconnect_and_requires_disabled_axes(self):
        runtime = Runtime("dual", self.archive)
        self.addCleanup(runtime.close)
        runtime.switch("dual", "hardware")
        arm = runtime.arms["left"]
        board = self.ports["COM801"]
        board.enabled[2] = 1
        runtime.connect("left", "COM801")
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        device = runtime.register_device("left", "left-calibration")
        with self.assertRaisesRegex(ValueError, "静止并失能"):
            runtime.begin_calibration("left")
        board.enabled[2] = 0
        self.assertTrue(wait_for(lambda: arm.serial.feedback.states[2].state == 0))
        runtime.begin_calibration("left")
        runtime.capture_calibration_zero("left", [0.]*8)
        self.assertIsNotNone(runtime.snapshot().calibration_draft)
        runtime.disconnect("left", wait=True)
        self.assertIsNone(runtime.snapshot().calibration_draft)
        self.assertTrue(board.closed)
        self.ports["COM801"] = SimulatedPort(42)
        runtime.connect("left", "COM801", device)
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        runtime.begin_calibration("left")
        with self.assertRaisesRegex(ValueError, "先记录"):
            runtime.capture_calibration_direction("left", 0, 3.)
        self.assertEqual(self.archive.list("calibrations"), [])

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
