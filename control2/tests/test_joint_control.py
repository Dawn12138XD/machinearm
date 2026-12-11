from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from math import degrees
from pathlib import Path
from struct import pack, unpack
import tempfile
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from PySide6 import QtWidgets as W

from control2.h7_link import Port
from control2.joint_app import JointWindow
from control2.pose_calibration import Mapping, MotorLimits
from control2.scene_view import load_scene
from control_arm.backend.dm_motor_serial.__main__ import main as probe
from control_arm.records import Archive
from test_pose_calibration import SimulatedPort


class LaggingPort(SimulatedPort):
    def write(self, data):
        before = self.position[:]
        count = super().write(data)
        if data[2] == 0x2A:
            self.position[:] = before
        return count


class OriginalH7Port(SimulatedPort):
    """Original H7 uses indexed writes and reports motor state separately from ACKs."""

    def __init__(self):
        super().__init__(42)
        self.reply_uid = False
        self.change_enable_state = True
        self.drop_enable_ack = False
        self.follow_positions = False

    def write(self, data):
        if data == self.frame(0x02, b""):
            self.sent.append((0x02, b""))
            self.rx.extend(self.frame(0x82, b"\x02\x01"))
            return len(data)
        count = super().write(data)
        cmd, payload = self.sent[-1]
        if cmd == 0x01:
            slot, = payload
            result = int(slot >= 7 or self.reject == cmd)
            if not result and self.change_enable_state:
                self.enabled[slot] = 1
            # An unrelated ACK must never satisfy this enable transaction.
            self.rx.extend(self.frame(0x82, b"\x10\x00"))
            if not self.drop_enable_ack:
                self.rx.extend(self.frame(0x82, bytes([cmd, result])))
        elif cmd == 0x10:
            slot, angle = unpack("<Bf", payload)
            accepted = slot < 7 and self.enabled[slot]
            if accepted and self.follow_positions:
                self.position[slot] = angle
            self.rx.extend(self.frame(0x82, bytes([cmd, int(not accepted)])))
        return count


class TestH7CommandProbe(unittest.TestCase):
    def probe(self, board):
        stdout, stderr = StringIO(), StringIO()
        with patch("serial.Serial", return_value=board), redirect_stdout(stdout), redirect_stderr(stderr):
            result = probe(["COM801", "--verify-command-ack"])
        self.assertTrue(board.closed)
        return result, stdout.getvalue(), stderr.getvalue()

    def test_current_firmware_flash_and_non_actuating_command_acks(self):
        board = OriginalH7Port()
        board.flash = bytes([0x21]) + board.flash[1:]
        result, output, error = self.probe(board)
        self.assertEqual(result, 0, error)
        self.assertIn("Flash 臂侧标志 · 左臂", output)
        self.assertEqual([frame for frame in board.sent if frame[0] in (0x01, 0x10, 0x02)],
                         [(0x01, b"\x07"), (0x10, pack("<Bf", 7, 0.)), (0x02, b"")])
        self.assertEqual(board.enabled, [0] * 7)

    def test_command_ack_probe_rejects_enabled_board(self):
        board = OriginalH7Port()
        board.enabled[2] = 1
        result, _, error = self.probe(board)
        self.assertEqual(result, 1)
        self.assertIn("要求七轴均在线并处于失能状态", error)
        self.assertLessEqual({cmd for cmd, _ in board.sent}, {0xF0, 0x32, 0x30})


class TestJointControl(unittest.TestCase):
    LEFT = "left_joint1"
    RIGHT = "right_joint1"
    QUERY = {0x30, 0x32, 0x19}

    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        archive = Archive(Path(temporary.name))
        _, file = load_scene("dual", archive)
        for group, ident, key in (("left", "0000002A", self.LEFT), ("right", "0000005B", self.RIGHT)):
            device = f"h7:{ident}"
            file.save(group, "mapping", device, {key: (1, Mapping(0., 0., -1, 2., True))})
            file.save(group, "limits", device, {key: (1, MotorLimits(-75., 75., 2.))})
        self.boards = {"COM801": LaggingPort(42), "COM802": LaggingPort(91)}
        ports = [Port(n, n, f"usb:{n}", True) for n in self.boards]
        for mock in (patch("control2.joint_app.ports", return_value=ports),
                     patch("serial.Serial", side_effect=lambda **opts: self.boards[opts["port"]])):
            mock.start()
            self.addCleanup(mock.stop)
        self.win = JointWindow(archive, "dual")
        self.win.show()
        self.addCleanup(self.win.close)

    def wait(self, test, seconds=4.):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.app.processEvents()
            if test():
                return
            sleep(.01)
        self.fail(f"{self.win.arm_states.text()} · {self.win.notice.text()}")

    def connect(self, port):
        self.win.port_choice.setCurrentIndex(port)
        self.win.connect_button.click()

    def commands(self, port="COM801"):
        return [cmd for cmd, _ in self.boards[port].sent if cmd not in self.QUERY]

    def enable(self):
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").joints[self.LEFT].editable)
        self.win.refresh_status()

    def original_h7(self):
        file = self.win.file
        file.save("left", "mapping", "usb:COM801", {self.LEFT: (3, Mapping(0., 0., -1, 2., verified=True))})
        file.save("left", "limits", "usb:COM801", {self.LEFT: (3, MotorLimits(-75., 75., 2.))})
        board = self.boards["COM801"] = OriginalH7Port()
        board.position[2] = -4.
        return board

    def test_target_feedback_shared_scene_and_stop_order(self):
        win = self.win
        left = self.boards["COM801"]
        left.position[0] = -4.
        self.connect(1)
        self.wait(lambda: win.state("left").joints[self.LEFT].actual == 2.)
        self.assertEqual(self.commands(), [])
        self.enable()
        self.assertEqual(self.commands(), [0x2B])
        self.assertEqual(win.rows[self.LEFT].target_text.text(), "2.000°")
        self.assertFalse(win.rows[self.LEFT].actual.isEnabled())
        self.assertEqual(win.rows[self.LEFT].target.minimum(), win.rows[self.LEFT].actual.minimum())
        self.assertEqual(win.state("left").joints[self.LEFT].bounds, (-30., 30.))
        for angle in (3, 5, 8):
            win.rows[self.LEFT].target.setValue(angle*1000)
        self.wait(lambda: (win.state("left").joints[self.LEFT].target == 8.
                           and 0x2A in self.commands()))
        self.assertEqual(win.state("left").joints[self.LEFT].actual, 2.)
        addr = win.scene.axes["left"][0].qpos
        self.assertAlmostEqual(degrees(win.view().qpos[addr]), 2.)
        self.wait(lambda: any(cmd == 0x2A and abs(unpack("<7f", data[1:])[0]+16.) < .03
                              for cmd, data in left.sent))
        left.position[0] = -12.
        self.wait(lambda: win.state("left").joints[self.LEFT].actual == 6.)
        self.assertAlmostEqual(degrees(win.view().qpos[addr]), 6.)
        self.assertEqual(win.state("left").joints[self.LEFT].target, 8.)
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.StandardButton.Yes):
            win.disable_button.click()
        self.wait(lambda: win.state("left").joints[self.LEFT].enabled is False and 0x02 in self.commands())
        tail = self.commands()
        self.assertLess(tail.index(0x2C), tail.index(0x02))
        self.assertNotIn(0x2A, tail[tail.index(0x2C):])

    def test_drop_holds_and_switching_keeps_other_arm(self):
        self.connect(1)
        self.enable()
        win = self.win
        win.rows[self.LEFT].target.setValue(6000)
        self.wait(lambda: 0x2A in self.commands())
        win.arm_choice.setCurrentIndex(1)
        self.connect(2)
        self.wait(lambda: win.state("right").joints[self.RIGHT].fresh)
        self.assertEqual(self.commands("COM802"), [])
        self.assertEqual(win.state("left").joints[self.LEFT].target, 6.)
        self.assertNotIn(0x2C, self.commands())
        left = self.boards["COM801"]
        left.reply_feedback = False
        self.wait(lambda: win.state("left").phase == "locked" and 0x2C in self.commands())
        left_state = win.state("left").joints[self.LEFT]
        self.assertFalse(left_state.fresh)
        self.assertEqual(left_state.actual, 0.)
        self.assertIsNone(left_state.target)
        self.assertFalse(left_state.commanded)
        self.assertNotIn(0x02, self.commands())
        self.assertNotIn(0x2A, self.commands()[self.commands().index(0x2C):])

    def test_reverse_target_during_motion_before_old_endpoint(self):
        board = self.original_h7()
        board.follow_positions = True
        self.connect(1)
        self.enable()
        row = self.win.rows[self.LEFT]
        row.target.setValue(18000)
        self.wait(lambda: board.position[2] < -10.)
        row.target.setValue(-3000)
        self.wait(lambda: board.position[2] > 5.9)
        writes = [unpack("<Bf", data)[1] for cmd, data in board.sent if cmd == 0x10]
        self.assertGreater(min(writes), -35.9)
        self.assertTrue(row.target.isEnabled())

    def test_infeasible_retarget_cancels_old_curve_then_restarts(self):
        from control2.joint_control import plan

        board = self.original_h7()
        board.follow_positions = True
        self.connect(1)
        self.enable()
        row = self.win.rows[self.LEFT]
        row.target.setValue(18000)
        self.wait(lambda: board.position[2] < -10.)

        def require_stationary_start(start, *args):
            if start.v.any():
                raise ValueError("simulated infeasible moving replan")
            return plan(start, *args)

        with patch("control2.joint_control.plan", side_effect=require_stationary_start):
            row.target.setValue(-3000)
            self.wait(lambda: board.position[2] > 5.9)
        writes = [unpack("<Bf", data)[1] for cmd, data in board.sent if cmd == 0x10]
        self.assertGreater(min(writes), -35.9)
        self.assertTrue(row.target.isEnabled())

    def test_feedback_lock_can_resume_without_power_cycle_or_replaying_target(self):
        self.connect(1)
        self.enable()
        board = self.boards["COM801"]
        row = self.win.rows[self.LEFT]
        row.target.setValue(6000)
        self.wait(lambda: 0x2A in self.commands())
        board.reply_feedback = False
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertTrue(row.target.isEnabled())
        self.assertEqual(row.target.styleSheet(), "")
        self.assertFalse(self.win.resume_button.isEnabled())
        board.reply_feedback = True
        self.wait(self.win.resume_button.isEnabled)
        self.win.spatial.home_button.click()
        self.assertIn("恢复目标控制", self.win.spatial.status.text())
        self.assertIsNone(self.win.spatial.future)
        self.win.resume_button.click()
        self.wait(self.win.send_button.isEnabled)
        self.assertEqual(row.target_text.text(), "6.000° · 暂存")
        commands = self.commands()
        self.assertEqual(commands.count(0x2B), 1)
        self.assertNotIn(0x02, commands)
        self.assertNotIn(0x2A, commands[commands.index(0x2C):])
        row.target.setValue(-3000)
        self.wait(lambda: self.commands().count(0x2A) > commands.count(0x2A))

    def test_normal_hold_returns_to_active_after_hardware_confirmation(self):
        self.connect(1)
        self.enable()
        control = self.win.links["left"].control
        row = self.win.rows[self.LEFT]
        row.target.setValue(12000)
        self.wait(lambda: 0x2A in self.commands())
        control.hold()
        self.wait(lambda: 0x2C in self.commands() and control.snapshot.phase == "active")
        self.assertFalse(control.snapshot.can_resume)
        self.assertFalse(control.targets)
        self.assertNotIn(0x02, self.commands())
        before = self.commands().count(0x2A)
        row.target.setValue(-3000)
        self.wait(lambda: self.commands().count(0x2A) > before)
        control.hold(fault=True)
        self.wait(lambda: control.snapshot.phase == "locked")
        control.hold()
        self.wait(lambda: control.snapshot.can_resume)
        self.assertFalse(control.snapshot.joints[self.LEFT].editable)

    def test_blocked_hold_rejects_new_targets_and_does_not_replay_drafts(self):
        self.connect(1)
        self.enable()
        win = self.win
        control = win.links["left"].control
        board = self.boards["COM801"]
        row = win.rows[self.LEFT]
        row.target.setValue(12000)
        self.wait(lambda: 0x2A in self.commands())
        holding, acknowledge = Event(), Event()
        write = board.write

        def delay_hold_ack(data):
            if data[2] == 0x2C:
                holding.set()
                if not acknowledge.wait(5.):
                    raise OSError("test did not release hold ACK")
            return write(data)

        with patch.object(board, "write", side_effect=delay_hold_ack):
            control.hold()
            try:
                self.wait(holding.is_set)
                self.assertTrue(control.snapshot.joints[self.LEFT].editable)
                with self.assertRaises(ValueError):
                    control.target(self.LEFT, 3.)
                for home in (False, True):
                    with self.subTest(home=home), self.assertRaises(ValueError):
                        control.spatial_target({self.LEFT: 0. if home else 5.},
                                               control.snapshot, lambda _: False)
                for button in (win.spatial.start_button, win.spatial.home_button):
                    button.click()
                    self.assertIn("正在确认保持", win.spatial.status.text())
                    self.assertIsNone(win.spatial.future)
                row.target.setValue(3000)
                self.assertEqual(win.links["left"].drafts[self.LEFT], 3.)
                self.assertFalse(control._pending)
                references = self.commands().count(0x2A)
            finally:
                acknowledge.set()
            self.wait(lambda: control.snapshot.phase == "active" and 0x2C in self.commands())
            recovered_at = control.snapshot.feedback_at
            self.wait(lambda: control.snapshot.feedback_at >= recovered_at + .15)
            self.assertEqual(self.commands().count(0x2A), references)
            self.assertFalse(control.targets)
            self.wait(win.send_button.isEnabled)
            win.send_button.click()
            self.wait(lambda: self.commands().count(0x2A) > references)
            self.assertEqual(control.targets[self.LEFT], 3.)

    def test_unacknowledged_normal_hold_locks_control(self):
        self.connect(1)
        self.enable()
        control = self.win.links["left"].control
        self.boards["COM801"].reject = 0x2C
        control.hold()
        self.wait(lambda: control.snapshot.phase == "locked")
        self.assertIn(0x2C, self.commands())
        self.assertFalse(control.snapshot.joints[self.LEFT].editable)
        with self.assertRaises(ValueError):
            control.target(self.LEFT, 3.)

    def test_spatial_preflight_does_not_reserve_and_occupied_controller_rejects(self):
        control = self.win.links["left"].control
        axis = replace(control.snapshot.joints[self.LEFT], editable=True, bounds=(-10., 10.))
        control.bounds = {self.LEFT: axis.bounds}
        control.phase = "active"
        snapshot = replace(control.snapshot, phase="active", motion_idle=True,
                           position_keys=(self.LEFT,), joints={self.LEFT: axis})
        control.snapshot = snapshot
        goal = {self.LEFT: 0.}

        control.check_spatial_ready(tuple(goal), snapshot)
        control.hold()
        with self.assertRaisesRegex(ValueError, "正在确认保持"):
            control.spatial_target(goal, snapshot, lambda _: False)
        self.assertFalse(control._pending)

        # Emulate a fresh active snapshot after confirmed holding.
        control._intent = None
        control.snapshot = replace(snapshot)
        with self.assertRaisesRegex(ValueError, "控制状态已变化"):
            control.spatial_target(goal, snapshot, lambda _: False)
        control.spatial_target(goal, control.snapshot, lambda _: False)
        # Isolate ownership from the mailbox gate, as after a curve has ended.
        control._pending.clear()
        with self.assertRaisesRegex(ValueError, "已有空间任务占用"):
            control.spatial_target(goal, control.snapshot, lambda _: False)
        control.release_spatial()
        control.spatial_target(goal, control.snapshot, lambda _: False)

    def test_offline_draft_requires_explicit_send_and_is_clamped(self):
        board = self.original_h7()
        board.follow_positions = True
        self.win.file.save("left", "limits", "usb:COM801", {self.LEFT: (3, MotorLimits(-16., 16., 2.))})
        row = self.win.rows[self.LEFT]
        self.assertTrue(row.target.isEnabled())
        self.win.submit(self.LEFT, 50000)
        self.assertEqual(self.commands(), [])
        self.connect(1)
        self.enable()
        self.assertEqual(row.target.value(), 6000)
        self.assertEqual(self.commands(), [0x01])
        self.win.send_button.click()
        self.wait(lambda: board.position[2] == -12.)
        self.assertEqual(self.win.state("left").joints[self.LEFT].target, 6.)
        self.assertTrue(row.target.isEnabled())
        self.assertTrue(all(-12. <= unpack("<Bf", data)[1] <= 12.
                            for cmd, data in board.sent if cmd == 0x10))

    def test_lag_pauses_reference_then_accepts_new_goal_without_disabling(self):
        board = self.boards["COM801"]
        self.connect(1)
        self.enable()
        row = self.win.rows[self.LEFT]
        row.target.setValue(28000)
        self.wait(lambda: "暂停推进" in self.win.state("left").status)
        self.assertTrue(row.target.isEnabled())
        self.assertTrue(board.enabled[0])
        self.assertEqual(self.win.state("left").phase, "active")
        references = [unpack("<7f", data[1:])[0] for cmd, data in board.sent if cmd == 0x2A]
        self.assertLessEqual(max(map(abs, references)), degrees(.20) * 2 + .001)
        row.target.setValue(-3000)
        self.wait(lambda: any(cmd == 0x2A and unpack("<7f", data[1:])[0] > 5.9
                              for cmd, data in board.sent))
        self.assertNotIn(0x02, self.commands())

    def test_wrong_board_blocks_and_legacy_can_enable_without_local_limits(self):
        self.connect(2)
        self.wait(lambda: "身份" in self.win.state("left").status)
        self.assertFalse(self.win.enable_button.isEnabled())
        self.assertEqual(self.commands("COM802"), [])
        self.win.connect_button.click()
        self.win.file.save("left", "mapping", "usb:COM801", {self.LEFT: (1, Mapping(0., 0., 1))})
        board = self.boards["COM801"] = OriginalH7Port()
        board.position[0] = 4.
        self.connect(1)
        self.wait(lambda: "Flash 限位已读" in self.win.enable_status.text()
                  and self.win.rows[self.LEFT].actual_text.text().startswith("4.000°"))
        self.assertTrue(self.win.rows[self.LEFT].target_text.text().endswith("未发送"))
        self.assertTrue(self.win.enable_button.isEnabled())
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertFalse(self.win.state("left").joints[self.LEFT].editable)
        self.assertIn("0x81", self.win.enable_status.text())
        self.assertIn("映射验证", self.win.enable_status.text())
        self.assertIn("绑定了不同板卡", self.win.enable_status.text())
        self.assertIn("板端∩模型", self.win.rows[self.LEFT].bounds.text())
        self.assertEqual(self.commands(), [])
        self.win.connect_button.click()
        self.win.file.save("left", "limits", "usb:COM801", {})
        self.connect(1)
        self.wait(lambda: "Flash 限位已读" in self.win.enable_status.text()
                  and "未保存上位机限幅" in self.win.enable_status.text())
        self.assertTrue(self.win.enable_button.isEnabled())
        self.assertEqual(self.win.enable_button.text(), "使能")
        self.assertIn("安全余量", self.win.enable_status.text())
        self.assertEqual(self.commands(), [])
        self.enable()
        self.assertEqual(self.win.state("left").phase, "active")
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.win.rows[self.LEFT].target.setValue(6000)
        self.wait(lambda: (0x10, pack("<Bf", 0, 6.)) in board.sent)
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.StandardButton.Yes):
            self.win.disable_button.click()
        self.wait(lambda: self.win.state("left").phase == "idle" and not board.enabled[0])
        cmds = self.commands()
        self.assertEqual(cmds[0], 0x01)
        self.assertIn(0x10, cmds)
        self.assertEqual(cmds[-1], 0x02)

    def test_extended_h7_without_local_limits_keeps_flash_check_allows_slider_and_locks_on_feedback_loss(self):
        self.win.file.save("left", "limits", "h7:0000002A", {})
        board = self.boards["COM801"]
        board.position[0] = 61.
        self.connect(1)
        self.wait(lambda: "超出板端 Flash 软限位" in self.win.enable_status.text())
        self.assertFalse(self.win.enable_button.isEnabled())
        self.assertEqual(self.commands(), [])
        board.position[0] = 5.
        self.enable()
        self.assertEqual(self.win.state("left").phase, "active")
        self.assertIn("板端∩模型", self.win.rows[self.LEFT].bounds.text())
        self.win.rows[self.LEFT].target.setValue(10000)
        self.wait(lambda: 0x2A in self.commands())
        board.reply_feedback = False
        self.wait(lambda: self.win.state("left").phase == "locked"
                  and not self.win.state("left").joints[self.LEFT].editable)
        self.assertIn(0x2C, self.commands())
        self.win.connect_button.click()
        self.assertIn("保持请求已应答", self.win.notice.text())
        self.assertTrue(board.closed)

    def test_invalid_local_limits_still_allows_slider_and_valid_calibration_takes_effect_on_reconnect(self):
        board = self.original_h7()
        self.win.file.save("left", "limits", "usb:COM801",
                           {self.LEFT: (3, MotorLimits(-4.001, -3.999, 1.))})
        board.reject = 0x01
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertIn("拒绝 0x01", self.win.state("left").status)
        self.assertEqual(self.commands(), [0x01])
        board.reject = None
        self.enable()
        self.assertEqual(self.win.state("left").phase, "active")
        self.assertTrue(board.enabled[2])
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertIn("板端∩模型", self.win.rows[self.LEFT].bounds.text())
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.StandardButton.Yes):
            self.win.disable_button.click()
        self.wait(lambda: self.win.state("left").phase == "idle" and not board.enabled[2])
        self.win.connect_button.click()
        self.win.file.save("left", "limits", "usb:COM801",
                           {self.LEFT: (3, MotorLimits(-50., 50., 2.))})
        self.connect(1)
        self.wait(lambda: "有效限位" in self.win.rows[self.LEFT].bounds.text())
        self.enable()
        self.assertEqual(self.win.state("left").joints[self.LEFT].bounds, (-23., 23.))
        self.win.links["left"].control.target(self.LEFT, 24.)
        self.wait(lambda: self.win.state("left").joints[self.LEFT].target == 23.)

    def test_original_h7_enable_position_hold_and_disable(self):
        board = self.original_h7()
        board.flash = bytes([0x21]) + board.flash[1:]
        self.connect(1)
        self.enable()
        motion = [(cmd, payload) for cmd, payload in board.sent if cmd not in self.QUERY]
        self.assertEqual(motion, [(0x01, b"\x02")])
        self.assertEqual(board.enabled, [0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(self.win.rows[self.LEFT].target_text.text(), "2.000°")
        self.win.rows[self.LEFT].target.setValue(5000)
        self.wait(lambda: (0x10, pack("<Bf", 2, -10.)) in board.sent)
        board.position[2] = -8.
        self.wait(lambda: self.win.state("left").joints[self.LEFT].actual == 4.)
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.StandardButton.Yes):
            self.win.disable_button.click()
        self.wait(lambda: not board.enabled[2] and self.win.state("left").phase == "idle")
        motion = [(cmd, payload) for cmd, payload in board.sent if cmd not in self.QUERY]
        self.assertEqual(motion[-2:], [(0x10, pack("<Bf", 2, -8.)), (0x02, b"\x02")])
        self.assertTrue(all(payload[0] == 2 for _, payload in motion))
        self.win.connect_button.click()
        self.assertTrue(board.closed)

    def test_original_h7_ack_rejection_can_retry_and_disconnect_holds(self):
        board = self.original_h7()
        board.reject = 0x01
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertIn("拒绝 0x01", self.win.state("left").status)
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertFalse(self.win.state("left").joints[self.LEFT].editable)
        self.assertEqual(self.commands(), [0x01])
        board.reject = None
        self.enable()
        self.win.connect_button.click()
        self.assertTrue(board.closed)
        self.assertEqual(self.commands(), [0x01, 0x01, 0x10])
        self.assertIn("保持请求已应答", self.win.notice.text())

    def test_original_h7_ack_without_motor_enable_keeps_target_locked(self):
        board = self.original_h7()
        board.change_enable_state = False
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        with patch("control2.joint_control.ENABLE_TIMEOUT", .4):
            self.win.enable_button.click()
            self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertFalse(self.win.state("left").joints[self.LEFT].editable)
        self.assertEqual(self.commands(), [0x01])

    def test_original_h7_missing_enable_ack_holds_the_enabled_axis(self):
        board = self.original_h7()
        board.drop_enable_ack = True
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertIn("未收到 0x82 / 命令 0x01", self.win.state("left").status)
        self.assertEqual(self.commands(), [0x01, 0x10])  # Hold the actually enabled axis.
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertFalse(self.win.state("left").joints[self.LEFT].editable)

    def test_original_h7_lost_feedback_stops_references_and_reports_unconfirmed_hold(self):
        board = self.original_h7()
        self.connect(1)
        self.enable()
        self.win.rows[self.LEFT].target.setValue(5000)
        self.wait(lambda: 0x10 in self.commands())
        board.reply_feedback = False
        self.wait(lambda: self.win.state("left").phase == "locked"
                  and not self.win.state("left").joints[self.LEFT].editable)
        self.assertIn("原版 H7 可能继续执行上一目标", self.win.state("left").status)
        sent = self.commands()
        self.win.connect_button.click()
        self.assertIn("原版 H7 可能继续执行上一目标", self.win.notice.text())
        self.assertEqual(self.commands(), sent)

    def test_enable_ack_failure_never_unlocks_targets(self):
        board = self.boards["COM801"]
        board.reject = 0x2B
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertTrue(self.win.rows[self.LEFT].target.isEnabled())
        self.assertFalse(self.win.state("left").joints[self.LEFT].editable)
        self.assertEqual(self.commands()[:2], [0x2B, 0x2C])
        self.assertNotIn(0x2A, self.commands())
        self.assertFalse(self.win.state("left").joints[self.LEFT].commanded)

    def test_unedited_axes_do_not_follow_and_only_explicit_targets_are_sent(self):
        win = self.win
        other = "left_joint2"
        board = self.boards["COM801"]
        file = win.file
        device = "h7:0000002A"
        file.save("left", "mapping", device, file.arms["left"]["mapping"][2] |
                  {other: (2, Mapping(0., 0., 1, verified=True))})
        file.save("left", "limits", device, file.arms["left"]["limits"][2] |
                  {other: (2, MotorLimits(-35., 35., 1.))})
        self.connect(1)
        self.wait(lambda: win.rows[other].actual_text.text().startswith("0.000°"))
        self.assertTrue(win.rows[other].target.isEnabled())
        self.assertTrue(win.rows[other].target_text.text().endswith("未发送"))
        board.position[1] = 2.
        self.wait(lambda: win.rows[other].actual.value() == 2000)
        self.assertTrue(win.rows[other].target_text.text().endswith("未发送"))
        self.assertEqual(self.commands(), [])
        self.enable()
        self.wait(lambda: win.rows[other].target.value() == 2000)
        board.position[1] = 3.
        self.wait(lambda: win.rows[other].actual.value() == 3000)
        self.assertEqual(win.rows[other].target.value(), 2000)
        self.assertNotIn(0x2A, self.commands())

        win.rows[self.LEFT].target.setValue(6000)
        self.wait(lambda: 0x2A in self.commands())
        board.position[1] = 4.
        self.wait(lambda: win.rows[other].actual.value() == 4000)
        self.assertEqual(win.rows[other].target.value(), 2000)
        self.assertFalse(win.state("left").joints[other].commanded)
        self.assertEqual({payload[0] for cmd, payload in board.sent if cmd == 0x2A}, {1})

        win.rows[other].target.setValue(5000)
        self.wait(lambda: any(cmd == 0x2A and payload[0] == 3 for cmd, payload in board.sent))
        snapshot = win.state("left").joints
        self.assertEqual(snapshot[self.LEFT].target, 6.)
        self.assertEqual(snapshot[other].target, 5.)
        self.assertTrue(snapshot[other].commanded)

    def test_disable_succeeds_for_online_axes_when_one_axis_loses_feedback(self):
        board = self.original_h7()
        file = self.win.file
        other = "left_joint2"
        file.save("left", "mapping", "usb:COM801", file.arms["left"]["mapping"][2] |
                  {other: (2, Mapping(0., 0., 1, verified=True))})
        board.enabled[1] = 1
        board.enabled[2] = 1
        self.connect(1)
        self.wait(self.win.disable_button.isEnabled)
        board.enabled[2] = 15  # Simulate motor ID 3 CAN offline.
        with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.StandardButton.Yes):
            self.win.disable_button.click()
        self.wait(lambda: self.win.state("left").phase == "idle" and not board.enabled[1])
        self.assertIn("以下轴无有效 CAN 反馈：ID 3", self.win.state("left").status)
