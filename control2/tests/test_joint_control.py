from math import degrees
from pathlib import Path
from struct import unpack
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from PySide6 import QtWidgets as W

from control2.h7_link import Port
from control2.joint_app import JointWindow
from control2.pose_calibration import Mapping, MotorLimits
from control2.scene_view import load_scene
from control_arm.records import Archive
from test_pose_calibration import SimulatedPort


class LaggingPort(SimulatedPort):
    def write(self, data):
        before = self.position[:]
        count = super().write(data)
        if data[2] == 0x2A:
            self.position[:] = before
        return count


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
        self.wait(lambda: self.win.rows[self.LEFT].target.isEnabled())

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
        with self.assertRaises(ValueError):
            win.links["left"].control.target(self.LEFT, 31.)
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
        self.assertNotIn(0x02, self.commands())
        self.assertNotIn(0x2A, self.commands()[self.commands().index(0x2C):])

    def test_wrong_board_blocks_and_legacy_remains_read_only(self):
        self.connect(2)
        self.wait(lambda: "身份" in self.win.state("left").status)
        self.assertFalse(self.win.enable_button.isEnabled())
        self.assertEqual(self.commands("COM802"), [])
        self.win.connect_button.click()
        self.boards["COM801"].reply_uid = False
        self.connect(1)
        self.wait(lambda: "0x81" in self.win.links["left"].link.read.status)
        self.assertFalse(self.win.enable_button.isEnabled())
        self.assertEqual(self.commands(), [])

    def test_enable_ack_failure_never_unlocks_targets(self):
        board = self.boards["COM801"]
        board.reject = 0x2B
        self.connect(1)
        self.wait(self.win.enable_button.isEnabled)
        self.win.enable_button.click()
        self.wait(lambda: self.win.state("left").phase == "locked")
        self.assertFalse(self.win.rows[self.LEFT].target.isEnabled())
        self.assertEqual(self.commands()[:2], [0x2B, 0x2C])
        self.assertNotIn(0x2A, self.commands())
        self.assertIsNone(self.win.state("left").joints[self.LEFT].target)
