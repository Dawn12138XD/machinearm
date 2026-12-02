from pathlib import Path
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from PySide6 import QtWidgets as W

from control2.calibration_app import CalibrationWindow
from control2.h7_link import Port
from control2.pose_calibration import Axis, CalibrationFile, Mapping, MotorLimits
from control_arm.records import Archive

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "control-arm" / "tests"))
from test_hardware_interop import SimulatedPort


class TestCalibrationFile(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "calibration.json"
        self.axes = {"left": {"J1": Axis(-90., 90.), "J8": Axis(-15., 15.)},
                     "right": {"J1": Axis(-90., 90.)}}
        self.file = CalibrationFile(self.path, "dual", "test-model", self.axes)

    def test_reverse_ratio_independent_saves_and_callers(self):
        self.file.save("left", "limits", "L", {"J1": (3, MotorLimits(-20., 80., 2.))})
        self.file.save("right", "mapping", "R", {"J1": (5, Mapping(0., 0., 1))})
        self.assertIsNone(self.file.get_joint_limits("left", "J1", device_id="L")["mapped_model_limits"])
        self.file.save("left", "mapping", "L", {"J1": (3, Mapping(-45., 30., -1, 2., True))})
        saved = CalibrationFile.load(self.path)
        self.assertEqual(saved.motor_to_model("left", "J1", 50., device_id="L"), -55.)
        self.assertEqual(saved.model_to_motor("left", "J1", -55., device_id="L"), 50.)
        limits = saved.get_joint_limits("left", "J1", device_id="L")
        self.assertEqual(limits["mapped_model_limits"], {"min": -70., "max": -20.})
        self.assertEqual(limits["effective_control_limits"], {"min": -68., "max": -22.})
        self.assertIsNone(saved.get_joint_limits("left", "J8", device_id="L")["motor_limits"])
        self.assertEqual(saved.arms["right"]["mapping"][0], "R")
        with self.assertRaises(ValueError):
            saved.motor_to_model("left", "J1", 50., device_id="R")
        self.file.save("left", "mapping", "L", {"J1": (3, Mapping(-10., 30., -1, 2.))})
        newer = self.file.get_joint_limits("left", "J1", device_id="L")
        self.assertEqual(newer["motor_limits"], limits["motor_limits"])
        self.assertEqual(newer["mapped_model_limits"], {"min": -35., "max": 15.})
        self.assertIsNone(newer["effective_control_limits"])
        self.file.save("left", "mapping", "L", {"J1": (4, Mapping(-10., 30., -1, 2., True))})
        self.assertIsNone(self.file.get_joint_limits("left", "J1", device_id="L")["mapped_model_limits"])

    def test_invalid_data_and_conflict_keep_saved_sections(self):
        self.file.save("left", "limits", "L", {"J1": (1, MotorLimits(-5., None))})
        second = CalibrationFile.load(self.path)
        self.file.save("left", "limits", "L", {"J1": (1, MotorLimits(-15., 20., 0.))})
        second.save("right", "mapping", "R", {"J1": (1, Mapping(0., 0., 1))})
        with self.assertRaisesRegex(ValueError, "另一个"):
            second.save("left", "limits", "L", {})
        with self.assertRaisesRegex(ValueError, "已绑定"):
            self.file.save("right", "limits", "L", {})
        original = self.path.read_bytes()
        with patch("control2.pose_calibration.atomic_write", side_effect=PermissionError("test")):
            with self.assertRaises(PermissionError):
                self.file.save("left", "limits", "L", {})
        self.assertEqual(self.path.read_bytes(), original)
        with self.assertRaises(ValueError):
            MotorLimits(20., -20.)
        with self.assertRaises(ValueError):
            Mapping(0., 0., 1, float("nan"))


class TestCalibrationUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Archive(Path(directory.name))
        self.boards = {"COM801": SimulatedPort(42), "COM802": SimulatedPort(91)}
        self.boards["COM802"].reply_uid = False
        self.addCleanup(patch.stopall)
        patch("control2.calibration_app.ports", return_value=[
            Port(name, "test H7", f"usb:{name}", True) for name in self.boards]).start()
        patch("serial.Serial", side_effect=lambda **opts: self.boards[opts["port"]]).start()
        self.window = CalibrationWindow(self.archive, "dual")
        self.window.show()
        self.addCleanup(self.window.close)

    def wait_for(self, condition, seconds=2.):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            sleep(.01)
        self.fail(f"timed out: {self.window.connection.text()}, {self.window.notice.text()}")

    def select(self, combo, value):
        combo.setCurrentIndex(combo.findData(value))
        self.app.processEvents()

    def connect(self, index, value):
        self.window.port_choice.setCurrentIndex(index)
        self.window.connect_button.click()
        self.wait_for(lambda: value in self.window.connection.text())

    def test_dual_model_preview_drafts_and_read_only_paths(self):
        win = self.window
        self.wait_for(lambda: win.viewport.renderer and not win.viewport.pixmap().isNull())
        self.assertEqual(len(win.rows), 8)
        left_highlight = win.viewport.highlight_bodies
        left = win.rows["left_joint1"]
        self.assertFalse(win.rows["left_joint8"].motor.isEnabled())
        self.assertEqual(win.rows["left_joint8"].actual.text(), "未安装")
        left.angle.setValue(20.)
        snapshot = win.view().qpos.copy()
        self.select(win.arm_choice, "right")
        self.assertTrue(left_highlight.isdisjoint(win.viewport.highlight_bodies))
        self.assertTrue((win.view().qpos == snapshot).all())
        self.connect(2, "0x81")
        self.select(win.arm_choice, "left")
        self.assertEqual(win.rows["left_joint1"].angle.value(), 20.)
        win.port_choice.setCurrentIndex(2)
        win.connect_button.click()
        self.assertIn("另一标定对象", win.notice.text())
        self.connect(1, "0x84")
        win.zero_button.click()
        self.assertEqual(win.rows["left_joint1"].angle.value(), 0.)
        self.select(win.model_choice, "arm4")
        self.assertEqual(len(win.rows), 7)
        self.assertTrue(all(b.closed for b in self.boards.values()))
        self.select(win.model_choice, "dual")
        self.assertEqual(len(win.rows), 8)
        for board in self.boards.values():
            self.assertTrue(board.sent)
            self.assertLessEqual({cmd for cmd, _ in board.sent}, {0x30, 0x32})

    def test_capture_verify_reopen_stale_and_wrong_device(self):
        win = self.window
        left = self.boards["COM801"]
        key = "left_joint1"
        self.connect(1, "0x84")
        row = win.rows[key]
        for other_key, other in win.rows.items():
            if other_key != key:
                other.motor.setCurrentIndex(0)
        row.direction.setCurrentIndex(1)
        row.ratio.setText("2")
        row.angle.setValue(10.)
        left.position[0] = -25.
        self.wait_for(lambda: row.actual.text() == "-25.000°")
        row.capture[0].click()
        row.limits[1].setText("50")
        row.limits[2].setText("1")
        win.save_limits()
        self.assertIn("限幅已保存", win.notice.text())
        left.position[0] = 10.
        self.wait_for(lambda: row.actual.text() == "10.000°")
        win.save_mapping_button.click()
        self.assertIn("姿态映射已保存", win.notice.text())
        win.verify_button.click()
        self.assertIsNotNone(win.verification)
        self.assertFalse(row.slider.isEnabled())
        win.record_pose()
        win.confirm_verification()
        self.assertIn("多个吻合姿态", win.notice.text())
        left.position[0] = 14.
        self.wait_for(lambda: row.live.text() == "8.0000°")
        win.record_pose()
        win.confirm_verification()
        self.assertIn("验证通过", win.notice.text())
        saved = CalibrationFile.load(win.file.path)
        result = saved.get_joint_limits("left", key, device_id="h7:0000002A")
        self.assertEqual(result["motor_limits"], {"min": -25., "max": 50., "margin": 1.})
        self.assertEqual(result["effective_control_limits"], {"min": -9., "max": 26.5})
        left.reply_feedback = False
        self.wait_for(lambda: "过期" in row.actual.text())
        self.assertEqual(row.live.text(), "8.0000° · 保持")
        self.assertFalse(row.capture[0].isEnabled())
        win.record_pose()
        self.assertIn("反馈无效", win.notice.text())
        win.connect_button.click()
        self.connect(2, "0x81")
        win.verify_button.click()
        self.assertIn("匹配的板卡", win.notice.text())
        win.close()
        reopened = CalibrationWindow(self.archive, "dual")
        try:
            self.assertEqual(reopened.rows[key].angle.value(), 10.)
            self.assertEqual(reopened.rows[key].limits[0].text(), "-25.0")
            self.assertIsNone(reopened.arm.axes["left_joint2"].motor)
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
