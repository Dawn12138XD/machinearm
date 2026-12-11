"""Offscreen Qt acceptance for hardware, PSO and stereo controls."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtTest as T, QtWidgets as W

from control_arm.app import PAGES, Window
from control_arm.model import Scene
from control_arm.pages import VisionPage
from control_arm.records import Archive
from control_arm.vision import VisionView
from test_hardware_interop import SimulatedPort


def save_arm_profile(archive, scene, group, name, uid, port):
    signature = scene.registry.signature(group)
    device = archive.save("devices", name, dict(identity=uid, group=group, port_hint=port,
                          protocol="h7-timed-2", model_ref=scene.model_ref, signature=signature))
    calibration = archive.save("calibrations", name, dict(device=device, group=group,
                               model_ref=scene.model_ref, joint_sig=signature, q0=[0.]*7, m0=[0.]*7,
                               direction=[1]*7, ratio=[1.]*7, motor_min=[-60.]*7, motor_max=[60.]*7,
                               margin=[.02]*7))
    return device, calibration


def pixel_at(viewport, point):
    camera, other = viewport.renderer.scene.camera
    offset = point - (camera.pos + other.pos)/2
    scale = camera.frustum_near / np.dot(camera.forward, offset)
    x = np.dot(np.cross(camera.forward, camera.up), offset)*scale
    y = np.dot(camera.up, offset)*scale
    height = viewport.pixmap().height()
    span = camera.frustum_top - camera.frustum_bottom
    return C.QPoint(round((x-camera.frustum_center)*height/span + viewport.width()/2),
                    round((camera.frustum_top-y)*height/span + (viewport.height()-height)/2))


def move_drag(viewport, pos, button, modifiers):
    W.QApplication.sendEvent(viewport, G.QMouseEvent(C.QEvent.Type.MouseMove,
        C.QPointF(pos), C.QPointF(viewport.mapToGlobal(pos)), C.Qt.MouseButton.NoButton, button, modifiers))


class TestOperatorFlows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = W.QApplication.instance() or W.QApplication([])

    def wait_until(self, condition, detail, timeout=10):
        end = monotonic() + timeout
        while monotonic() < end:
            if condition():
                return
            T.QTest.qWait(15)
        self.fail(detail())

    def test_calibration_page_writes_motor_h7_flash_and_shows_confirmed_board_values(self):
        archive = Archive(Path(self.enterContext(TemporaryDirectory())))
        scene = Scene("arm4", archive)
        save_arm_profile(archive, scene, "arm", "operator-flash", "0000002A", "COM11")
        board = SimulatedPort(42)
        board.position[0] = 5.
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="硬件", archive=archive, restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        hardware = window.pages["硬件"]
        connect = next(b for b in hardware.findChildren(W.QPushButton) if b.text() == "连接并读取反馈")
        left_mouse = C.Qt.MouseButton.LeftButton
        T.QTest.mouseClick(connect, left_mouse)
        window.open_page("标定")
        page = window.pages["标定"]
        self.wait_until(page.flash_read.isEnabled, page.flash_status.text)
        T.QTest.mouseClick(page.flash_read, left_mouse)
        self.wait_until(lambda: "读取达妙 Flash已收到板卡回读" in page.flash_status.text(),
                        page.flash_status.text)
        with patch("control_arm.pages.confirm", return_value=True):
            T.QTest.mouseClick(page.flash_capture, left_mouse)
            self.wait_until(lambda: "零偏 5.00°" in page.flash_details.text(), page.flash_status.text)
            T.QTest.mouseClick(page.flash_flip, left_mouse)
            self.wait_until(lambda: "极性 +1" in page.flash_details.text(), page.flash_status.text)
            page.flash_axis.setCurrentIndex(2)
            page.flash_low.setValue(-20.5)
            page.flash_high.setValue(21.2)
            T.QTest.mouseClick(page.flash_save, left_mouse)
            self.wait_until(lambda: "[-20.5°, 21.2°]" in page.flash_details.text(), page.flash_status.text)
        page.flash_axis.setCurrentIndex(0)
        self.assertIn("[-60.0°, 60.0°]", page.flash_details.text())
        self.assertIn("七轴板端软限位已收到板卡回读", page.flash_status.text())

    def test_existing_single_arm_profile_connects_loads_enables_and_requires_reconfirmation(self):
        archive = Archive(Path(self.enterContext(TemporaryDirectory())))
        scene = Scene("arm4", archive)
        device, calibration = save_arm_profile(archive, scene, "arm", "h7-com11", "0000002A", "COM11")
        _, dual_calibration = save_arm_profile(archive, Scene("dual", archive), "left", "dual-left", "0000005B", "COM22")
        board = SimulatedPort(42)
        board.position[0] = .5
        link = self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="硬件", archive=archive, restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        hardware = window.pages["硬件"]

        def click(text):
            button = next(b for b in hardware.findChildren(W.QPushButton) if b.text() == text)
            T.QTest.mouseClick(button, C.Qt.MouseButton.LeftButton)

        self.assertEqual((hardware.device.count(), hardware.calib.count()), (2, 2))
        self.assertEqual((hardware.device.currentData(), hardware.calib.currentData()), (device, calibration))
        self.assertEqual(hardware.port.currentText().split(" · ")[0], "COM11")
        self.assertFalse(link.called)
        click("连接并读取反馈")
        self.wait_until(lambda: "当前连接只读" in hardware.state.text(), hardware.state.text)
        self.assertIsNone(window.worker.view.arms["arm"].calibration)
        self.assertIn("H7 Flash", window.pose_status.text())
        with patch("control_arm.pages.confirm", return_value=True):
            hardware.axis.setCurrentIndex(1)
            click("使能")
            self.wait_until(lambda: "确认实机标定" in window.notice_label.text(), window.notice_label.text)
            click("加载")
            self.wait_until(lambda: "已同步（实体轴）" in window.pose_status.text(), window.pose_status.text)
            self.assertFalse(any(cmd == 0x2B for cmd, _ in board.sent))
            click("确认本次零位")
            self.wait_until(lambda: window.worker.view.arms["arm"].confirmed, hardware.state.text)
            click("使能")
            self.wait_until(lambda: hardware.raw.item(0, 5).text() == "1", hardware.state.text)
            click("失能")
            self.wait_until(lambda: hardware.raw.item(0, 5).text() == "0", hardware.state.text)
            click("断开")
            self.wait_until(lambda: board.closed and "未连接" in window.pose_status.text(), window.pose_status.text)
            reopened = SimulatedPort(42)
            link.return_value = reopened
            click("连接并读取反馈")
            self.wait_until(lambda: "已同步" in window.pose_status.text(), window.pose_status.text)
            self.assertFalse(window.worker.view.arms["arm"].confirmed)
            click("使能")
            self.wait_until(lambda: "确认实机标定" in window.notice_label.text(), window.notice_label.text)
            self.assertFalse(any(cmd == 0x2B for cmd, _ in reopened.sent))
        window.open_page("标定")
        page = window.pages["标定"]
        self.wait_until(page.flash_use.isEnabled, page.flash_status.text)
        T.QTest.mouseClick(page.flash_use, C.Qt.MouseButton.LeftButton)
        self.wait_until(lambda: "H7 Flash" in window.pose_status.text(), window.pose_status.text)
        self.assertCountEqual(archive.list("calibrations"), [calibration, dual_calibration])

    def test_dual_hardware_draws_both_arms_and_marks_unavailable_poses(self):
        archive = Archive(Path(self.enterContext(TemporaryDirectory())))
        save_arm_profile(archive, Scene("arm4", archive), "arm", "single", "0000002A", "COM801")
        device, _ = save_arm_profile(archive, Scene("dual", archive), "left", "left", "0000002A", "COM801")
        board = SimulatedPort(42)
        board.position[0] = .5
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("dual", mode="hardware", page="硬件", archive=archive, restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        viewport = window.viewport
        self.wait_until(lambda: viewport.renderer and not viewport.pixmap().isNull(),
                        lambda: str(window.render_error))
        view = window.worker.view
        model = view.scene.model
        rendered = viewport.renderer.scene
        opaque_bodies = {int(model.geom_bodyid[g.objid]) for g in rendered.geoms[:rendered.ngeom]
                         if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.rgba[3] > 0.}
        for group in ("left", "right"):
            bodies = {int(model.jnt_bodyid[j.id]) for j in view.scene.axes[group]}
            self.assertTrue(bodies & opaque_bodies, group)
        self.assertEqual(window.pose_status.text().count("未连接，显示模型初始姿态"), 2)

        hardware = window.pages["硬件"]
        self.assertEqual((hardware.device.count(), hardware.device.currentData()), (2, device))
        hardware.connect()
        self.wait_until(lambda: "当前连接只读" in hardware.state.text(), hardware.state.text)
        hardware.load()
        self.wait_until(lambda: "左臂 · 已同步" in window.pose_status.text(), window.pose_status.text)
        self.assertIn("右臂 · 未连接，显示模型初始姿态", window.pose_status.text())
        self.assertIsNone(window.worker.view.frames)
        left_axis = view.scene.axes["left"][0].qpos
        self.assertAlmostEqual(window.worker.view.qpos[left_axis], np.deg2rad(.5))

        board.ages_ms = [600, *([3]*6)]
        self.wait_until(lambda: "左臂 · 部分同步 6/7" in window.pose_status.text(), window.pose_status.text)
        board.ages_ms = [600]*7
        self.wait_until(lambda: "左臂 · 反馈过期或无效" in window.pose_status.text(), window.pose_status.text)
        self.assertAlmostEqual(window.worker.view.qpos[left_axis], np.deg2rad(.5))
        board.ages_ms = [3]*7
        self.wait_until(lambda: "左臂 · 已同步" in window.pose_status.text(), window.pose_status.text)
        with patch("control_arm.pages.confirm", return_value=True):
            hardware.confirm()
        self.wait_until(lambda: window.worker.view.arms["left"].confirmed, hardware.state.text)
        window.group_call("set_joint", 0, 1.)
        self.wait_until(lambda: "实体臂需要新鲜反馈" in window.notice_label.text(), window.notice_label.text)
        self.assertFalse(any(cmd == 0x2A for cmd, _ in board.sent))
        window.group_call("disconnect")
        self.wait_until(lambda: "左臂 · 未连接，保留最后有效角" in window.pose_status.text(), window.pose_status.text)
        window.select_ball("right")
        self.wait_until(lambda: hardware.device.count() == 1, hardware.state.text)
        self.assertIsNone(hardware.calib.currentData())

    def test_hardware_window_imports_flash_and_displays_serial_joint_angle(self):
        folder = self.enterContext(TemporaryDirectory())
        board = SimulatedPort(42)
        board.position[0] = .5
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="关节", archive=Archive(Path(folder)),
                        restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        group = "arm"
        joints = window.pages["关节"]
        joints.refresh(window.worker.view, group)
        entry = joints.joint_rows[0]
        self.assertIn("等待实际反馈", entry.values.text())
        self.assertFalse(entry.goal.isEnabled())

        window.open_page("硬件")
        hardware = window.pages["硬件"]
        hardware.port.setEditText("COM801")
        hardware.connect()
        self.wait_until(lambda: hardware.raw.item(0, 1) is not None
                        and hardware.raw.item(0, 1).text() == "0.50", lambda: hardware.state.text())
        self.wait_until(lambda: "H7 Flash" in window.pose_status.text(), window.pose_status.text)
        self.assertIsNone(window.worker.view.arms[group].calibration)
        np.testing.assert_allclose(np.rad2deg(window.worker.view.qpos[:7]), [-69.5, -88., 0., 0., 0., 0., 0.])
        window.open_page("关节")
        self.wait_until(lambda: "电机 0.50°" in entry.values.text(), entry.values.text)
        self.assertFalse(entry.goal.isEnabled())
        window.open_page("硬件")
        window.group_call("register_device", "h7-qt")
        self.wait_until(lambda: hardware.device.currentData() is not None, lambda: hardware.state.text())
        import_button = next(b for b in hardware.findChildren(W.QPushButton)
                             if b.text() == "保存 H7 运动标定")
        self.wait_until(import_button.isEnabled, hardware.state.text)
        with patch.object(W.QInputDialog, "getDouble", return_value=(2., True)):
            T.QTest.mouseClick(import_button, C.Qt.MouseButton.LeftButton)
        self.wait_until(lambda: hardware.calib.currentData() is not None, lambda: hardware.state.text())
        window.open_page("关节")
        self.wait_until(lambda: "电机 0.50°" in entry.values.text(), lambda: entry.values.text())
        self.assertIn("-0.50°", entry.values.text())
        self.assertTrue(all(cmd in (0x32, 0x19) for cmd, _ in board.sent))

    def test_original_h7_window_displays_model_and_reloads_flash_without_board_id(self):
        folder = self.enterContext(TemporaryDirectory())
        board = SimulatedPort(42)
        board.reply_uid = False
        board.position[0] = 2.5
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="硬件", archive=Archive(Path(folder)),
                        restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        hardware = window.pages["硬件"]
        hardware.port.setEditText("COM801")
        hardware.connect()
        self.wait_until(lambda: "0x81 只读" in window.pose_status.text(), window.pose_status.text)
        self.wait_until(lambda: "达妙网页操作" in hardware.state.text(), hardware.state.text)
        np.testing.assert_allclose(np.rad2deg(window.worker.view.qpos[:7]), [-71.5, -88., 0., 0., 0., 0., 0.])
        window.open_page("标定")
        page = window.pages["标定"]
        self.wait_until(page.flash_read.isEnabled, page.flash_status.text)
        self.assertFalse(page.flash_capture.isEnabled())
        self.assertFalse(page.flash_flip.isEnabled())
        T.QTest.mouseClick(page.flash_read, C.Qt.MouseButton.LeftButton)
        self.wait_until(lambda: "已收到板卡回读" in page.flash_status.text(), page.flash_status.text)
        board.enabled[1], board.enabled[6] = 0x0F, 0x0F
        window.open_page("硬件")
        self.wait_until(lambda: hardware.raw.item(1, 5).text() == "CAN 离线", hardware.state.text)
        self.assertEqual(hardware.raw.item(1, 1).text(), "—")
        self.wait_until(lambda: "部分同步 5/7 轴（J2、J7" in window.pose_status.text(), window.pose_status.text)
        self.assertTrue(all(cmd in (0x30, 0x32, 0x19) for cmd, _ in board.sent))

    def test_manual_calibration_locks_zero_and_samples_each_direction_from_the_page(self):
        archive = Archive(Path(self.enterContext(TemporaryDirectory())))
        board = SimulatedPort(42)
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="硬件", archive=archive, restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        hardware = window.pages["硬件"]
        hardware.port.setEditText("COM801")
        hardware.connect()
        self.wait_until(lambda: window.worker.view.arms["arm"].identity == "0000002A", hardware.state.text)
        window.group_call("register_device", "manual-h7")
        self.wait_until(lambda: window.worker.view.arms["arm"].device is not None, hardware.state.text)
        window.navlist.setCurrentRow(PAGES.index("标定"))
        page = window.pages["标定"]

        def click(text):
            control = next(b for b in page.findChildren(W.QPushButton) if b.text() == text)
            self.assertTrue(control.isEnabled(), text)
            page.ensureWidgetVisible(control)
            T.QTest.mouseClick(control, C.Qt.MouseButton.LeftButton)

        click("进入手动标定预览")
        self.wait_until(page.record_zero.isEnabled, window.notice_label.text)
        self.assertFalse(page.direction_box.isEnabled())
        page.preview[0][0].setValue(5.)
        click("确认并记录标定零位")
        self.wait_until(page.direction_box.isEnabled, page.mapping.text)
        self.assertFalse(page.preview_box.isEnabled())
        self.assertFalse(page.save_button.isEnabled())
        self.assertIn("已记录标定零位", page.mapping.text())
        self.assertAlmostEqual(window.worker.view.calibration_draft.q0[0], np.deg2rad(5.))
        page.sample_angle.setValue(3.)
        click("预览正向")
        self.wait_until(lambda: page.preview[0][0].value() == 8., window.notice_label.text)
        click("预览负向")
        self.wait_until(lambda: page.preview[0][0].value() == 2., window.notice_label.text)

        for slot in range(7):
            page.sample_axis.setCurrentIndex(slot)
            self.assertEqual(page.table.currentRow(), slot)
            for sign, name, column in ((1, "采集正向", 2), (-1, "采集负向", 3)):
                change = (3. if slot else -6.) * sign
                board.position[slot] = change
                self.wait_until(lambda: page.table.item(slot, 1).text() == f"{change:.2f}", page.mapping.text)
                click(name)
                self.wait_until(lambda: page.table.item(slot, column).text() == f"{change:+.3f}", page.mapping.text)
            board.position[slot] = 0.
            self.wait_until(lambda: page.table.item(slot, 1).text() == "0.00", page.mapping.text)
            for value, edit in zip(("-60", "60"), page.edits[slot]):
                edit.setText(value)
        self.assertEqual(page.table.item(0, 4).text(), "-1 × 2")
        self.assertIn("七轴方向已核验", page.mapping.text())
        page.margin.setText("2")
        click("保存完整标定")
        self.wait_until(lambda: "已保存标定" in window.notice_label.text(), window.notice_label.text)
        self.assertIsNone(window.worker.view.calibration_draft)
        self.assertEqual(window.worker.view.arms["arm"].calibration.direction, (-1, 1, 1, 1, 1, 1, 1))
        self.assertTrue(all(cmd in (0x32, 0x19) for cmd, _ in board.sent))

    def test_single_arm_hardware_pso_uses_dragged_manual_target(self):
        archive = Archive(Path(self.enterContext(TemporaryDirectory())))
        scene = Scene("arm4", archive)
        _, calibration = save_arm_profile(archive, scene, "arm", "h7-com11", "0000002A", "COM11")
        board = SimulatedPort(42)
        board.position[:] = [12., -24., 5., 30., 0., 8., 0.]
        self.enterContext(patch("serial.Serial", return_value=board))
        window = Window("arm4", mode="hardware", page="硬件", archive=archive, restore_workspace=False)
        self.addCleanup(window.close)
        window.show()
        hardware, page, viewport = window.pages["硬件"], window.pages["空间"], window.viewport

        def arm():
            return window.worker.view.arms["arm"]

        def click(on_page, text):
            button = next(b for b in on_page.findChildren(W.QPushButton) if b.text() == text)
            T.QTest.mouseClick(button, C.Qt.MouseButton.LeftButton)

        self.assertIsNone(arm().manual)
        click(hardware, "连接并读取反馈")
        self.wait_until(lambda: "当前连接只读" in hardware.state.text(), hardware.state.text)
        click(hardware, "加载")
        self.wait_until(lambda: arm().manual is not None and arm().tcp is not None, hardware.state.text)
        anchor = np.array(arm().tcp)
        np.testing.assert_allclose(arm().manual.xyz, anchor)
        self.assertEqual(arm().calibration.ref, calibration)
        with patch("control_arm.pages.confirm", return_value=True):
            click(hardware, "确认本次零位")
            self.wait_until(lambda: arm().confirmed, hardware.state.text)
            click(hardware, "使能")
        self.wait_until(lambda: len(arm().raw) == 7 and all(st.state == 1 for st in arm().raw),
                        hardware.state.text)
        window.open_page("空间")
        self.wait_until(lambda: "Ctrl＋右键" in page.target_help.text() and viewport.renderer is not None,
                        page.target_help.text)
        self.assertEqual(page.source.currentData(), "manual")
        self.assertIn("目标球", page.source.currentText())
        self.assertEqual(page.source.findData("ball"), -1)
        mouse, keys = C.Qt.MouseButton, C.Qt.KeyboardModifier

        def drag(button, modifiers, dx, dy):
            start = pixel_at(viewport, np.array(arm().manual.xyz))
            end = start + C.QPoint(dx, dy)
            T.QTest.mousePress(viewport, button, modifiers, start)
            move_drag(viewport, end, button, modifiers)
            T.QTest.mouseRelease(viewport, button, modifiers, end)

        T.QTest.mouseDClick(viewport, mouse.LeftButton, pos=pixel_at(viewport, anchor))
        self.assertEqual(viewport.selected_ball, "arm")
        drag(mouse.RightButton, keys.ControlModifier | keys.ShiftModifier, 9, 0)
        self.wait_until(lambda: np.linalg.norm(np.subtract(arm().manual.xyz, anchor)) > .012,
                        lambda: str(arm().manual))
        target = arm().manual.xyz
        self.wait_until(lambda: np.allclose([w.value() for w in page.xyz], target, atol=.0001),
                        page.position.text)
        self.assertEqual(arm().owner, "空闲")
        self.assertFalse(any(cmd == 0x2A for cmd, _ in board.sent))

        click(page, "开始跟踪")
        self.wait_until(lambda: any(cmd == 0x2A and body[0] == 0x7F for cmd, body in board.sent)
                        and np.linalg.norm(np.subtract(arm().tcp, target)) < .009,
                        lambda: arm().status)
        before = tuple(board.position)
        window.drag_axis.setCurrentText("XY")
        drag(mouse.LeftButton, keys.ControlModifier, -9, -3)
        self.wait_until(lambda: np.linalg.norm(np.subtract(arm().manual.xyz, target)) > .012
                        and np.linalg.norm(np.subtract(board.position, before)) > .15,
                        lambda: arm().status)
        self.assertEqual(arm().owner, "PSO")

        board.ages_ms[:] = [900]*7
        self.wait_until(lambda: arm().owner == "空闲" and arm().tcp is None, lambda: arm().status)
        frozen = arm().manual.xyz
        drag(mouse.LeftButton, keys.ControlModifier, 10, 3)
        self.wait_until(lambda: "等待姿态同步" in page.target_help.text(), page.target_help.text)
        self.assertEqual(arm().manual.xyz, frozen)
        board.ages_ms[:] = [3]*7
        self.wait_until(lambda: arm().tcp is not None, lambda: arm().status)
        before = sum(cmd == 0x2A for cmd, _ in board.sent)
        T.QTest.qWait(175)
        self.assertEqual(arm().owner, "空闲")
        self.assertEqual(sum(cmd == 0x2A for cmd, _ in board.sent), before)
        click(page, "开始跟踪")
        self.wait_until(lambda: arm().owner == "PSO"
                        and sum(cmd == 0x2A for cmd, _ in board.sent) > before,
                        lambda: arm().status)
        click(page, "停止")
        self.wait_until(lambda: arm().owner == "空闲", lambda: arm().status)

    def test_start_pso_and_drag_both_arms_to_reachable_targets(self):
        folder = self.enterContext(TemporaryDirectory())
        window = Window("dual", page=PAGES[2], archive=Archive(Path(folder)), restore_workspace=False)
        window.show()
        self.addCleanup(window.close)
        viewport = window.viewport
        page = window.pages[PAGES[2]]
        start_button = next(button for button in page.findChildren(W.QPushButton)
                            if button.text() == "开始跟踪")
        self.assertIn("Ctrl＋右键", page.target_help.text())
        self.assertTrue(page.target_help.isVisible())
        window.drag_axis.setCurrentText("XY")
        for group in ("left", "right"):
            with self.subTest(group=group):
                window.arm.setCurrentIndex(window.arm.findData(group))
                window.select_arm()

                def arm():
                    return window.worker.view.arms[group]

                self.wait_until(lambda: viewport.renderer and viewport.group == group
                                and not viewport.pixmap().isNull(), lambda: str(window.render_error))
                if group == "left":
                    T.QTest.mouseClick(start_button, C.Qt.MouseButton.LeftButton)
                    self.wait_until(lambda: "已到达" in arm().status, lambda: arm().status)
                else:
                    index = page.source.findData("ball")
                    page.source.setCurrentIndex(index)
                    page.source.activated.emit(index)
                    self.wait_until(lambda: arm().source == "ball", lambda: arm().source)
                initial = arm()
                anchor = np.asarray(initial.manual.xyz)
                distance = .095 if group == "left" else .06
                press, dest = pixel_at(viewport, anchor), pixel_at(viewport, anchor + [distance, 0., 0.])
                button, modifiers = C.Qt.MouseButton.LeftButton, C.Qt.KeyboardModifier.ControlModifier
                T.QTest.mousePress(viewport, button, modifiers, press)
                if group == "left":
                    # Send a moving target while the button stays down.
                    for i in range(1, 33):
                        move_drag(viewport, press + (dest-press)*(i/32), button, modifiers)
                        sleep(.045)
                        W.QApplication.processEvents()
                    self.assertGreater(np.linalg.norm(np.subtract(arm().tcp, anchor)), .010)
                else:
                    move_drag(viewport, dest, button, modifiers)
                T.QTest.mouseRelease(viewport, button, modifiers, dest)
                self.wait_until(lambda: np.linalg.norm(np.subtract(arm().manual.xyz, anchor)) > .025,
                                lambda: f"{arm().status}, target={arm().manual.xyz}")
                if group == "right":
                    T.QTest.mouseClick(start_button, C.Qt.MouseButton.LeftButton)
                self.wait_until(lambda: "已到达" in arm().status and
                                np.linalg.norm(np.subtract(arm().tcp, anchor)) > .025,
                                lambda: f"{arm().status}, metrics={arm().metrics}")
                self.assertGreater(np.max(abs(np.subtract(arm().actual, initial.actual))), .03)
                self.assertLess(np.linalg.norm(np.subtract(arm().tcp, arm().target.xyz)), .010)
                window.group_call("stop")

    def test_perspective_ball_drag_and_native_rotation(self):
        folder = self.enterContext(TemporaryDirectory())
        window = Window("dual", page=PAGES[2], archive=Archive(Path(folder)), restore_workspace=False)
        window.show()
        self.addCleanup(window.close)
        viewport = window.viewport
        self.wait_until(lambda: viewport.renderer and not viewport.pixmap().isNull(),
                        lambda: str(window.render_error))

        def target():
            return window.worker.view.arms["right"].manual

        mouse, keys = C.Qt.MouseButton, C.Qt.KeyboardModifier
        T.QTest.mouseDClick(viewport, mouse.LeftButton, pos=pixel_at(viewport, target().xyz))
        self.assertEqual(window.group, "right")

        def drag(button, mods, dx, dy):
            start = pixel_at(viewport, target().xyz)
            end = start + C.QPoint(dx, dy)
            T.QTest.mousePress(viewport, button, mods, start)
            move_drag(viewport, end, button, mods)
            T.QTest.mouseRelease(viewport, button, mods, end)

        before = np.asarray(target().xyz)
        drag(mouse.RightButton, keys.ControlModifier | keys.ShiftModifier, 10, -8)
        self.wait_until(lambda: np.linalg.norm(target().xyz-before) > .002, lambda: str(target().xyz))
        horizontal = np.asarray(target().xyz)
        self.assertAlmostEqual(horizontal[2], before[2], places=7)
        self.assertLess(np.linalg.norm(horizontal-before), .075)
        drag(mouse.RightButton, keys.ControlModifier, 0, -10)
        self.wait_until(lambda: abs(target().xyz[2]-horizontal[2]) > .002, lambda: str(target().xyz))
        np.testing.assert_allclose(target().xyz[:2], horizontal[:2], atol=1e-7)

        point = target().xyz
        window.group_call("set_target", point, (1., 0., 0., 0.))
        self.wait_until(lambda: viewport._can_rotate_target(), lambda: str(target()))
        drag(mouse.LeftButton, keys.ControlModifier, 14, 10)
        self.wait_until(lambda: target().quaternion != (1., 0., 0., 0.), lambda: str(target()))
        np.testing.assert_array_equal(target().xyz, point)

        # A nearly edge-on view used to amplify a 12-pixel XY drag.
        viewport.camera.elevation = .1
        viewport.draw(window.worker.view)
        window.drag_axis.setCurrentText("XY")
        drag(mouse.LeftButton, keys.ControlModifier, 12, 10)
        self.wait_until(lambda: target().xyz != point, lambda: str(target()))
        shift = np.subtract(target().xyz, point)
        self.assertEqual(shift[2], 0.)
        self.assertLess(np.linalg.norm(shift), .09)

    def test_stereo_guides_second_selection_and_clears_closed_frame(self):
        page = VisionPage(SimpleNamespace(call=lambda *args, **kwargs: None))
        page.resize(720, 480)
        page.show()
        self.addCleanup(page.close)
        rgb = np.zeros((160, 240, 3), dtype=np.uint8)
        view = SimpleNamespace(session="stereo", preview_group=None)
        left = {"bbox_xyxy_px": [24, 26, 64, 60], "track_id": 4, "detection_confidence": .58}
        right = {"bbox_xyxy_px": [18, 26, 58, 60], "track_id": 5, "detection_confidence": .765}
        other = {"bbox_xyxy_px": [110, 26, 150, 60], "track_id": 8, "detection_confidence": .91}
        rows = ([left, other], [right])
        packet = {"valid": True, "position_world_m": [1.01, -.02, .6], "left": left, "right": right,
                  "confidence": {"detection_pair_min": .58, "localization_probability": None}}
        stereo = SimpleNamespace(session=view.session, paused=False,
                                 view=VisionView(7, (rgb, rgb), rows, packet, "VALID",
                                                 np.hypot(.01, .02), (1., 0., .6)),
                                 selection=None, close=lambda: None)
        page.stereo = stereo
        page.refresh(view, "left")
        W.QApplication.processEvents()
        self.assertEqual(page.left.x(), page.right.x())
        self.assertGreater(page.right.y(), page.left.y() + page.left.height())
        self.assertEqual(page.left.pixmap().width(), page.left.width())
        self.assertEqual(page.truth.text(), "1.0000, 0.0000, 0.6000")
        self.assertEqual(page.estimate.text(), "1.0100, -0.0200, 0.6000")
        self.assertEqual(page.norm.text(), "22.4")
        self.assertEqual(page.confidence.text(), "左目 58.0% · 右目 76.5% · 双目最低 58.0%")
        self.assertEqual(page.left.canvas.toImage().pixelColor(24, 42), G.QColor("#31e6ff"))
        self.assertEqual(page.right.canvas.toImage().pixelColor(18, 42), G.QColor("#31e6ff"))
        self.assertEqual(page.left.canvas.toImage().pixelColor(110, 42), G.QColor("black"))

        def drag(image, button):
            T.QTest.mousePress(image, button, pos=C.QPoint(40, 40))
            T.QTest.mouseMove(image, C.QPoint(80, 80))
            T.QTest.mouseRelease(image, button, pos=C.QPoint(80, 80))

        drag(page.left, C.Qt.MouseButton.RightButton)
        self.assertIsNone(page.frozen)
        drag(page.left, C.Qt.MouseButton.LeftButton)
        stereo.view = VisionView(8, (rgb, rgb), ([], []), None, "等待框选",
                                 truth_world_m=(2., 0., .6))
        page.refresh(view, "left")
        self.assertTrue(stereo.paused)
        self.assertIn("右目", page.message.text())
        self.assertEqual(page.frame, 7)
        self.assertEqual(page.truth.text(), "1.0000, 0.0000, 0.6000")
        self.assertIn("双目最低 58.0%", page.confidence.text())
        self.assertEqual(page.left.canvas.toImage().pixelColor(24, 42), G.QColor("#31e6ff"))
        drag(page.right, C.Qt.MouseButton.LeftButton)
        self.assertEqual(stereo.selection[2], 7)
        stereo.view = VisionView(7, (rgb, rgb), rows, None, "NO_UNAMBIGUOUS_PAIR")
        page.refresh(view, "left")
        self.assertIn("重新框选", page.message.text())
        self.assertEqual(page.confidence.text(), "—")
        self.assertEqual(page.left.canvas.toImage().pixelColor(24, 42), G.QColor("#f9d85b"))
        page.stop()
        self.assertIsNone(page.left.original)
        self.assertEqual(page.left.text(), "左目 RGB")
        self.assertEqual(page.norm.text(), "—")
        self.assertEqual(page.confidence.text(), "—")

    def test_drag_yellow_ball_in_3d_keeps_arm_targets_separate(self):
        folder = self.enterContext(TemporaryDirectory())
        window = Window("dual", page=PAGES[5], archive=Archive(Path(folder)), restore_workspace=False)
        window.show()
        self.addCleanup(window.close)
        viewport = window.viewport
        self.wait_until(lambda: viewport.renderer and not viewport.pixmap().isNull(),
                        lambda: str(window.render_error))
        before = window.worker.view
        marker = before.scene.stereo_mocap
        ball = before.mocap[marker]
        start = pixel_at(viewport, ball)
        self.assertTrue(viewport.rect().contains(start))
        self.assertTrue(viewport.rect().contains(pixel_at(viewport, viewport.render_data.camera("left").xpos)))
        self.assertGreater(viewport.render_data.geom("stereo_ball").xpos[0], 1.)
        mouse, keys = C.Qt.MouseButton, C.Qt.KeyboardModifier
        end = start + C.QPoint(16, -4)
        modifiers = keys.ControlModifier | keys.ShiftModifier
        T.QTest.mousePress(viewport, mouse.RightButton, modifiers, start)
        move_drag(viewport, end, mouse.RightButton, modifiers)
        T.QTest.mouseRelease(viewport, mouse.RightButton, modifiers, end)
        self.wait_until(lambda: np.linalg.norm(window.worker.view.mocap[marker]-ball) > .003,
                        lambda: str(window.worker.view.mocap[marker]))
        after = window.worker.view
        self.assertAlmostEqual(after.mocap[marker, 2], ball[2], places=7)
        for group in before.arms:
            self.assertEqual(after.arms[group].manual, before.arms[group].manual)
