"""Offscreen Qt acceptance for the PSO and stereo controls."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest

import numpy as np
from PySide6 import QtCore as C, QtTest as T, QtWidgets as W

from control_arm.app import PAGES, Window
from control_arm.pages import VisionPage
from control_arm.records import Archive
from control_arm.vision import VisionView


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

    def test_start_pso_and_drag_both_arms_to_reachable_targets(self):
        folder = self.enterContext(TemporaryDirectory())
        window = Window("dual", page=PAGES[2], archive=Archive(Path(folder)), restore_workspace=False)
        window.show()
        self.addCleanup(window.close)
        viewport = window.viewport
        page = window.pages[PAGES[2]]
        start_button = next(button for button in page.findChildren(W.QPushButton)
                            if button.text() == "开始跟踪")
        self.assertIn("Ctrl＋鼠标左键", page.target_help.text())
        self.assertTrue(page.target_help.isVisible())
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
                press, dest = pixel_at(viewport, anchor), pixel_at(viewport, anchor + [.06, 0., 0.])
                T.QTest.mousePress(viewport, C.Qt.MouseButton.LeftButton,
                                   C.Qt.KeyboardModifier.ControlModifier, press)
                T.QTest.mouseMove(viewport, dest)
                T.QTest.mouseRelease(viewport, C.Qt.MouseButton.LeftButton,
                                     C.Qt.KeyboardModifier.ControlModifier, dest)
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

    def test_stereo_guides_second_selection_and_clears_closed_frame(self):
        page = VisionPage(SimpleNamespace(call=lambda *args, **kwargs: None))
        page.resize(720, 480)
        page.show()
        self.addCleanup(page.close)
        rgb = np.zeros((160, 240, 3), dtype=np.uint8)
        view = SimpleNamespace(qpos=None, scene=SimpleNamespace(name="dual"))
        stereo = SimpleNamespace(paused=False, view=VisionView(7, (rgb, rgb), ([], []),
                                                              None, "等待框选"),
                                 selection=None, close=lambda: None)
        page.stereo = stereo
        page.refresh(view, "left")

        def drag(image, button):
            T.QTest.mousePress(image, button, pos=C.QPoint(40, 40))
            T.QTest.mouseMove(image, C.QPoint(80, 80))
            T.QTest.mouseRelease(image, button, pos=C.QPoint(80, 80))

        drag(page.left, C.Qt.MouseButton.RightButton)
        self.assertIsNone(page.frozen)
        drag(page.left, C.Qt.MouseButton.LeftButton)
        stereo.view = VisionView(8, (rgb, rgb), ([], []), None, "等待框选")
        page.refresh(view, "left")
        self.assertTrue(stereo.paused)
        self.assertIn("右目", page.message.text())
        self.assertEqual(page.frame, 7)
        drag(page.right, C.Qt.MouseButton.LeftButton)
        self.assertEqual(stereo.selection[2], 7)
        stereo.view = VisionView(8, (rgb, rgb), ([], []), None, "NO_UNAMBIGUOUS_PAIR")
        page.refresh(view, "left")
        self.assertIn("重新框选", page.message.text())
        page.stop()
        self.assertIsNone(page.left.original)
        self.assertEqual(page.left.text(), "左目 RGB")
