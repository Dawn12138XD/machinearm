"""Control2 simulation through the spatial page with no attached devices."""
from concurrent.futures import Future
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from control2.joint_app import JointWindow
from control2.spatial_app import ARRIVAL_DISTANCE, ARRIVAL_SPEED, ARRIVAL_TIME, POSITION_ACCEPT
from control_arm.records import Archive


class TestSpatialSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        work = self.enterContext(TemporaryDirectory())
        self.ports = self.enterContext(patch("control2.joint_app.ports", return_value=[]))
        self.link = self.enterContext(patch("control2.joint_app.H7Link"))
        self.window = JointWindow(Archive(Path(work)), "dual", spatial=True)
        self.addCleanup(self.window.close)
        self.window.timer.stop()
        self.page = self.window.spatial
        self.sim = self.page.simulation

    def target(self, offset=.1):
        qpos = self.sim.data.qpos.copy()
        joint = self.window.scene.axes[self.window.group][0]
        qpos[joint.qpos] += offset
        return self.page.position(qpos)

    def test_home_button_returns_to_scene_joint_angles(self):
        joint = self.window.scene.axes[self.window.group][0]
        self.sim.data.qpos[joint.qpos] += .1
        self.page.home_button.click()
        job = self.page.job
        indices = [axis.qpos for axis in job.axes]
        np.testing.assert_array_equal(self.page.future.result()[0], job.scene.default_q[indices])
        self.page.set_point(self.target(.2))
        for _ in range(100):
            self.page.update_simulation(.05)
            if self.page.future is None:
                break
        self.assertEqual(self.page.status.text(), "仿真下垂归位完成")
        self.link.assert_not_called()

    def test_joint_tab_home_button_uses_shared_execution(self):
        self.window.tabs.setTabEnabled(0, True)
        self.window.tabs.setCurrentIndex(0)
        self.window.home_button.click()
        self.assertIs(self.window.tabs.currentWidget(), self.page)
        self.assertTrue(self.page.returning_home)

    def test_home_outside_bounds_does_not_start(self):
        joint = self.window.scene.axes[self.window.group][0]
        self.sim.data.qpos[joint.qpos] = .1
        self.sim.bounds[joint.key] = (.05, .2)
        self.page.home_button.click()
        self.assertIn(joint.key, self.page.status.text())
        self.assertIn("超出有效限位", self.page.status.text())
        self.assertIsNone(self.page.future)
        self.assertIsNone(self.sim.curve)

    def test_rejected_spatial_plan_releases_without_hold(self):
        control = Mock()
        self.page.check_arrival(
            control, SimpleNamespace(status="目标未执行，请调整后重试 · 碰撞", motion_idle=True), None)
        control.release_spatial.assert_called_once_with()
        control.hold.assert_not_called()
        self.assertIn("目标未执行", self.page.status.text())

    def test_actual_physics_arrival_and_latched_target(self):
        target = self.target()
        before = self.sim.data.qpos.copy()
        self.page.set_point(target)
        self.page.start()
        job = self.page.job
        self.assertEqual(len(job.axes), 7)
        _, residual, *_ = self.page.future.result(timeout=3)
        self.assertLessEqual(residual, POSITION_ACCEPT)
        np.testing.assert_array_equal(self.sim.data.qpos, before)
        self.page.update_simulation(.05)
        self.assertIsNotNone(self.sim.curve)
        np.testing.assert_array_equal(self.page.job.target.xyz, job.target.xyz)
        self.assertGreater(np.linalg.norm(self.sim.reference - self.sim.data.qpos), 0.)
        started = None
        for _ in range(100):
            self.page.update_simulation(.05)
            if self.page.arrived is not None:
                started = self.page.arrived
            if self.page.sim_settled:
                break
        self.assertIn("仿真执行完成", self.page.status.text())
        self.assertIsNotNone(started)
        self.assertGreaterEqual(self.sim.data.time - started, ARRIVAL_TIME)
        self.assertLessEqual(np.linalg.norm(self.page.position(self.sim.data.qpos) - target), ARRIVAL_DISTANCE)
        self.assertLessEqual(max(abs(self.sim.data.qvel[j.dof]) for j in job.axes), ARRIVAL_SPEED)
        self.assertIsNotNone(self.page.future)
        new_target = self.target(.2)
        self.page.set_point(new_target)
        self.page.update_simulation(.05)
        self.page.future.result(timeout=3)
        self.page.update_simulation(.05)
        self.assertIsNotNone(self.sim.curve)
        np.testing.assert_allclose(self.page.job.target.xyz, new_target)
        self.ports.assert_not_called()
        self.link.assert_not_called()

    def test_long_reachable_move_recovers_from_large_pso_residual(self):
        # This FK point gave the original seeded swarm a 30.7 mm residual.
        qpos = self.sim.data.qpos.copy()
        axes = [j for j in self.window.scene.axes[self.window.group] if not self.page.preview_joint(j)]
        qpos[[joint.qpos for joint in axes]] = [-.9224, -1.092, -.7886, -.0187, -.3652, .6363, .841]
        target = self.page.position(qpos)
        before = self.page.position(self.sim.data.qpos)
        rng = np.random.get_state()
        try:
            np.random.seed(12)
            self.page.set_point(target)
            self.page.start_button.click()
            _, residual, *_ = self.page.future.result(timeout=3)
        finally:
            np.random.set_state(rng)
        self.assertLessEqual(residual, POSITION_ACCEPT)
        self.page.update_simulation(.05)
        self.assertIsNotNone(self.sim.curve)
        for _ in range(240):
            self.page.update_simulation(.05)
            if self.page.sim_settled:
                break
        actual = self.page.position(self.sim.data.qpos)
        self.assertIn("仿真执行完成", self.page.status.text())
        self.assertGreater(np.linalg.norm(actual - before), .5)
        self.assertLessEqual(np.linalg.norm(actual - target), ARRIVAL_DISTANCE)

    def test_outside_reach_tracks_boundary(self):
        target = self.page.position(self.sim.reference) + [0., .15, 0.]
        self.page.set_point(target)
        self.page.start_button.click()
        self.page.future.result(timeout=3)
        for _ in range(240):
            self.page.update_simulation(.05)
            if self.page.sim_settled:
                break
        self.assertIn("已跟踪至可达边界", self.page.status.text())
        self.assertIsNotNone(self.page.future)

    def test_hardware_excess_applies_to_candidate_and_arrival(self):
        scene = self.window.scene
        axes = tuple(j for j in scene.axes[self.window.group] if not self.page.preview_joint(j))
        keys = tuple(j.key for j in axes)
        indices = [j.qpos for j in axes]
        qpos = self.sim.data.qpos.copy()
        lower, upper = np.array([self.sim.bounds[key] for key in keys]).T
        self.page.set_point(self.page.position(qpos) + [0., .025, 0.])
        self.window.simulated = False
        self.page.absent_group = None
        with (
            patch("control2.spatial_app.reach_sphere") as reach,
            patch("control2.spatial_app.solve_point", return_value=(qpos[indices], .025)),
        ):
            reach.return_value.excess.return_value = .020
            self.page.launch(axes, qpos, lower, upper, ())
            self.page.future.result(timeout=3)
        with self.assertRaisesRegex(ValueError, "逆解残差"):
            self.page.checked_result(qpos, indices)
        control = Mock()
        state = SimpleNamespace(position_keys=keys, status="", motion_idle=True,
                                joints={key: SimpleNamespace(velocity=0.) for key in keys})
        self.page.submit_result(control, state, qpos)
        control.spatial_target.assert_called_once()
        self.assertIsNotNone(self.page.started)
        state.feedback_at = self.page.started
        self.page.check_arrival(control, state, qpos)
        state.feedback_at += ARRIVAL_TIME + .001
        self.page.check_arrival(control, state, qpos)
        self.assertIn("已执行至可达边界", self.page.status.text())
        control.release_spatial.assert_called_once()
        self.link.assert_not_called()

    def test_stop_freezes_reference_at_actual_pose(self):
        self.page.set_point(self.target())
        self.page.start()
        self.page.future.result(timeout=3)
        self.page.update_simulation(.05)
        for _ in range(5):
            self.page.update_simulation(.05)
        actual = self.sim.data.qpos.copy()
        self.page.stop()
        self.assertIsNone(self.sim.curve)
        self.assertIsNone(self.page.future)
        np.testing.assert_allclose(self.sim.reference, actual, atol=1e-7)
        self.page.update_simulation(.05)
        np.testing.assert_allclose(self.sim.reference, actual, atol=1e-7)
        self.link.assert_not_called()

    def test_mode_change_cancels_old_job_and_requires_safe_release(self):
        late = Future()
        late.set_running_or_notify_cancel()
        with patch.object(self.page.pool, "submit", return_value=late):
            self.page.set_point(self.target())
            self.page.start()
        job = self.page.job
        self.window.mode_choice.setCurrentIndex(1)
        self.assertTrue(job.cancel.is_set())
        late.set_result((np.zeros(len(job.axes)), 0.))
        self.assertFalse(self.window.simulated)
        self.assertIsNone(self.page.future)
        self.assertIsNone(self.page.simulation)

        entry = self.window.links[self.window.group]
        entry.link = Mock(read=Mock(status="已连接", sample=None))
        entry.port = Mock(name="port")
        entry.port.name = "COM_TEST"
        entry.control.attempted.add(0)
        self.window.mode_choice.setCurrentIndex(0)
        self.assertFalse(self.window.simulated)
        entry.link.close.assert_not_called()
        entry.control.attempted.clear()
        entry.control.disable_verified = True
        link = entry.link
        self.window.mode_choice.setCurrentIndex(0)
        self.assertTrue(self.window.simulated)
        link.close.assert_called_once()
        self.link.assert_not_called()


    def test_collision_rejects_goal_and_pause_does_not_accumulate(self):
        self.page.set_point(self.target())
        self.page.start()
        self.page.future.result(timeout=3)
        with patch.object(self.sim.scene, "collision", return_value=True):
            self.page.update_simulation(.05)
        self.assertIn("末点校验失败", self.page.status.text())
        self.assertIsNone(self.sim.curve)
        self.assertIsNotNone(self.page.future)
        now = self.sim.data.time
        self.assertFalse(self.page.arrival(True, now))
        self.assertFalse(self.page.arrival(True, now))
        self.assertTrue(self.page.arrival(True, now + ARRIVAL_TIME + .001))
        self.link.assert_not_called()
