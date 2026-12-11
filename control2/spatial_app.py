"""Control2 XYZ page. Qt owns edits and feedback; PSO uses private MuJoCo data."""
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from time import monotonic

import mujoco as mj
import numpy as np
from PySide6 import QtCore as C, QtWidgets as W

from control_arm.spatial import IKJob, POSITION_ACCEPT, SOLVE_BUDGET, LIVE_TARGET_STEP, TARGET_STEP, Target, reach_sphere, solve

from .scene_view import CalibrationViewport, highlight

ARRIVAL_DISTANCE = .010  # m
ARRIVAL_SPEED = .07  # model rad/s
HOME_TOLERANCE = np.radians(1.)  # rad per participating joint
ARRIVAL_TIME = .25  # seconds of fresh feedback
EXECUTION_TIMEOUT = 90.  # seconds


def solve_point(job):
    """Run the shared solver and reject results returned after its execution budget."""
    started = monotonic()
    result = solve(job)
    if monotonic() - started > SOLVE_BUDGET:
        raise ValueError(f"PSO 求解超时 · 残差 {result[1]:.4f} m")
    return result


class PointViewport(CalibrationViewport):
    """Pick the visible target and project drag displacement onto world XY or Z."""
    pointMoved = C.Signal(object)
    point_drag = None
    point = None

    def _manual_target(self, group, view=None):
        # Draw via the standard marker path, while this viewport owns picking.
        return super()._manual_target(group, view) if view is not None else None

    def mousePressEvent(self, event):
        modes = {C.Qt.KeyboardModifier.ControlModifier: "XY",
                 C.Qt.KeyboardModifier.ShiftModifier: "Z"}
        mode = modes.get(event.modifiers())
        if self.point is not None and self.renderer and mode and event.button() == C.Qt.MouseButton.LeftButton:
            origin, ray = self._ray(event.position())
            offset = self.point - origin
            depth = np.dot(ray, offset)
            if depth > 0 and np.linalg.norm(offset - depth * ray) <= .022:
                anchor = self.point.copy()
                self.point_drag = (mode, anchor, self.project(event.position(), mode, anchor))
                return
        super().mousePressEvent(event)

    def project(self, pixel, mode, anchor):
        previous = self.drag_axis
        try:
            self.drag_axis = mode
            return self._intersection(pixel, anchor)
        finally:
            self.drag_axis = previous

    def mouseMoveEvent(self, event):
        if self.point_drag is None:
            return super().mouseMoveEvent(event)
        mode, anchor, start = self.point_drag
        current = self.project(event.position(), mode, anchor)
        if start is not None and current is not None:
            self.pointMoved.emit(anchor + (current - start))

    def mouseReleaseEvent(self, event):
        if self.point_drag is not None and event.button() == C.Qt.MouseButton.LeftButton:
            self.point_drag = None
            return
        super().mouseReleaseEvent(event)


class SpatialPage(W.QWidget):
    """Edit world metres, submit a checked model-degree goal, and track measured arrival."""
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.future = self.context = self.arrived = None
        self.returning_home = False
        self.fixed_pose = None
        self.started = None
        self.sim_settled = False
        self.xyz = None
        self.simulation = None
        self.sim_error = None
        self.hardware_excess = 0.  # m beyond the model's geometric reach
        self.last_sim_pose = None
        form = W.QFormLayout(self)
        self.tcp = W.QLabel()
        form.addRow("TCP", self.tcp)
        self.other_absent = W.QCheckBox("另一臂实体未安装")
        form.addRow(self.other_absent)
        self.fields = [W.QLineEdit() for _ in range(3)]
        for axis, field in zip("XYZ", self.fields):
            form.addRow(f"{axis} (m)", field)
            field.editingFinished.connect(self.commit)
        self.start_button = W.QPushButton("开始执行", objectName="primary")
        self.start_button.clicked.connect(self.start)
        form.addRow(self.start_button)
        self.home_button = W.QPushButton("下垂归位")
        self.home_button.clicked.connect(self.return_home)
        form.addRow(self.home_button)
        stop = W.QPushButton("停止执行")
        stop.clicked.connect(lambda: self.stop())
        form.addRow(stop)
        self.status = W.QLabel(wordWrap=True)
        self.feedback = W.QLabel(wordWrap=True)
        self.feedback_rows = {}
        self.feedback_scroll = W.QScrollArea(widgetResizable=True)
        form.addRow(self.status)
        form.addRow(self.feedback)
        form.addRow(self.feedback_scroll)
        window.viewport.pointMoved.connect(self.set_point)

    def reset(self):
        window = self.window
        self.start_button.setText("开始跟踪" if window.simulated else "开始执行")
        self.other_absent.setChecked(False)
        self.other_absent.setVisible(not window.simulated and window.scene.builtin
                                     and window.scene.name == "dual")
        self.key = next(iter(window.scene.tcps[window.group]), None)
        self.tcp.setText(self.key or "未配置")
        self.xyz = None
        self.status.clear()
        self.feedback.clear()
        panel = W.QWidget()
        rows = W.QFormLayout(panel)
        self.feedback_rows = {}
        for joint in window.scene.axes[window.group]:
            row = W.QHBoxLayout()
            slider = W.QSlider(C.Qt.Orientation.Horizontal)
            slider.setEnabled(False)
            text = W.QLabel()
            text.setMinimumWidth(155)
            row.addWidget(slider, 1)
            row.addWidget(text)
            rows.addRow(joint.key, row)
            self.feedback_rows[joint.key] = slider, text
        self.feedback_scroll.setWidget(panel)
        self.window.viewport.point_drag = None
        if self.key:
            self.set_point(self.position(window.view().qpos))
        else:
            for field in self.fields:
                field.clear()

    def position(self, qpos):
        scene = self.window.scene
        data = mj.MjData(scene.model)
        data.qpos[:] = qpos
        mj.mj_forward(scene.model, data)
        return scene.pose(data, self.key)[:3, 3].copy()

    def set_point(self, xyz):
        if np.all(np.isfinite(xyz)):
            self.xyz = np.asarray(xyz).copy()
            for field, value in zip(self.fields, xyz):
                field.setText(format(value, ".12g"))
                field.setStyleSheet("")

    def commit(self):
        values = []
        for field in self.fields:
            try:
                value = float(field.text())
            except ValueError:
                value = float("nan")
            field.setStyleSheet("" if np.isfinite(value) else "border: 1px solid #d44")
            values.append(value)
        if not np.all(np.isfinite(values)):
            self.status.setText("请输入三个有限的 XYZ 数值")
            return False
        self.xyz = np.array(values)
        return True

    def validated(self, snapshots, *, absent=None):
        window = self.window
        for group, snapshot in snapshots.items():
            if group == absent:
                continue
            if snapshot.feedback_at is None or monotonic() - snapshot.feedback_at > .2:
                raise ValueError(f"{group} 缺少新鲜反馈")
            for joint in window.scene.axes[group]:
                if self.preview_joint(joint):
                    continue
                axis = snapshot.joints[joint.key]
                if (not axis.fresh or axis.actual is None or not np.isfinite(axis.actual)
                        or not axis.bounds[0] <= axis.actual <= axis.bounds[1]):
                    raise ValueError(f"{joint.key} 反馈无效或越界")
                if (group != window.group or self.started is None) and (
                        axis.velocity is None or not np.isfinite(axis.velocity) or abs(axis.velocity) > ARRIVAL_SPEED):
                    raise ValueError(f"{group} 尚未停稳")
            if group != window.group and not snapshot.motion_idle:
                raise ValueError(f"{group} 尚有运动目标")
        return window.view(snapshots).qpos

    def preview_joint(self, joint):
        return (self.window.scene.builtin and joint.motor is None
                and joint.key.removeprefix(joint.group + "_") == "joint8")

    def return_home(self):
        """Queue scene Home for the selected arm through the spatial trajectory checks."""
        if self.window.simulated and self.sim_settled and self.future is not None:
            self.finish("准备下垂归位")
        self.start(home=True)

    def start(self, *, home=False):
        if self.future is not None or (not home and not self.commit()):
            return
        w = self.window
        try:
            if not self.key:
                raise ValueError("当前控制组缺少 TCP")
            axes = tuple(j for j in w.scene.axes[w.group] if not self.preview_joint(j))
            if not axes or any(j.actuator < 0 for j in axes):
                raise ValueError("控制组没有有效参与轴")
            if w.simulated:
                sim = self.simulation
                qpos = self.simulated_pose(axes, settled=True)
                lower, upper = np.array([sim.bounds[j.key] for j in axes]).T
                self.launch(axes, qpos, lower, upper, sim, home=home)
                return
            control = w.links[w.group].control
            snapshots = {g: w.state(g) for g in w.links}
            state = snapshots[w.group]
            control.check_spatial_ready(tuple(j.key for j in axes), state)
            lower, upper = np.radians([state.joints[j.key].bounds for j in axes]).T
            if not np.all(np.isfinite([lower, upper])) or np.any(lower >= upper):
                raise ValueError("有效角度区间无效")
            absent = None
            if self.other_absent.isChecked() and w.scene.builtin and w.scene.name == "dual":
                absent = next(g for g in w.links if g != w.group)
                if w.links[absent].link is not None:
                    raise ValueError("另一臂串口已连接，请按双臂实测执行")
            qpos = self.validated(snapshots, absent=absent)
            self.absent_group = absent
            context = self.hardware_context(snapshots)
            self.launch(axes, qpos, lower, upper, context, home=home)
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def launch(self, axes, qpos, lower, upper, context, *, home=False):
        w = self.window
        xyz = self.xyz
        if home:
            indices = [j.qpos for j in axes]
            angles = w.scene.default_q[indices]
            for joint, angle, lo, hi in zip(axes, angles, lower, upper):
                if not lo <= angle <= hi:
                    raise ValueError(f"{joint.key} 归位角 {np.degrees(angle):.2f}° 超出有效限位")
            pose = qpos.copy()
            pose[indices] = angles
            xyz = self.position(pose)
        target = Target("control2", "manual", w.group, monotonic(), tuple(map(float, xyz)))
        self.hardware_excess = 0.
        if not w.simulated and not home:
            data = mj.MjData(w.scene.model)
            data.qpos[:] = qpos
            mj.mj_forward(w.scene.model, data)
            reach = reach_sphere(w.scene, data, self.key, axes)
            if reach is not None:
                self.hardware_excess = reach.excess(data, xyz)
        self.job = IKJob(w.scene, axes, qpos.copy(), self.key, target, lower, upper, 1., 0, Event())
        self.context = context
        self.arrived = None
        self.sim_settled = False
        self.sim_reach = reach_sphere(w.scene, context.data, self.key, axes) if w.simulated and not home else None
        self.returning_home = home
        if home:
            self.future = Future()
            self.future.set_result((angles, 0.))
        else:
            self.future = self.pool.submit(solve_point, self.job)
        self.home_button.setEnabled(False)
        self.other_absent.setEnabled(False)
        self.start_button.setEnabled(False)
        self.status.setText("正在校验下垂归位" if home else f"求解中 · {target.xyz}")

    def simulated_pose(self, axes, *, settled=False):
        if self.sim_error:
            raise ValueError(self.sim_error)
        sim = self.simulation
        for joint in axes:
            lo, hi = sim.bounds[joint.key]
            if not lo - 1e-7 <= sim.data.qpos[joint.qpos] <= hi + 1e-7:
                raise ValueError(f"{joint.key} 仿真实际角越界")
            if settled and abs(sim.data.qvel[joint.dof]) > ARRIVAL_SPEED:
                raise ValueError("请等待仿真关节停稳")
        return sim.data.qpos.copy()

    def update_simulation(self, seconds):
        """Advance physics and advance arrival timing using simulation seconds."""
        sim = self.simulation
        if self.sim_error:
            return
        self.last_sim_pose = sim.data.qpos.copy()
        try:
            sim.step(seconds)
        except (ValueError, RuntimeError) as exc:
            self.sim_error = f"仿真失效 · {exc}"
            self.stop(self.sim_error)
            self.feedback.setText("仿真反馈不可用")
            self.feedback_scroll.hide()
            self.status.setText(self.sim_error)
            return
        axes = self.window.scene.axes[self.window.group]
        self.feedback_scroll.show()
        self.feedback.setText("仿真实际角 (°)")
        for joint in axes:
            self.show_axis(joint.key, np.degrees(sim.data.qpos[joint.qpos]),
                           np.degrees(sim.bounds[joint.key]))
        if self.future is None:
            return
        try:
            job = self.job
            if self.context is not sim or job.scene is not sim.scene or job.tcp != self.key:
                raise ValueError("仿真场景已变化")
            if (sim.curve is not None or self.started is not None and not self.sim_settled) and sim.collides():
                raise ValueError("仿真实际姿态碰撞或间距不足")
            qpos = self.simulated_pose(job.axes)
            shift = 0. if self.returning_home else np.linalg.norm(self.xyz - job.target.xyz)
            if shift >= TARGET_STEP:
                # During a drag, a completed nearby solve may still satisfy the latest XYZ.
                if shift <= LIVE_TARGET_STEP and self.started is None and not self.sim_settled and self.future.done():
                    excess = self.sim_reach.excess(sim.data, self.xyz) if self.sim_reach is not None else 0.
                    try:
                        angles, _, collision = self.checked_result(
                            qpos, [j.qpos for j in job.axes], excess=excess, xyz=self.xyz)
                        sim.submit(job.axes, angles, collision)
                    except (ValueError, RuntimeError, np.linalg.LinAlgError):
                        pass  # The fresh solve below still gets a chance to plan.
                job.cancel.set()
                self.future.cancel()
                self.started = None
                self.launch(job.axes, qpos, job.lower, job.upper, sim)
                return
            excess = self.sim_reach.excess(sim.data, job.target.xyz) if self.sim_reach is not None else 0.
            if self.started is None and self.future.done() and not self.sim_settled:
                angles, _, collision = self.checked_result(qpos, [j.qpos for j in job.axes], excess=excess)
                sim.submit(job.axes, angles, collision)
                self.started = sim.data.time
            elif self.started is not None and not self.sim_settled:
                if sim.data.time - self.started > EXECUTION_TIMEOUT:
                    raise ValueError("仿真点位执行超时")
                error = np.linalg.norm(sim.scene.pose(sim.data, job.tcp)[:3, 3] - job.target.xyz)
                still = all(abs(sim.data.qvel[j.dof]) <= ARRIVAL_SPEED for j in job.axes)
                if self.returning_home:
                    self.status.setText("仿真下垂归位中")
                    if self.arrival(sim.curve is None and still and self.at_home(qpos), sim.data.time):
                        self.finish("仿真下垂归位完成")
                    return
                self.status.setText(f"仿真跟踪中 · {job.target.xyz} · TCP 误差 {error:.4f} m")
                if self.arrival(sim.curve is None and still and error <= ARRIVAL_DISTANCE + excess, sim.data.time):
                    self.sim_settled = True
                    self.home_button.setEnabled(True)
                    label = "已跟踪至可达边界" if excess > 0 else "仿真执行完成"
                    self.status.setText(f"{label} · 持续跟踪 · TCP 误差 {error:.4f} m")
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            sim.hold()
            self.started = None
            self.sim_settled = True
            self.home_button.setEnabled(True)
            self.status.setText(f"仿真执行失败 · {exc} · 等待新目标")

    def stop(self, message="已取消求解或请求保持", *, hold=True, fault=False):
        if self.future is not None:
            self.job.cancel.set()
            self.future.cancel()
            if hold:
                if self.window.simulated:
                    if not self.sim_error:
                        self.simulation.hold()
                elif self.started is not None:
                    self.window.links[self.job.target.target_id].control.hold(fault=fault)
            self.finish(message)

    def finish(self, message):
        self.job = self.future = self.context = self.started = self.arrived = None
        self.returning_home = False
        self.home_button.setEnabled(True)
        self.other_absent.setEnabled(True)
        self.start_button.setEnabled(True)
        self.status.setText(message)

    def update_feedback(self, snapshots):
        w = self.window
        state = snapshots[w.group]
        self.feedback_scroll.show()
        self.feedback.setText("实测模型角 (°)")
        for key, axis in state.joints.items():
            self.show_axis(key, axis.actual, axis.bounds, fresh=axis.fresh)
        if self.future is None:
            return
        job, entry = self.job, w.links[w.group]
        try:
            context = self.hardware_context(snapshots)
            if context != self.context or w.scene is not job.scene or self.key != job.tcp:
                raise ValueError("连接、场景或限幅已变化")
            qpos = self.validated(snapshots, absent=self.absent_group)
            if self.started is None and self.future.done():
                self.submit_result(entry.control, state, qpos)
            elif self.started is not None:
                if any(not state.joints[j.key].editable for j in job.axes):
                    raise ValueError(state.status)
                indices, fixed = self.fixed_pose
                if np.any(np.abs(qpos[indices] - fixed) > .005):
                    raise ValueError("非参与轴姿态已变化")
                self.check_arrival(entry.control, state, qpos)
        except Exception as exc:
            self.stop(f"执行失败 · {exc}", fault=True)

    def hardware_context(self, snapshots):
        return tuple((entry.link, entry.control,
                      tuple((key, snapshots[group].joints[key].bounds)
                            for key in snapshots[group].position_keys))
                     for group, entry in self.window.links.items())

    def show_axis(self, key, actual, bounds, *, fresh=True):
        slider, label = self.feedback_rows[key]
        slider.setRange(*(round(value * 1000) for value in bounds))
        slider.setVisible(actual is not None)
        if actual is not None:
            slider.setValue(round(actual * 1000))
        limit_text = f"[{bounds[0]:.2f}, {bounds[1]:.2f}]"
        angle_text = "无反馈" if actual is None else f"{actual:.3f}°" + ("" if fresh else " · 旧值")
        label.setText(f"{angle_text}  {limit_text}")

    def checked_result(self, qpos, indices, *, excess=0., xyz=None):
        """Recheck the candidate and return radians plus an independent collision callback."""
        job = self.job
        angles, residual, *_ = self.future.result()
        if (job.cancel.is_set() or not np.all(np.isfinite(angles)) or not np.isfinite(residual)
                or np.any(angles < job.lower) or np.any(angles > job.upper)):
            raise ValueError("逆解已取消、无效或越界")
        limit = POSITION_ACCEPT + excess
        if residual > limit:
            raise ValueError(f"逆解残差 {residual * 1000:.1f} mm 超过 {limit * 1000:.1f} mm 门限")
        scene = job.scene
        data = mj.MjData(scene.model)
        data.qpos[:] = qpos
        data.qpos[[j.qpos for j in job.axes]] = angles
        mj.mj_forward(scene.model, data)
        target = job.target.xyz if xyz is None else xyz
        residual = np.linalg.norm(scene.pose(data, job.tcp)[:3, 3] - target)
        if not np.isfinite(residual) or residual > limit:
            raise ValueError(f"末点校验失败 · 复算残差 {residual * 1000:.1f} mm")
        pairs = None
        if not self.window.simulated and self.absent_group is not None:
            bodies = tuple(highlight(scene, self.absent_group))
            absent_geoms = np.isin(scene.model.geom_bodyid, bodies)
            pairs = scene.collision_pairs[~absent_geoms[scene.collision_pairs].any(axis=1)]

        def has_collision():
            return scene.collision(data) if pairs is None else scene.collision(data, pairs=pairs)

        if has_collision():
            raise ValueError("末点校验失败 · 候选姿态碰撞或间距不足")

        def collision(reference):
            data.qpos[indices] = reference
            mj.mj_forward(scene.model, data)
            return has_collision()

        return angles, residual, collision

    def submit_result(self, control, state, qpos):
        keys = {j.key: j.qpos for j in self.job.axes}
        indices = [keys[k] for k in state.position_keys]
        angles, _, collision = self.checked_result(qpos, indices, excess=self.hardware_excess)
        goal = dict(zip(keys, np.degrees(angles), strict=True))
        fixed = np.ones(qpos.size, dtype=bool)
        fixed[indices] = False
        self.fixed_pose = fixed, qpos[fixed].copy()
        control.spatial_target(goal, state, collision)
        self.started = monotonic()

    def at_home(self, qpos):
        indices = [j.qpos for j in self.job.axes]
        return np.all(np.abs(qpos[indices] - self.job.scene.default_q[indices]) <= HOME_TOLERANCE)

    def check_arrival(self, control, state, qpos):
        job = self.job
        if state.status.startswith("目标未执行") and state.motion_idle:
            control.release_spatial()
            self.finish(state.status)
            return
        if state.status.startswith("等待静止超时"):
            raise ValueError(state.status)
        if monotonic() - self.started > EXECUTION_TIMEOUT:
            raise ValueError("点位执行超时")
        residual = np.linalg.norm(self.position(qpos) - job.target.xyz)
        at = state.feedback_at
        still = all(axis.velocity is not None and abs(axis.velocity) <= ARRIVAL_SPEED
                    for axis in (state.joints[j.key] for j in job.axes))
        home = self.returning_home
        reached = (self.at_home(qpos) if home
                   else residual <= ARRIVAL_DISTANCE + self.hardware_excess)
        self.status.setText("下垂归位中" if home else f"执行中 · {job.target.xyz} · 实测误差 {residual:.4f} m")
        if self.arrival(state.motion_idle and still and reached
                        and at >= self.started, at):
            control.release_spatial()
            label = "已执行至可达边界" if self.hardware_excess > 0 else "执行完成"
            self.finish("下垂归位完成" if home else f"{label} · 实测误差 {residual:.4f} m")

    def arrival(self, ready, at):
        if not ready:
            self.arrived = None
            return False
        if self.arrived is None:
            self.arrived = at
        return at - self.arrived >= ARRIVAL_TIME
