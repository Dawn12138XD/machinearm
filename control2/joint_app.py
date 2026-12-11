"""Control2 joint-angle window. All displayed angles are model coordinates."""
import argparse
from dataclasses import dataclass, field, replace
from math import ceil, floor, radians
import os
from pathlib import Path
import sys

from PySide6 import QtCore as C, QtWidgets as W

from control_arm.model import GROUP_LABELS
from control_arm.records import Archive
from control_arm.spatial import Target

from .calibration_app import STYLE
from .h7_link import H7Link, ports
from .joint_control import ArmControl
from .simulation import Simulation
from .spatial_app import PointViewport, SpatialPage
from .scene_view import DEFAULT_SCENE, highlight, load_scene, preview, scene_choices

TITLE = "机械臂关节角度控制"
UI_MS = 50
ANGLE_SCALE = 1000
HORIZONTAL = C.Qt.Orientation.Horizontal
UNKNOWN_SLIDER = "QSlider::handle:horizontal { background: transparent; border: none; }"


@dataclass
class Connection:
    control: ArmControl
    port: object = None
    link: H7Link | None = None
    drafts: dict[str, float] = field(default_factory=dict)


@dataclass
class JointRow:
    target: W.QSlider
    actual: W.QSlider
    target_text: W.QLabel
    actual_text: W.QLabel
    bounds: W.QLabel
    model_only: bool


def select(combo, value):
    with C.QSignalBlocker(combo):
        combo.setCurrentIndex(max(0, combo.findData(value)))


class JointWindow(W.QMainWindow):
    def __init__(self, archive, name, *, spatial=False):
        super().__init__()
        self.archive, self.group = archive, None
        self.links, self.rows = {}, {}
        self.simulated = spatial
        self.unconfirmed_ports = set()
        self.render_key = None
        self.setWindowTitle("机械臂 PSO 空间点位控制" if spatial else TITLE)
        self.resize(1440, 900)
        self.setMinimumSize(1060, 660)
        self.setStyleSheet(STYLE)
        surface = W.QWidget(objectName="surface")
        self.setCentralWidget(surface)
        content = W.QVBoxLayout(surface)

        banner = W.QFrame(objectName="hero")
        heading = W.QVBoxLayout(banner)
        heading.addWidget(W.QLabel(self.windowTitle(), objectName="title"))
        heading.addWidget(W.QLabel("模型角度 °　·　手动目标与真实反馈对照"))
        content.addWidget(banner)

        bar = W.QHBoxLayout()
        self.mode_choice = W.QComboBox()
        self.mode_choice.addItem("纯软件仿真", True)
        self.mode_choice.addItem("实机控制", False)
        select(self.mode_choice, self.simulated)
        bar.addWidget(W.QLabel("模式"))
        bar.addWidget(self.mode_choice)
        self.scene_choice, self.arm_choice, self.port_choice = (W.QComboBox() for _ in range(3))
        for caption, choice in (("场景", self.scene_choice), ("控制对象", self.arm_choice),
                                ("硬件串口", self.port_choice)):
            choice.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.setMinimumContentsLength(13)
            bar.addWidget(W.QLabel(caption))
            bar.addWidget(choice, 1)
        self.refresh_button = self.button(bar, "刷新串口", self.refresh_ports)
        self.connect_button = self.button(bar, "连接", self.toggle_link)
        self.enable_button = self.button(bar, "使能", lambda: self.request("enable"), primary=True)
        self.resume_button = self.button(bar, "恢复目标控制", lambda: self.request("resume"))
        self.disable_button = self.button(bar, "保持后失能", lambda: self.request("disable"))
        content.addLayout(bar)
        self.arm_states = W.QLabel(wordWrap=True, objectName="notice")
        content.addWidget(self.arm_states)
        self.enable_status = W.QLabel(wordWrap=True, objectName="hint")
        content.addWidget(self.enable_status)

        split = W.QSplitter(HORIZONTAL)
        content.addWidget(split, 1)
        left = W.QWidget()
        view_box = W.QVBoxLayout(left)
        view_box.setContentsMargins(0, 0, 0, 0)
        view_bar = W.QHBoxLayout()
        self.view_state = W.QLabel(objectName="section")
        view_bar.addWidget(self.view_state, 1)
        self.button(view_bar, "重置视角", lambda: self.viewport.home())
        view_box.addLayout(view_bar)
        self.viewport = PointViewport(self.view)
        self.viewport.axes = False
        view_box.addWidget(self.viewport, 1)
        view_box.addWidget(W.QLabel("左键旋转 · 右键平移 · 滚轮缩放 · 蓝色连杆为所选臂", objectName="hint"))
        split.addWidget(left)

        pane = W.QWidget(objectName="editor")
        editor = W.QVBoxLayout(pane)
        self.controls_title = W.QLabel(objectName="section")
        editor.addWidget(self.controls_title)
        hint = W.QLabel("拖动滑块或按方向键修改目标，超限取边界。无法发令时只暂存，"
                        "恢复后可继续拖动或点「发送暂存目标」。",
                        wordWrap=True, objectName="hint")
        editor.addWidget(hint)
        self.send_button = self.button(editor, "发送暂存目标", self.send_drafts)
        self.home_button = self.button(editor, "下垂归位", self.return_home)
        self.scroll = W.QScrollArea(widgetResizable=True)
        self.scroll.setMinimumWidth(475)
        editor.addWidget(self.scroll, 1)
        self.tabs = W.QTabWidget()
        self.tabs.addTab(pane, "关节角度")
        self.spatial = SpatialPage(self)
        self.tabs.addTab(self.spatial, "PSO 空间点位")
        self.tabs.setCurrentIndex(int(spatial))
        split.addWidget(self.tabs)
        view_box.addWidget(W.QLabel("目标球  Ctrl + 左键移动 XY · Shift + 左键移动 Z", objectName="hint"))
        split.setStretchFactor(0, 6)
        split.setStretchFactor(1, 5)
        self.notice = W.QLabel(wordWrap=True, objectName="notice")
        content.addWidget(self.notice)

        choices = scene_choices(archive)
        if name not in choices:
            raise ValueError(f"找不到模型或场景 {name}")
        for key, label in choices.items():
            self.scene_choice.addItem(label, key)
        select(self.scene_choice, name)
        self.available_ports = []
        self.set_scene(name)
        if not self.simulated:
            self.refresh_ports()
        self.mode_choice.currentIndexChanged.connect(self.change_mode)
        self.scene_choice.currentIndexChanged.connect(self.change_scene)
        self.arm_choice.currentIndexChanged.connect(self.change_arm)
        self.port_choice.currentIndexChanged.connect(self.change_port)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(UI_MS)

    @staticmethod
    def button(layout, label, action, *, primary=False):
        button = W.QPushButton(label, objectName="primary" if primary else "")
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    def set_scene(self, name):
        scene, calibration = load_scene(name, self.archive)
        simulation = Simulation(scene, calibration) if self.simulated else None
        self.scene, self.file = scene, calibration
        self.spatial.simulation, self.spatial.sim_error = simulation, None
        self.links = {group: Connection(ArmControl(group, self.file)) for group in self.scene.groups}
        with C.QSignalBlocker(self.arm_choice):
            self.arm_choice.clear()
            for group in self.scene.groups:
                self.arm_choice.addItem(GROUP_LABELS.get(group, group), group)
        self.arm_choice.setEnabled(len(self.links) > 1)
        self.change_arm()
        self.notice.setText("仿真模式 · MuJoCo 物理反馈" if self.simulated else "请连接已完成姿态映射的板卡；未标定上位机限幅时按板端 Flash 与模型行程交集限位。实机操作前确保实体有可靠支撑。")
        self.render_key = None

    def change_mode(self):
        """Replace the state source only after hardware shutdown is confirmed."""
        simulated = self.mode_choice.currentData()
        if simulated == self.simulated:
            return
        self.spatial.stop("切换模式 · 已取消点位任务")
        try:
            if simulated:
                pending = self.unconfirmed_ports.copy()
                for entry in self.links.values():
                    if entry.link:
                        if entry.control.safe_to_release:
                            if entry.control.disable_verified:
                                pending.discard(entry.port.name)
                        else:
                            pending.add(entry.port.name)
                if pending:
                    raise ValueError("请先保持后失能并确认反馈，再切换仿真 · " + ", ".join(sorted(pending)))
                for entry in self.links.values():
                    if entry.link:
                        entry.link.close()
                        entry.link = None
                self.unconfirmed_ports.clear()
            self.simulated = simulated
            try:
                self.set_scene(self.scene.name)
            except (ValueError, RuntimeError, OSError, TypeError, KeyError):
                self.simulated = not simulated
                raise
            if simulated:
                self.tabs.setCurrentWidget(self.spatial)
            else:
                self.refresh_ports()
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
            select(self.mode_choice, self.simulated)
            self.notice.setText(str(exc))

    def change_scene(self):
        try:
            if any(link.link for link in self.links.values()):
                raise ValueError("切换场景前请先断开各臂")
            self.set_scene(self.scene_choice.currentData())
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            select(self.scene_choice, self.scene.name)
            self.notice.setText(str(exc))

    def change_arm(self):
        self.group = self.arm_choice.currentData()
        self.controls_title.setText(f"{self.arm_choice.currentText()} · 关节角度 (°)")
        self.viewport.group = self.group
        self.viewport.highlight_bodies = highlight(self.scene, self.group)
        self.fill_ports()
        self.build_rows()
        self.spatial.reset()
        self.render_key = None
        self.refresh_status()
        self.tabs.setTabEnabled(0, not self.simulated)

    def build_rows(self):
        container = W.QWidget()
        grid = W.QGridLayout(container)
        grid.setColumnStretch(1, 1)
        grid.setAlignment(C.Qt.AlignmentFlag.AlignTop)
        self.rows = {}
        for i, joint in enumerate(self.scene.axes[self.group]):
            base = 3*i
            name = joint.key.removeprefix(self.group + "_")
            model_only = self.scene.builtin and joint.motor is None and name == "joint8"
            target, actual = W.QSlider(HORIZONTAL), W.QSlider(HORIZONTAL)
            target.setTracking(True)
            target.setAccessibleName(f"{name}目标角度")
            actual.setAccessibleName(f"{name}实际角度")
            actual.setEnabled(False)
            for slider in (target, actual):
                slider.setSingleStep(100)
                slider.setPageStep(1000)
            target.valueChanged.connect(lambda value, key=joint.key: self.submit(key, value))
            top, bottom = W.QLabel("—"), W.QLabel("—")
            for label in (top, bottom):
                label.setMinimumWidth(126)
            bounds = W.QLabel()
            bounds.setObjectName("hint")
            grid.addWidget(W.QLabel(f"{name} · 夹爪" if model_only else name, objectName="column"), base, 0)
            grid.addWidget(bounds, base, 1, 1, 2)
            for row, caption, slider, output in ((base+1, "目标", target, top),
                                                  (base+2, "实际", actual, bottom)):
                grid.addWidget(W.QLabel(caption), row, 0)
                grid.addWidget(slider, row, 1)
                grid.addWidget(output, row, 2)
            self.rows[joint.key] = JointRow(target, actual, top, bottom, bounds, model_only)
        self.scroll.setWidget(container)

    def refresh_ports(self):
        if self.simulated:
            return
        try:
            self.available_ports = ports()
            self.fill_ports()
        except OSError as exc:
            self.notice.setText(str(exc))

    def fill_ports(self):
        chosen = self.links[self.group].port
        with C.QSignalBlocker(self.port_choice):
            self.port_choice.clear()
            self.port_choice.addItem("选择 COM", None)
            for port in self.available_ports:
                self.port_choice.addItem(f"{port.name} · {port.description}", port)
            if chosen and self.port_choice.findData(chosen) < 0:
                self.port_choice.addItem(f"{chosen.name} · 上次选择", chosen)
            select(self.port_choice, chosen)

    def change_port(self):
        entry = self.links[self.group]
        if not entry.link:
            entry.port = self.port_choice.currentData()

    def toggle_link(self):
        if self.simulated:
            return
        self.spatial.stop("连接变化 · 已中止点位执行")
        entry = self.links[self.group]
        release_status = None
        if entry.link:
            failed = entry.link.read.status.startswith("串口故障")
            if not entry.control.safe_to_release:
                self.unconfirmed_ports.add(entry.port.name)
            elif entry.control.disable_verified:
                self.unconfirmed_ports.discard(entry.port.name)
            release_status = entry.link.close()
            entry.link = None
            if not failed:
                self.notice.setText(f"已释放端口 · {release_status}" if release_status else "已释放端口。")
                return
        if not entry.port:
            self.notice.setText("请先选 COM，必要时刷新串口列表。")
            return
        if any(other.link and other.port.name == entry.port.name for other in self.links.values()):
            self.notice.setText("该 COM 已被本窗口的另一只臂占用。")
            return
        try:
            self.file = type(self.file)(self.file.path, self.file.scene_id, self.file.model_version, self.file.axes)
            entry.control = ArmControl(self.group, self.file)
            entry.link = H7Link(entry.port, entry.control)
            message = "正在读取真实反馈和板载限位。"
            self.notice.setText(f"{release_status} · {message}" if release_status else message)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.notice.setText(f"档案读取失败 · {exc}")

    def request(self, action):
        if self.simulated:
            return
        if self.spatial.future is not None and action != "disable":
            return
        if action == "disable":
            yes = W.QMessageBox.question(self, "确认保持后失能",
                                         f"请确认{self.arm_choice.currentText()}已可靠支撑。"
                                         "失能后电机可能失去保持力。是否在确认静止后逐轴失能？",
                                         W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
                                         W.QMessageBox.StandardButton.No)
            if yes != W.QMessageBox.StandardButton.Yes:
                return
        try:
            self.links[self.group].control.request(action)
            if self.spatial.future is not None:
                self.spatial.stop("已中止点位执行", hold=False)
            self.notice.setText({
                "enable": "已提交使能请求。",
                "disable": "已撤销位置目标，等待静止后失能。",
                "resume": "已请求恢复，等待保持应答和静止反馈。",
            }[action])
            self.refresh_status()
        except ValueError as exc:
            self.notice.setText(str(exc))

    def submit(self, key, tick):
        if self.simulated or self.spatial.future is not None:
            return
        entry = self.links[self.group]
        joint = self.state(self.group).joints[key]
        lo, hi = joint.bounds
        value = min(max(tick / ANGLE_SCALE, lo), hi)
        entry.drafts[key] = value
        if not joint.editable:
            return
        try:
            entry.control.target(key, value)
        except ValueError as exc:
            self.notice.setText(str(exc))

    def return_home(self):
        """Open the shared execution view to show progress and offer Stop."""
        self.tabs.setCurrentWidget(self.spatial)
        self.spatial.return_home()

    def send_drafts(self):
        if self.simulated or self.spatial.future is not None:
            return
        entry = self.links[self.group]
        joints = self.state(self.group).joints
        for key, value in entry.drafts.items():
            joint = joints[key]
            if joint.editable and (not joint.commanded or joint.target != value):
                try:
                    entry.control.target(key, value)
                except ValueError as exc:
                    self.notice.setText(str(exc))

    def state(self, group):
        """Model-coordinate public state for both the live sliders and the renderer."""
        entry = self.links[group]
        state = entry.control.snapshot
        if entry.link and not entry.link.read.status.startswith("串口故障"):
            if entry.link.read.sample is None:
                return replace(state, status=entry.link.read.status, can_enable=False, can_resume=False,
                               enable_hint=f"{entry.link.read.status}。{state.enable_hint}")
            return state
        message = entry.link.read.status if entry.link else "串口未连接"
        return replace(state, phase="offline", status=message, can_enable=False, can_disable=False, can_resume=False,
                       enable_hint=message if entry.link else "选择对应 COM 后连接，程序将核验使能条件",
                       joints={key: replace(axis, target=None, fresh=False, enabled=None,
                                            commanded=False, editable=False,
                                            status="断开 · 保留上次角度" if axis.actual is not None else axis.status)
                               for key, axis in state.joints.items()})

    def refresh_status(self):
        if self.simulated:
            self.scene_choice.setEnabled(True)
            for widget in (self.port_choice, self.refresh_button, self.connect_button,
                           self.enable_button, self.resume_button, self.disable_button):
                widget.setEnabled(False)
            self.resume_button.hide()
            self.arm_states.setText("纯软件仿真 · 物理位置和速度反馈")
            self.enable_status.clear()
            self.view_state.setText("MuJoCo 实际姿态" if not self.spatial.sim_error else "仿真反馈失效")
            return None
        self.refresh_button.setEnabled(True)
        self.connect_button.setEnabled(True)
        snapshots = {group: self.state(group) for group in self.links}
        entry, state = self.links[self.group], snapshots[self.group]
        self.scene_choice.setEnabled(not any(item.link for item in self.links.values()))
        self.port_choice.setEnabled(entry.link is None)
        self.connect_button.setText("重连" if entry.link and entry.link.read.status.startswith("串口故障")
                                    else "断开" if entry.link else "连接")
        self.enable_button.setText("仅使能" if entry.link and not state.position_ready else "使能")
        self.enable_button.setEnabled(state.can_enable)
        self.resume_button.setVisible(state.phase in ("locked", "resume"))
        self.resume_button.setEnabled(state.can_resume)
        self.disable_button.setEnabled(state.can_disable)
        self.enable_status.setText(f"当前臂使能 · {state.enable_hint}")
        self.enable_button.setToolTip(state.enable_hint)
        self.arm_states.setText("　 | 　".join(
            f"{GROUP_LABELS.get(g, g)}  {s.status}  · 有效反馈 {sum(j.fresh for j in s.joints.values())}"
            f"  · 使能反馈 {sum(j.enabled is True for j in s.joints.values())}"
            for g, s in snapshots.items()))
        can_send_draft = False
        for key, row in self.rows.items():
            joint = state.joints[key]
            lo, hi = joint.bounds
            draft = entry.drafts.get(key)
            if draft is not None:
                draft = entry.drafts[key] = min(max(draft, lo), hi)
            unsent = draft is not None and (not joint.commanded or draft != joint.target)
            can_send_draft |= unsent and joint.editable
            target = draft if draft is not None else joint.target
            if target is None:
                target = min(max(0., lo), hi)
            low, high = ceil(ANGLE_SCALE*lo), floor(ANGLE_SCALE*hi)
            for slider, value in ((row.target, target), (row.actual, joint.actual)):
                high_bound = max(low, high)
                tick = round(value*ANGLE_SCALE) if value is not None else low
                with C.QSignalBlocker(slider):
                    if (slider.minimum(), slider.maximum()) != (low, high_bound):
                        slider.setRange(low, high_bound)
                    if not (slider is row.target and slider.isSliderDown()) and slider.value() != tick:
                        slider.setValue(tick)
                known = slider is row.target or value is not None
                if slider.property("known") != known:
                    slider.setProperty("known", known)
                    slider.setStyleSheet("" if known else UNKNOWN_SLIDER)
            actual_known = joint.actual is not None
            row.target_text.setText(f"{target:.3f}°" + (" · 暂存" if unsent else
                                    " · 未发送" if not joint.editable else ""))
            row.actual_text.setText(f"{joint.actual:.3f}° · {joint.status}" if actual_known else
                                    "无 H7 反馈" if row.model_only else joint.status)
            effective = key in entry.control.effective_keys
            limited = key in entry.control.bounds
            label = "有效限位" if effective else "板端∩模型" if limited else "模型行程"
            row.bounds.setText(f"{label}  {lo:.3f}° ～ {hi:.3f}°")
        self.send_button.setEnabled(can_send_draft)
        any_fresh = any(j.fresh for s in snapshots.values() for j in s.joints.values())
        any_actual = any(j.actual is not None for s in snapshots.values() for j in s.joints.values())
        self.view_state.setText("真实反馈镜像" if any_fresh else
                                "保留上次反馈姿态" if any_actual else "模型初始姿态 · 等待实测")
        return snapshots

    def view(self, snapshots=None):
        if self.simulated:
            qpos = (self.spatial.last_sim_pose if self.spatial.sim_error
                    else self.spatial.simulation.data.qpos).copy()
            return preview(self.scene, f"sim-{self.file.model_version}", qpos)
        if snapshots is None:
            snapshots = {g: self.state(g) for g in self.links}
        qpos = self.scene.default_q.copy()
        for group, axes in self.scene.axes.items():
            for joint in axes:
                actual = snapshots[group].joints[joint.key].actual
                if actual is not None:
                    qpos[joint.qpos] = radians(actual)
        return preview(self.scene, f"joint-{self.file.model_version}", qpos)

    def tick(self):
        snapshots = self.refresh_status()
        if self.simulated:
            self.spatial.update_simulation(UI_MS / 1000)
        else:
            self.spatial.update_feedback(snapshots)
        busy = self.spatial.future is not None
        self.arm_choice.setEnabled(len(self.links) > 1 and not busy)
        self.tabs.setTabEnabled(0, not busy and not self.simulated)
        self.enable_button.setEnabled(self.enable_button.isEnabled() and not busy)
        self.resume_button.setEnabled(self.resume_button.isEnabled() and not busy)
        view = self.view(snapshots)
        point = self.spatial.xyz if self.tabs.currentWidget() is self.spatial else None
        self.viewport.point = point
        if point is not None:
            view.arms[self.group].target = Target(view.session, "manual", self.group, 0., tuple(point))
            view.arms[self.group].manual = view.arms[self.group].target
            view.arms[self.group].tcp = self.spatial.key
            view.arms[self.group].algorithm = "PSO"
            view.preview_group = None
        self.viewport.space_active = point is not None
        camera = self.viewport.camera
        key = (view.session, view.qpos.tobytes(), self.viewport.size(), camera.lookat.tobytes(),
               camera.distance, camera.azimuth, camera.elevation, None if point is None else tuple(point))
        if key != self.render_key:
            self.render_key = key
            try:
                self.viewport.draw(view)
            except (RuntimeError, ValueError) as exc:
                self.viewport.setText("渲染失败，调整窗口大小可重试。")
                self.notice.setText(str(exc))

    def closeEvent(self, event):
        self.timer.stop()
        self.spatial.stop()
        self.spatial.pool.shutdown(wait=False, cancel_futures=True)
        for entry in self.links.values():
            if entry.link:
                entry.link.close()
        self.viewport.close_renderer()
        super().closeEvent(event)


def main(argv=None, *, spatial=False):
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--local", type=Path, help="工作台与标定、控制共用的档案目录")
    parser.add_argument("--smoke", action="store_true", help="离屏渲染并退出")
    args = parser.parse_args(argv)
    if args.smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName(TITLE)
    try:
        window = JointWindow(Archive(args.local) if args.local else Archive(), args.scene, spatial=spatial)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        if args.smoke:
            print(f"Joint UI failed: {exc}", file=sys.stderr)
        else:
            W.QMessageBox.critical(None, TITLE, str(exc))
        return 1
    window.show()
    if args.smoke:
        def finish():
            image = window.viewport.pixmap()
            rendered = bool(window.viewport.renderer and image and not image.isNull())
            print(f"Joint UI {'passed' if rendered else 'failed'}: "
                  f"{len(window.links)} groups, {len(window.rows)} selected axes")
            window.close()
            app.exit(0 if rendered else 1)

        C.QTimer.singleShot(240, finish)
    return app.exec()
