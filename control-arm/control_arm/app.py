"""Control Arm's new unified PySide6 application and fixed MuJoCo viewport."""
from dataclasses import replace
from queue import Empty
from types import SimpleNamespace
from time import monotonic

import numpy as np
import yaml
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .model import GROUP_LABELS
from .pages import (CalibrationPage, HardwarePage, JointPage, ModelPage, MonitorPage,
                    SpatialPage, VisionPage, choices, item_value, select_value)
from .records import Archive
from .runtime import Runtime, Worker, immutable
from .viewport import VIEW_MODE, Viewport
from .widgets import History, Page, button, label, row, silent

TITLE = "Control Arm · 机械臂工作台"
STYLE = """
QMainWindow, QWidget#base { background: #edf3f7; color: #122438; }
QWidget#nav { background: #11283b; }
QWidget#nav QLabel { color: #dceaf3; }
QWidget#nav QListWidget { background: #11283b; border: 0; color: #dceaf3; outline: 0; }
QWidget#nav QListWidget::item { padding: 10px 9px; margin: 1px 4px; border-radius: 5px; }
QWidget#nav QListWidget::item:selected { background: #255570; color: #fff; }
QLabel#brand { font-size: 22px; font-weight: 750; }
QLabel#pageTitle { font-size: 21px; font-weight: 700; color: #122438; }
QLabel#muted { color: #4b6170; }
QLabel#jointName { font-weight: 700; color: #104859; }
QLabel#viewport { background: #182936; color: #fff; border-radius: 8px; }
QLabel#sceneState { font-weight: 700; color: #146174; }
QFrame#jointCard { border-radius: 8px; border: 1px solid #d4e1e9; background: #fff; }
QPushButton { background: #fff; color: #19374a; border: 1px solid #b6cad6; border-radius: 5px;
              padding: 5px 9px; min-height: 20px; }
QPushButton:hover { background: #e9f3f7; }
QPushButton:disabled { color: #8799a3; }
QPushButton[kind="primary"] { background: #00788a; border-color: #00788a; color: #fff; font-weight: 650; }
QPushButton[kind="primary"]:hover { background: #006678; }
QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit { background: #fff; border: 1px solid #b6cad6;
                                                     border-radius: 4px; min-height: 25px; padding: 1px 4px; }
QScrollArea { border: 0; }
QSlider::groove:horizontal { background: #d8e5eb; height: 5px; border-radius: 2px; }
QSlider::handle:horizontal { background: #00788a; width: 11px; margin: -4px 0; border-radius: 5px; }
QSlider::handle:horizontal:disabled { background: #648293; }
QGroupBox { border: 1px solid #c7d7e0; border-radius: 6px; margin-top: 10px; padding-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; padding: 0 4px; }
"""
PAGES = ("总览", "关节", "空间", "标定", "监测", "视觉", "模型", "算法", "硬件")


class Overview(Page):
    def __init__(self, window):
        super().__init__("运行总览", "选择场景与模式，然后在左侧打开任务页。页面切换保留三维视角和控制权。")
        self.state = label()
        self.layout.addWidget(self.state)
        self.layout.addLayout(row(button("关节角度控制", lambda: window.open_page("关节"), True),
                                  button("空间目标跟踪", lambda: window.open_page("空间"))))
        self.layout.addLayout(row(button("硬件连接", lambda: window.open_page("硬件")),
                                  button("监测与导出", lambda: window.open_page("监测"))))
        self.layout.addWidget(label("三维视口 · 左键旋转视角，右键平移视角，滚轮缩放。纯仿真下双击目标球，Ctrl＋右键拖动。"))
        self.finish()

    def refresh(self, view, group):
        self.state.setText("\n".join(f"{GROUP_LABELS.get(g, g)} · {v.owner} · {v.status} · {v.connection}"
                                     for g, v in view.arms.items()))


class AlgorithmPage(Page):
    def __init__(self, window):
        super().__init__("算法管理", "PSO 输出关节目标并进入轨迹规划。PPO/SAC 使用 Actor 推理和有界实时参考。")
        self.layout.addLayout(row(button("配置空间算法", lambda: window.open_page("空间"), True),
                                  button("打开独立训练工具", window.launch_training)))
        self.state = label()
        self.layout.addWidget(self.state)
        self.finish()

    def refresh(self, view, group):
        arm = view.arms[group]
        self.state.setText(f"当前选择 {arm.algorithm}\n当前控制源 {arm.owner}\n"
                           f"TCP {arm.tcp_key or '待确认'}\n{arm.status}")


class Window(W.QMainWindow):
    def __init__(self, scene="dual", mode="simulation", page="总览", archive=None,
                 legacy=None, start_vision=False, restore_workspace=True):
        super().__init__()
        self.archive = archive or Archive()
        self.requested_workspace = {}
        self.workspace_warning = ""
        if restore_workspace:
            try:
                self.requested_workspace = self.archive.workspace()
                scene = self.requested_workspace.get("scene", scene)
            except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as error:
                self.workspace_warning = f"工作空间恢复失败：{error}"
        try:
            engine = Runtime(scene, archive=self.archive)
        except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
            if not self.requested_workspace:
                raise
            engine = Runtime("dual", archive=self.archive)
            self.requested_workspace = {}
            self.workspace_warning = f"场景恢复失败：{error}"
        if mode != "simulation":
            engine.switch(engine.scene.name, mode)
        for group, tcp in self.requested_workspace.get("tcp", {}).items():
            if group in engine.arms and tcp:
                try:
                    engine.set_tcp(group, tcp)
                    engine.align_target(group)
                except ValueError as error:
                    self.workspace_warning = str(error)
        for group, ref in self.requested_workspace.get("policies", {}).items():
            if group in engine.arms and ref:
                try:
                    fields, _ = self.archive.load("policies", ref)
                    engine.set_policy(group, fields["contract"]["algorithm"], ref)
                    engine.align_target(group)
                except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as error:
                    self.workspace_warning = f"策略恢复失败：{error}"
        self.worker = Worker(engine)
        self.history = History()
        self.group = self.requested_workspace.get("group")
        if self.group not in self.worker.view.arms:
            self.group = next(iter(self.worker.view.arms))
        self.bound = self.preview_model = self.train = None
        self.render_error = None
        self.last_plot = self.last_draw = 0.
        self.setWindowTitle(TITLE)
        self.resize(1470, 915)
        self.setMinimumSize(1060, 680)
        self.setStyleSheet(STYLE)
        host = W.QWidget(objectName="base")
        self.setCentralWidget(host)
        outer = W.QHBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        nav = W.QWidget(objectName="nav")
        nav.setFixedWidth(143)
        navigation = W.QVBoxLayout(nav)
        logo = label("Control Arm", "brand")
        navigation.addWidget(logo)
        self.navlist = W.QListWidget()
        self.navlist.addItems(PAGES)
        navigation.addWidget(self.navlist, 1)
        outer.addWidget(nav)
        center = W.QWidget()
        main = W.QVBoxLayout(center)
        main.setContentsMargins(14, 12, 14, 10)
        outer.addWidget(center, 1)
        self.scene_label = label("", "sceneState")
        self.mode = W.QComboBox()
        choices(self.mode, [("纯仿真", "simulation"), ("实机控制", "hardware")], mode)
        self.mode.activated.connect(self.set_mode)
        self.arm = W.QComboBox()
        self.arm.activated.connect(self.select_arm)
        self.notice_label = label()
        self.notice_label.setMinimumHeight(22)
        main.addLayout(row(self.scene_label, self.mode, self.arm,
                           button("停止所有运动", lambda: self.call("stop_all"))))
        split = self.split = W.QSplitter(C.Qt.Orientation.Horizontal)
        main.addWidget(split, 1)
        left = W.QWidget()
        view_layout = W.QVBoxLayout(left)
        view_layout.setContentsMargins(0, 0, 8, 0)
        self.viewport = Viewport(lambda: self.worker.view)
        self.viewport.targetSelected.connect(self.select_ball)
        self.viewport.targetMoved.connect(self.move_ball)
        self.viewport.targetRotated.connect(self.rotate_ball)
        self.viewport.visionBallMoved.connect(self.move_vision_ball)
        self.drag_axis = W.QComboBox()
        self.drag_axis.addItems([VIEW_MODE, "XY", "XZ", "YZ", "X", "Y", "Z"])
        self.drag_axis.currentTextChanged.connect(self.set_drag_axis)
        axis = W.QCheckBox("坐标轴")
        axis.setChecked(True)
        axis.toggled.connect(lambda value: setattr(self.viewport, "axes", value))
        view_layout.addLayout(row(label("三维视口"), self.drag_axis, axis, button("复位视角", self.viewport.home)))
        self.pose_status = label("", "muted")
        view_layout.addWidget(self.pose_status)
        view_layout.addWidget(self.viewport, 1)
        split.addWidget(left)
        self.stack = W.QStackedWidget()
        self.pages = {
            "总览": Overview(self), "关节": JointPage(self), "空间": SpatialPage(self),
            "标定": CalibrationPage(self), "监测": MonitorPage(self), "视觉": VisionPage(self),
            "模型": ModelPage(self), "算法": AlgorithmPage(self), "硬件": HardwarePage(self),
        }
        for name in PAGES:
            self.stack.addWidget(self.pages[name])
        self.viewport.tcpDraftMoved.connect(self.pages["模型"].update_tcp_gizmo)
        self.viewport.assemblyDraftMoved.connect(self.pages["模型"].component_editor.move_gizmo)
        split.addWidget(self.stack)
        sizes = self.requested_workspace.get("view_widths")
        if (not isinstance(sizes, list) or len(sizes) != 2
                or any(type(value) is not int or not 1 <= value <= 10000 for value in sizes)):
            sizes = [650, 610]
        split.setSizes(sizes)
        split.setChildrenCollapsible(False)
        main.addWidget(self.notice_label)
        self.navlist.currentRowChanged.connect(self.page_changed)
        self.open_page(page)
        self.refresh()
        if self.workspace_warning:
            self.notice(self.workspace_warning)
        if legacy:
            self.group_call("set_policy", legacy.upper(), None, True)
        if start_vision:
            self.pages["视觉"].start()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(40)
        shortcut = G.QShortcut(G.QKeySequence("Escape"), self)
        shortcut.activated.connect(lambda: self.call("stop_all"))

    def notice(self, text):
        self.notice_label.setText(str(text))

    def call(self, name, *args, **kwargs):
        self.worker.submit(name, *args, **kwargs)

    def group_call(self, name, *args, **kwargs):
        self.call(name, self.group, *args, **kwargs)

    def open_page(self, name):
        self.navlist.setCurrentRow(PAGES.index(name))

    def page_changed(self, index):
        if index < 0:
            return
        self.stack.setCurrentIndex(index)
        self.viewport.space_active = PAGES[index] == "空间"
        self.viewport.show_vision(PAGES[index] == "视觉")
        self.viewport.target_rotation = None
        if PAGES[index] != "模型":
            self.viewport.highlight_joint = None
            self.clear_model_preview()

    def select_arm(self):
        group = item_value(self.arm, self.group)
        if group != self.group and (self.worker.view.preview_group is not None
                                    or PAGES[self.stack.currentIndex()] == "标定"):
            self.call("finish_calibration")
        self.group = group
        self.viewport.group = self.group
        self.bound = None

    def select_ball(self, group):
        select_value(self.arm, group)
        self.select_arm()

    def set_mode(self):
        self.clear_model_preview()
        self.call("switch", self.worker.view.scene.name, item_value(self.mode))

    def set_drag_axis(self, axis):
        self.viewport.drag_axis = axis

    def move_ball(self, session, group, xyz):
        self.call("edit_ball", session, group, xyz=xyz, latest=("target", group))

    def rotate_ball(self, session, group, quaternion):
        self.call("edit_ball", session, group, quaternion=quaternion, latest=("target", group))

    def move_vision_ball(self, session, xyz):
        self.call("edit_vision_ball", session, xyz, latest="vision_ball")

    def clear_model_preview(self):
        self.preview_model = None
        if hasattr(self, "pages"):
            self.pages["模型"].tcp_request += 1

    def save_workspace(self):
        view = self.worker.view
        try:
            self.archive.workspace({"scene": view.scene.name,
                                    "tcp": {g: a.tcp_key for g, a in view.arms.items()},
                                    "devices": {g: a.device for g, a in view.arms.items()},
                                    "calibrations": {g: a.calibration.ref for g, a in view.arms.items()
                                                     if a.calibration},
                                    "policies": {g: a.policy_ref for g, a in view.arms.items() if a.policy_ref},
                                    "group": self.group, "view_widths": self.split.sizes()})
            self.notice("已保存工作空间。重新启动时恢复场景并进入纯仿真。")
        except (OSError, ValueError, KeyError) as error:
            self.notice(error)

    def launch_training(self):
        import os
        import sys
        import subprocess
        from .records import ROOT
        if self.train is not None and self.train.poll() is None:
            self.notice("训练工具已打开")
            return
        self.train = subprocess.Popen([sys.executable, "-m", "control_arm.training"], cwd=ROOT.parent,
                                      creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0)

    def _result(self, result):
        name, args, value = result
        if name == "capture_limit":
            column, measured = value
            if column is not None and args[0] == self.group:
                self.pages["标定"].edits[args[1]][column].setText(f"{measured:.5f}")
        elif (name == "preview_model" and PAGES[self.stack.currentIndex()] == "模型"
              and args[1] == self.pages["模型"].tcp_request):
            self.preview_model = value
            self.pages["模型"].inspect(value)
        elif (name == "preview_tcp" and PAGES[self.stack.currentIndex()] == "模型"
              and args[2] == self.pages["模型"].tcp_request):
            self.preview_model = value
            self.notice("TCP 草案 · Ctrl＋左键移动，Ctrl＋右键旋转")
        elif (name == "preview_assembly" and PAGES[self.stack.currentIndex()] == "模型"
              and args[1] == self.pages["模型"].tcp_request):
            self.preview_model = value
            editor = self.pages["模型"].component_editor
            for entry in args[0]["instances"]:
                editor.set_interfaces(entry["model"], value.assembly.interfaces[entry["id"]])
            editor.status.setText("装配检查通过 · Ctrl＋左键平移，Ctrl＋右键旋转所选安装接口")
            self.notice("显示组件草案，运行场景保持原状态")
        elif name == "component_info":
            self.pages["模型"].component_editor.set_interfaces(args[0], value)
        elif (name == "preview_joints" and PAGES[self.stack.currentIndex()] == "模型"
              and args[2] == self.pages["模型"].tcp_request):
            self.preview_model = value
            self.notice(f"配置检查通过 · {len(value.groups)} 个控制组 · 当前运行配置未切换")
        elif name == "frames_at":
            model = self.pages["模型"]
            if args[2] == model.frame_request and value.session == self.worker.view.session:
                model.historical_frames = value
        elif name == "compatibility":
            model = self.pages["模型"]
            if args[1] == model.compatibility_request:
                model.show_compatibility(value)
        elif name in ("import_model", "save_scene", "save_tcp", "save_joints"):
            model = self.pages["模型"]
            model.archives()
            select_value(model.models, ("scene:" if name == "save_scene" else "model:")+value)
            self.notice(f"已保存版本 {value}，可预览或加载")
        elif name in ("save_pose", "export", "save_calibration"):
            if name == "save_calibration":
                hardware = self.pages["硬件"]
                hardware.archives()
                select_value(hardware.calib, value)
                self.notice(f"已保存标定 {value}")
            else:
                self.notice(f"已保存 {value}")
        elif name == "import_board_calibration":
            hardware = self.pages["硬件"]
            hardware.archives()
            select_value(hardware.calib, value)
            self.notice(f"已导入 {value}。核对实体臂后点击「确认本次零位」。")
        elif name in ("bundle_archive", "import_archive", "retire_archive", "register_device"):
            self.pages["硬件"].archives()
            self.pages["模型"].archives()
            if name == "register_device":
                select_value(self.pages["硬件"].device, value)
            self.notice(f"操作完成 · {value}")

    def _bind(self, view):
        if self.group not in view.arms:
            self.group = next(iter(view.arms))
        if self.bound is None or self.bound[0] != view.session:
            self.clear_model_preview()
        choices(self.arm, [(GROUP_LABELS.get(g, g), g) for g in view.arms], self.group)
        self.viewport.group = self.group
        for widget in self.pages.values():
            if hasattr(widget, "bind"):
                widget.bind(view, self.group)
        with silent(self.mode):
            select_value(self.mode, view.mode)
        self.bound = (view.session, self.group)

    def _render_view(self, view):
        scene = self.preview_model
        if scene is None:
            return view
        candidate = {g: SimpleNamespace(tcp_key=next(iter(scene.tcps[g]), None),
                                         manual=None, target=None) for g in scene.groups}
        return replace(view, session=f"preview-{id(scene)}", scene=scene,
                       mode="simulation", qpos=immutable(scene.data.qpos),
                       mocap=immutable(scene.data.mocap_pos), arms=candidate)

    def refresh(self):
        view = self.worker.view
        if (view.session, self.group) != self.bound:
            self._bind(view)
        while True:
            try:
                channel, payload = self.worker.results.get_nowait()
            except Empty:
                break
            if channel == "rows":
                self.history.add(payload)
            elif channel == "error":
                self.notice(payload)
                with silent(self.mode):
                    select_value(self.mode, view.mode)
            elif channel == "result":
                self._result(payload)
        group = self.group
        if group not in view.arms:
            return
        preview = " · 模型预览" if self.preview_model else " · 标定预览" if view.preview_group else ""
        status = view.arms[group].connection if view.mode == "hardware" else view.arms[group].owner
        self.scene_label.setText(f"{view.scene.name}  /  {status}{preview}")
        self.scene_label.setToolTip(view.status)
        show_pose_status = view.mode == "hardware" and self.preview_model is None
        self.pose_status.setVisible(show_pose_status)
        if show_pose_status:
            self.pose_status.setText("\n".join(f"{GROUP_LABELS.get(g, g)} · {arm.pose_status}"
                                              for g, arm in view.arms.items()))
        active = PAGES[max(0, self.stack.currentIndex())]
        now = monotonic()
        vision = self.pages["视觉"]
        vision.refresh(view, group, draw=active == "视觉")
        if active != "视觉" and now-self.last_plot >= .075:
            self.pages[active].refresh(view, group)
            self.last_plot = now
        if now-self.last_draw >= .065:
            try:
                self.viewport.draw(self._render_view(view))
            except Exception as error:
                self.render_error = error
                self.notice(f"三维渲染失败：{error}")
            self.last_draw = now

    def closeEvent(self, event):
        if hasattr(self, "timer"):
            self.timer.stop()
        self.pages["视觉"].stop()
        self.worker.close()
        self.viewport.close_renderer()
        super().closeEvent(event)
