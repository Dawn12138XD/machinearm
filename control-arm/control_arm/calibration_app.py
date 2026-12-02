"""start.bat -> Scene/model.py + calibration_feedback.py -> calibration editor.

ArmDraft/AxisDraft retain editable values by scene and arm. CalibrationWindow
captures one frame for the reference, previews verified feedback via viewport.py,
and passes independent mapping/limit saves to pose_calibration.py.
"""
import argparse
from dataclasses import dataclass, field, replace
from math import ceil, degrees, floor, radians
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W

from .backend.dm_motor_serial import JOINT_COUNT
from .backend.dm_motor_serial.h7 import CAN_OFFLINE, MAX_AGE, MOTOR_POSITION_MAX
from .backend.tracker.simulation import BALL_BODY
from .calibration_feedback import Read, ReadOnlyLink, capture, feedback_axis, ports
from .model import GROUP_LABELS, Scene
from .pose_calibration import Axis, CalibrationFile, Mapping, MotorLimits
from .records import Archive, digest
from .viewport import Viewport

TITLE = "机械臂映射标定"
DEFAULT_SCENE = "dual"
REFRESH_MS = 50
VERIFY_SPAN_DEG = 2.
TICKS_PER_DEG = 10
MODELS = {"dual": "双臂 · arm4_final_gripper", "arm4": "单臂 · arm4",
          "arm4_final_gripper": "单臂 · arm4_final_gripper", "arm4_final": "单臂 · arm4_final"}
STYLE = """
QMainWindow, QWidget#surface { background: #edf1f5; color: #17273a; }
QWidget { font-family: 'Microsoft YaHei UI'; font-size: 13px; }
QFrame#hero { background: #14263b; border-radius: 10px; }
QFrame#hero QLabel { color: #d5e4f4; }
QLabel#title { font-size: 25px; font-weight: 700; color: white; }
QFrame#panel, QWidget#editor { background: white; border: 1px solid #cdd8e4; border-radius: 8px; }
QScrollArea { background: white; border: 0; }
QLabel#section { font-size: 16px; font-weight: 700; color: #14263b; }
QLabel#column, QLabel#hint { color: #465d76; }
QLabel#column { font-size: 12px; font-weight: 700; }
QLabel#viewport { background: #192a3c; color: white; border-radius: 8px; }
QLabel#notice { color: #244c77; }
QPushButton { background: #f0f5fb; border: 1px solid #cbd9e8; border-radius: 5px; padding: 5px 9px; }
QPushButton:hover { background: #dfeeff; }
QPushButton#primary { background: #1765af; border-color: #1765af; color: white; }
QPushButton#primary:hover { background: #12548f; }
QPushButton:disabled { background: #f2f4f6; color: #798391; border-color: #dde2e8; }
QComboBox, QDoubleSpinBox, QLineEdit { background: white; padding: 3px; min-height: 21px; }
"""


@dataclass
class AxisDraft:
    angle: float
    motor: int | None
    direction: int = 1
    ratio: str = "1"
    limits: list = field(default_factory=lambda: ["", "", ""])


@dataclass
class ArmDraft:
    axes: dict
    port: object = None
    link: ReadOnlyLink | None = None
    device: str | None = None
    limits_device: str | None = None
    last: dict = field(default_factory=dict)


@dataclass
class Verification:
    values: dict
    observed: dict = field(default_factory=dict)


def bounds_text(bounds):
    return f"{bounds['min']:.3f}° ～ {bounds['max']:.3f}°" if bounds else "未得到"


class CalibrationViewport(Viewport):
    def home(self):
        super().home()
        if self.view is not None and len(self.view.scene.groups) == 2 and not self.view.scene.assembly:
            self.camera.distance = 1.55


class CalibrationWindow(W.QMainWindow):
    def __init__(self, archive, first_scene):
        super().__init__()
        self.archive = archive
        self.scene = self.file = self.group = self.verification = None
        self.saved_drafts = {}
        self.available_ports = []
        self.drafts = self.rows = {}
        self.paint_key = None
        self.setWindowTitle(TITLE)
        self.resize(1470, 905)
        self.setMinimumSize(1120, 685)
        self.setStyleSheet(STYLE)

        surface = W.QWidget(objectName="surface")
        self.setCentralWidget(surface)
        main = W.QVBoxLayout(surface)
        main.setContentsMargins(16, 14, 16, 12)
        main.setSpacing(10)
        hero = W.QFrame(objectName="hero")
        banner = W.QVBoxLayout(hero)
        banner.setContentsMargins(17, 11, 17, 11)
        banner.addWidget(W.QLabel(TITLE, objectName="title"))
        banner.addWidget(W.QLabel("对齐模型姿态、核对真实反馈，并为各关节分别保存电机限位。"))
        main.addWidget(hero)

        panel = W.QFrame(objectName="panel")
        bar = W.QHBoxLayout(panel)
        self.model_choice, self.arm_choice, self.port_choice = (W.QComboBox() for _ in range(3))
        for text, choice in (("模型 / 场景", self.model_choice), ("标定对象", self.arm_choice),
                             ("硬件串口", self.port_choice)):
            bar.addWidget(W.QLabel(text))
            choice.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.setMinimumContentsLength(11)
            bar.addWidget(choice, 1)
        self.button(bar, "刷新串口", self.refresh_ports)
        self.connect_button = self.button(bar, "连接只读", self.toggle_link, primary=True)
        self.connection = W.QLabel()
        bar.addWidget(self.connection)
        main.addWidget(panel)

        split = W.QSplitter(C.Qt.Orientation.Horizontal)
        main.addWidget(split, 1)
        left = W.QWidget()
        preview = W.QVBoxLayout(left)
        preview.setContentsMargins(0, 0, 3, 0)
        tool = W.QHBoxLayout()
        self.preview_title = W.QLabel(objectName="section")
        tool.addWidget(self.preview_title, 1)
        self.button(tool, "重置视角", lambda: self.viewport.home())
        preview.addLayout(tool)
        self.viewport = CalibrationViewport(self.view)
        self.viewport.axes = False
        preview.addWidget(self.viewport, 1)
        self.hint(preview, "左键拖动旋转 · 右键拖动平移 · 滚轮缩放。蓝色连杆为当前标定对象。")
        split.addWidget(left)

        self.editor = W.QSplitter(C.Qt.Orientation.Vertical)
        self.editor.setMinimumWidth(635)
        self.editor.setChildrenCollapsible(False)
        split.addWidget(self.editor)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 6)
        self.notice = self.hint(main, "选择当前机械臂对应的串口。连接后只查询角度。", "notice")
        self.output = self.hint(main, "")
        self.output.setTextInteractionFlags(C.Qt.TextInteractionFlag.TextSelectableByMouse)

        choices = dict(MODELS)
        choices.update({f"scene:{ref}": f"装配 · {ref}" for ref in archive.list("scenes")})
        choices.update({f"model:{ref}": f"模型 · {ref}" for ref in archive.list("models")})
        if first_scene not in choices:
            raise ValueError(f"找不到模型或场景 {first_scene}")
        for name, label in choices.items():
            self.model_choice.addItem(label, name)
        self.model_choice.setCurrentIndex(self.model_choice.findData(first_scene))
        self.load_scene(first_scene)
        self.model_choice.currentIndexChanged.connect(lambda: self.change_scene(self.model_choice.currentData()))
        self.arm_choice.currentIndexChanged.connect(lambda: self.select_arm(self.arm_choice.currentData()))
        self.port_choice.currentIndexChanged.connect(self.choose_port)
        self.refresh_ports()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(REFRESH_MS)

    @staticmethod
    def button(layout, title, action, *, primary=False):
        button = W.QPushButton(title, objectName="primary" if primary else "")
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    @staticmethod
    def hint(layout, message, name="hint"):
        label = W.QLabel(message, objectName=name, wordWrap=True)
        layout.addWidget(label)
        return label

    @property
    def arm(self):
        return self.drafts[self.group]

    def load_scene(self, name):
        scene = Scene(name, self.archive)
        if not (scene.builtin or scene.assembly_config is not None or scene.joint_layout is not None):
            raise ValueError("请先在工作台「模型 → 关节管理」明确保存控制组，再加载这个模型")
        groups = {g: {j.key: Axis(degrees(scene.model.jnt_range[j.id, 0]),
                                 degrees(scene.model.jnt_range[j.id, 1]))
                      for j in scene.axes[g]} for g in scene.groups}
        if any(not entries for entries in groups.values()):
            raise ValueError("控制组缺少可标定的旋转关节")
        version = digest(repr((scene.model_ref, scene.tcp_base_hash,
                               [scene.registry.signature(g) for g in scene.groups])).encode())
        file = CalibrationFile.for_scene(self.archive.root / "pose_calibration", name, version, groups)
        for draft in self.drafts.values():
            self.disconnect(draft)
        scene.inactive_markers.update(scene.markers.values())
        scene.inactive_markers.add(BALL_BODY)
        # Discard interactive targets in the shared viewer.
        scene.stereo_mocap = None
        self.scene, self.file = scene, file
        self.joints = {g: {j.key: j for j in scene.axes[g]} for g in scene.groups}
        self.view_arms = {g: SimpleNamespace(target=None, source=None) for g in scene.groups}
        self.drafts = self.saved_drafts.get(file.path)
        if self.drafts is None:
            self.drafts = self.make_drafts()
            self.saved_drafts[file.path] = self.drafts
        self.group = None
        with C.QSignalBlocker(self.arm_choice):
            self.arm_choice.clear()
            for group in scene.groups:
                self.arm_choice.addItem(GROUP_LABELS.get(group, group), group)
        self.arm_choice.setEnabled(len(scene.groups) > 1)
        self.select_arm(scene.groups[0])
        self.update_output()

    def change_scene(self, name):
        try:
            self.load_scene(name)
            self.notice.setText("场景已加载。选臂后可编辑预览，连接对应串口后查看电机反馈。")
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            with C.QSignalBlocker(self.model_choice):
                self.model_choice.setCurrentIndex(self.model_choice.findData(self.scene.name))
            self.error(exc)

    def make_drafts(self):
        result = {}
        for group, joints in self.joints.items():
            mapping, limits = (self.file.arms[group][key] for key in ("mapping", "limits"))
            draft = result[group] = ArmDraft({}, limits_device=limits[0] if limits else None)
            for key, joint in joints.items():
                m_id, ref = mapping[2].get(key, (None, None)) if mapping else (None, None)
                l_id, bounds = limits[2].get(key, (None, None)) if limits else (None, None)
                default_motor = joint.motor + 1 if joint.motor is not None else None
                motor = m_id or l_id or (None if mapping else default_motor)
                axis = draft.axes[key] = AxisDraft(ref.q0 if ref else degrees(self.scene.default_q[joint.qpos]),
                                                  motor, ref.direction if ref else 1, repr(ref.ratio) if ref else "1")
                if bounds and l_id == motor and (ref is None or mapping[0] == limits[0]):
                    axis.limits = ["" if x is None else str(x) for x in (bounds.min, bounds.max, bounds.margin)]
        return result

    def select_arm(self, group):
        if group is None:
            return
        self.group, self.verification = group, None
        self.viewport.group = group
        model = self.scene.model
        owner = {int(model.jnt_bodyid[j.id]): g for g, joints in self.joints.items() for j in joints.values()}
        for body in range(1, model.nbody):
            owner.setdefault(body, owner.get(int(model.body_parentid[body])))
        self.viewport.highlight_bodies = frozenset(body for body, arm in owner.items() if arm == group)
        self.rebuild_editor()
        self.fill_ports()
        self.paint_key = None
        self.update_output()
        self.refresh_status(monotonic())

    def rebuild_editor(self):
        while self.editor.count():
            expired = self.editor.widget(0)
            expired.setParent(None)
            expired.deleteLater()
        content, mapping = self.editor_section("姿态映射",
                                              "安全支撑实体并保持静止。先选电机 ID，再拖动或输入模型角、核对方向倍率，最后保存参考。")
        limit_content, limits = self.editor_section("独立电机限幅",
                                                    "手填电机原始上下限，或在安全边界静止时按「取当前」。"
                                                    "留空表示未设置。模型余量填写已验证的角度。")
        for i, label in enumerate(("关节", "电机 ID", "模型角 (°)", "电机实测 (°)", "方向", "倍率")):
            mapping.addWidget(W.QLabel(label, objectName="column"), 0, i)
        mapping.setColumnStretch(2, 1)
        for i, label in enumerate(("关节", "电机实测 (°)", "下限 (°)", "上限 (°)", "模型余量 (°)")):
            limits.addWidget(W.QLabel(label, objectName="column"), 0, i)
        limits.setColumnStretch(2, 1)
        limits.setColumnStretch(3, 1)
        self.rows = {}
        for row, (key, draft) in enumerate(self.arm.axes.items(), 1):
            joint = self.joints[self.group][key]
            label = key.removeprefix(self.group + "_")
            if label == "joint8" and self.scene.builtin:
                label = "joint8 · 夹爪"
            axis = self.file.axes[self.group][key]
            self.add_axis(mapping, limits, row, key, label, joint.motor is None and
                          self.scene.builtin and label == "joint8 · 夹爪", axis, draft)
        actions = W.QHBoxLayout()
        content.addLayout(actions)
        self.zero_button = self.button(actions, "仿真归零", self.zero)
        self.save_mapping_button = self.button(actions, "保存姿态映射", self.save_mapping, primary=True)
        self.verify_button = self.button(actions, "映射验证", self.toggle_verification)
        actions.addStretch()
        self.verify_tools = W.QWidget()
        row = W.QHBoxLayout(self.verify_tools)
        row.setContentsMargins(0, 0, 0, 0)
        self.button(row, "记录对照姿态", self.record_pose)
        self.button(row, "确认验证通过", self.confirm_verification)
        self.progress = W.QLabel()
        row.addWidget(self.progress, 1)
        content.addWidget(self.verify_tools)
        self.verify_help = self.hint(content, "安全范围内手动摆多个不同姿态。每次静止且模型与实体吻合时记录。"
                                             "每个映射轴的电机角至少相差 2°，再确认通过。")
        limit_actions = W.QHBoxLayout()
        limit_content.addLayout(limit_actions)
        self.button(limit_actions, "保存限幅", self.save_limits, primary=True)
        self.button(limit_actions, "清空限幅草稿", self.clear_limits)
        limit_actions.addStretch()
        self.editor.setStretchFactor(0, 6)
        self.editor.setStretchFactor(1, 5)
        self.editor.setSizes([420, 350])
        self.update_mode()

    def editor_section(self, title, hint):
        panel = W.QWidget(objectName="editor")
        self.editor.addWidget(panel)
        content = W.QVBoxLayout(panel)
        content.setContentsMargins(12, 8, 12, 8)
        content.setSpacing(5)
        content.addWidget(W.QLabel(title, objectName="section"))
        self.hint(content, hint)
        scroll = W.QScrollArea(widgetResizable=True)
        scroll.setMinimumHeight(85)
        content.addWidget(scroll, 1)
        table = W.QWidget()
        table.setStyleSheet("background: white;")
        scroll.setWidget(table)
        grid = W.QGridLayout(table)
        grid.setContentsMargins(1, 0, 4, 0)
        grid.setVerticalSpacing(3)
        grid.setAlignment(C.Qt.AlignmentFlag.AlignTop)
        return content, grid

    def add_axis(self, mapping, limits, row, key, label, model_only, spec, draft):
        motor = W.QComboBox()
        motor.addItem("未安装" if model_only else "未分配", None)
        for index in range(1, JOINT_COUNT + 1):
            motor.addItem(str(index), index)
        motor.setCurrentIndex(draft.motor or 0)
        motor.setProperty("model_only", model_only)

        angle = W.QDoubleSpinBox(decimals=4, singleStep=.5, suffix="°", keyboardTracking=False)
        angle.setRange(ceil(spec.minimum * 10000) / 10000, floor(spec.maximum * 10000) / 10000)
        angle.setValue(draft.angle)
        draft.angle = angle.value()
        slider = W.QSlider(C.Qt.Orientation.Horizontal)
        slider.setRange(floor(spec.minimum * TICKS_PER_DEG), ceil(spec.maximum * TICKS_PER_DEG))
        slider.setValue(round(angle.value() * TICKS_PER_DEG))
        slider.valueChanged.connect(lambda x: angle.setValue(x / TICKS_PER_DEG))
        angle.valueChanged.connect(lambda x: self.set_angle(draft, slider, x))
        live_angle = W.QLabel()
        angle_box = W.QStackedWidget()
        angle_box.addWidget(angle)
        angle_box.addWidget(live_angle)
        preview = W.QWidget()
        layout = W.QHBoxLayout(preview)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(slider, 1)
        layout.addWidget(angle_box)
        actual = W.QLabel()
        direction = W.QComboBox()
        direction.addItem("+", 1)
        direction.addItem("−", -1)
        direction.setCurrentIndex(draft.direction < 0)
        direction.currentIndexChanged.connect(lambda: setattr(draft, "direction", direction.currentData()))
        ratio = W.QLineEdit(draft.ratio)
        ratio.setMaximumWidth(61)
        ratio.textChanged.connect(lambda text: setattr(draft, "ratio", text))
        for col, cell in enumerate((W.QLabel(label), motor, preview, actual, direction, ratio)):
            mapping.addWidget(cell, row, col)

        current = W.QLabel()
        limits.addWidget(W.QLabel(label), row, 0)
        limits.addWidget(current, row, 1)
        entries, capture_buttons = [], []
        for col, value in enumerate(draft.limits):
            entry = W.QLineEdit(value, placeholderText="未设置")
            entry.textChanged.connect(lambda value, col=col: draft.limits.__setitem__(col, value))
            cell = W.QHBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(entry, 1)
            if col < 2:
                capture_buttons.append(self.button(cell, "取当前",
                                                   lambda unused=False, col=col: self.capture_limit(key, col)))
            else:
                entry.setMaximumWidth(82)
            entries.append(entry)
            limits.addLayout(cell, row, col + 2)
        self.rows[key] = SimpleNamespace(motor=motor, angle=angle, slider=slider, live=live_angle,
                                         angle_box=angle_box, actual=actual, current=current, direction=direction,
                                         ratio=ratio, limits=entries, capture=capture_buttons)
        motor.currentIndexChanged.connect(lambda: self.change_motor(key, motor.currentData()))

    @staticmethod
    def set_angle(draft, slider, angle):
        draft.angle = angle
        with C.QSignalBlocker(slider):
            slider.setValue(round(angle * TICKS_PER_DEG))

    def change_motor(self, key, motor):
        self.arm.axes[key].motor = motor
        entries = self.rows[key].limits
        if any(entry.text() for entry in entries):
            self.notice.setText(f"{key} 的电机 ID 已变更。原限幅草稿已清空，请为新电机填写；已保存档案仍保留。")
            for entry in entries:
                entry.clear()
        self.update_mode()

    def update_mode(self):
        verifying = self.verification is not None
        for key, row in self.rows.items():
            mapped = self.arm.axes[key].motor is not None
            row.angle_box.setCurrentIndex(verifying)
            row.slider.setEnabled(not verifying)
            row.motor.setEnabled(not verifying and not row.motor.property("model_only"))
            row.direction.setEnabled(mapped and not verifying)
            row.ratio.setEnabled(mapped and not verifying)
            for box in row.limits:
                box.setEnabled(mapped)
        self.zero_button.setEnabled(not verifying)
        self.save_mapping_button.setEnabled(not verifying)
        self.verify_button.setText("返回编辑" if verifying else "映射验证")
        self.verify_tools.setVisible(verifying)
        self.verify_help.setVisible(verifying)
        self.preview_title.setText(f"{self.arm_choice.currentText()} · {'实测映射验证' if verifying else '模型姿态预览'}")

    def refresh_ports(self):
        try:
            self.available_ports = ports()
            self.fill_ports()
        except OSError as exc:
            self.error(exc)

    def fill_ports(self):
        selection = self.arm.port
        with C.QSignalBlocker(self.port_choice):
            self.port_choice.clear()
            self.port_choice.addItem("选择 COM", None)
            for port in self.available_ports:
                self.port_choice.addItem(f"{port.name} · {port.description}", port)
            if selection and self.port_choice.findData(selection) < 0:
                self.port_choice.addItem(f"{selection.name} · 上次选择", selection)
            self.port_choice.setCurrentIndex(max(0, self.port_choice.findData(selection)))

    def choose_port(self):
        self.disconnect(self.arm)
        self.arm.port = self.port_choice.currentData()
        self.arm.device = None
        self.arm.last.clear()
        self.verification = None
        self.update_mode()

    def toggle_link(self):
        draft = self.arm
        if draft.link:
            failed = draft.link.read.status.startswith("串口故障")
            self.disconnect(draft)
            if not failed:
                self.notice.setText("已释放串口。重新连接后可继续读取反馈。")
                return
        port = draft.port
        if port is None:
            self.error(ValueError("请先选择当前机械臂的 COM，可刷新串口列表"))
            return
        if any(other.link and other.link.port.name == port.name
               for other in self.drafts.values() if other is not draft):
            self.error(ValueError("此 COM 已在另一标定对象使用，请为当前臂选择独立板卡"))
            return
        draft.device = None
        draft.last.clear()
        self.verification = None
        self.update_mode()
        draft.link = ReadOnlyLink(port)
        self.notice.setText("等待真实电机角度。若没有反馈，请检查板卡、CAN 和 COM，并关闭占用串口的面板。")

    @staticmethod
    def disconnect(draft):
        if draft.link:
            draft.link.close()
            draft.link = None

    def zero(self):
        for row in self.rows.values():
            row.angle.setValue(0.)
        self.notice.setText("所选臂已预览模型零角（按模型范围约束）。")

    def error(self, exc):
        self.notice.setText(f"操作未完成 · {exc}")

    def read(self):
        read = self.arm.link.read if self.arm.link else Read("串口已断开")
        if read.device_id and any(other.link and other.link.read.device_id == read.device_id
                                  for other in self.drafts.values() if other is not self.arm):
            raise ValueError("当前板卡身份与另一只臂重复，请核对串口和设备")
        return read

    def bindings(self):
        rows = {key: draft for key, draft in self.arm.axes.items() if draft.motor is not None}
        if not rows or len({row.motor for row in rows.values()}) != len(rows):
            raise ValueError("请至少分配一个电机 ID，同一只臂内 ID 不能重复")
        return rows

    def save_mapping(self):
        try:
            bindings = self.bindings()
            read = self.read()
            angles = capture(read, tuple(draft.motor for draft in bindings.values()), monotonic(), still=True)
            rows = {}
            for key, draft in bindings.items():
                try:
                    rows[key] = (draft.motor, Mapping(draft.angle, angles[draft.motor], draft.direction,
                                                     float(draft.ratio)))
                except ValueError as exc:
                    raise ValueError(f"{key} 的倍率须为有限正数") from exc
            if self.save("mapping", read.device_id, rows):
                self.notice.setText("姿态映射已保存。点击「映射验证」核对实体姿态；原电机限幅已保留。")
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.error(exc)

    def save(self, kind, device, rows):
        current = self.file.arms[self.group][kind]
        if current and current[0] != device:
            choice = W.QMessageBox.question(self, "确认更换标定设备",
                                            "所选板卡与已保存的设备不同。用所选板卡替换本项标定？",
                                            W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
                                            W.QMessageBox.StandardButton.No)
            if choice != W.QMessageBox.StandardButton.Yes:
                return False
        self.file.save(self.group, kind, device, rows)
        self.update_output()
        return True

    def check_limits_device(self, device):
        if self.arm.limits_device != device and any(any(d.limits) for d in self.arm.axes.values()):
            if self.arm.limits_device is not None:
                raise ValueError("限幅草稿来自另一设备。核对板卡，或清空限幅草稿后重新填写")
        if not device:
            raise ValueError("请先连接可识别的板卡，为限幅绑定设备")

    def capture_limit(self, key, side):
        try:
            motor = self.arm.axes[key].motor
            self.bindings()
            read = self.read()
            self.check_limits_device(read.device_id)
            angle = capture(read, (motor,), monotonic(), still=True)[motor]
            self.arm.limits_device = read.device_id
            self.rows[key].limits[side].setText(str(angle))
            self.notice.setText(f"已采集 {key} 电机 {motor} 的{'下限' if side == 0 else '上限'}，点击「保存限幅」写入。")
        except (OSError, ValueError) as exc:
            self.error(exc)

    def save_limits(self):
        try:
            bindings = self.bindings()
            read = self.read()
            device = read.device_id or self.arm.device
            if self.arm.port is None:
                known = self.file.arms[self.group]["limits"] or self.file.arms[self.group]["mapping"]
                device = known[0] if known else device
            self.check_limits_device(device)
            rows = {}
            for key, draft in bindings.items():
                try:
                    bounds = MotorLimits(*(float(value) if value.strip() else None for value in draft.limits))
                except ValueError as exc:
                    raise ValueError(f"{key} · {exc}") from exc
                if any(value is not None for value in (bounds.min, bounds.max, bounds.margin)):
                    rows[key] = (draft.motor, bounds)
            if self.save("limits", device, rows):
                self.arm.limits_device = device
                self.notice.setText("电机限幅已保存。完整限幅按当前匹配的映射换算为模型角。")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.error(exc)

    def clear_limits(self):
        for row in self.rows.values():
            for entry in row.limits:
                entry.clear()
        self.arm.limits_device = None
        self.notice.setText("已清空当前臂的限幅草稿。使用「保存限幅」才会更新档案。")

    def verified_read(self):
        section = self.file.arms[self.group]["mapping"]
        read = self.read()
        if not section or not section[2]:
            raise ValueError("请先保存当前臂的姿态映射")
        if read.device_id != section[0]:
            raise ValueError("请连接与已保存映射匹配的板卡")
        return read, section[2]

    def toggle_verification(self):
        if self.verification is not None:
            self.verification = None
            self.update_mode()
            self.notice.setText("已返回编辑，原模型预览草稿已恢复。")
            return
        try:
            read, rows = self.verified_read()
            angles = capture(read, tuple(motor for motor, _ in rows.values()), monotonic())
            values = {key: ref.to_model(angles[motor]) for key, (motor, ref) in rows.items()}
            for key, (motor, ref) in rows.items():
                draft = self.arm.axes[key]
                if (motor, ref.direction, ref.ratio) != (draft.motor, draft.direction, float(draft.ratio)):
                    raise ValueError("电机 ID、方向或倍率有未保存编辑，请先保存姿态映射")
            self.verification = Verification(values)
            self.update_mode()
            self.notice.setText("正在用真实电机角驱动所选模型。反馈失效时保持最后有效姿态。")
        except ValueError as exc:
            self.error(exc)

    def record_pose(self):
        try:
            read, rows = self.verified_read()
            angles = capture(read, tuple(motor for motor, _ in rows.values()), monotonic(), still=True)
            for key, (motor, ref) in rows.items():
                axis = self.file.axes[self.group][key]
                if not axis.minimum <= ref.to_model(angles[motor]) <= axis.maximum:
                    raise ValueError(f"{key} 的映射落在模型范围外，请返回编辑核对方向、倍率和参考角")
            for motor, angle in angles.items():
                lo, hi = self.verification.observed.get(motor, (angle, angle))
                self.verification.observed[motor] = (min(lo, angle), max(hi, angle))
            self.notice.setText("已记录当前姿态，继续摆放其他姿态，直到全部映射轴覆盖验证角度。")
        except ValueError as exc:
            self.error(exc)

    def observed_count(self):
        return sum(hi - lo >= VERIFY_SPAN_DEG for lo, hi in self.verification.observed.values())

    def confirm_verification(self):
        try:
            read, rows = self.verified_read()
            capture(read, tuple(motor for motor, _ in rows.values()), monotonic(), still=True)
            if self.observed_count() != len(rows):
                raise ValueError("请先记录多个吻合姿态，覆盖所有已映射电机")
            checked = {key: (motor, replace(ref, verified=True)) for key, (motor, ref) in rows.items()}
            if self.save("mapping", read.device_id, checked):
                self.notice.setText("已记录人工验证通过。满足映射、完整限幅和模型余量的轴已更新有效范围。")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.error(exc)

    def update_output(self):
        mapping, limits = (self.file.arms[self.group][key] for key in ("mapping", "limits"))
        counts = " · ".join(f"{label} v{section[1]}" if section else f"{label}未保存"
                            for label, section in (("映射", mapping), ("限幅", limits)))
        valid = 0
        for key, row in self.rows.items():
            data = self.file.get_joint_limits(self.group, key, device_id=limits[0]) if limits else {}
            mapped, effective = data.get("mapped_model_limits"), data.get("effective_control_limits")
            valid += bool(effective)
            for entry in row.limits:
                entry.setToolTip(f"已保存的换算范围  {bounds_text(mapped)}\n有效范围  {bounds_text(effective)}")
        self.output.setText(f"{counts} · {valid} 轴已计算有效范围  |  {self.file.path}")
        self.output.setToolTip(str(self.file.path))

    def refresh_status(self, now):
        for draft in self.drafts.values():
            read = draft.link.read if draft.link else Read("未连接")
            if read.device_id and draft.device != read.device_id:
                draft.device = read.device_id
                draft.last.clear()
            for motor in range(1, JOINT_COUNT+1):
                state = feedback_axis(read.sample, motor, now)
                if state:
                    draft.last[motor] = state.position_deg
        link = self.arm.link
        read = link.read if link else Read("已断开" if self.arm.last else "未连接")
        failed = read.status.startswith("串口故障")
        shown = read.status
        if read.sample and read.sample.at < now - MAX_AGE:
            shown += " · 反馈过期"
        elif read.sample and not read.device_id:
            shown += " · 身份未知"
        self.connection.setText(shown if not failed else "串口故障")
        self.connection.setToolTip(shown)
        self.port_choice.setEnabled(not link or failed)
        self.connect_button.setText("重连" if failed else "断开" if link else "连接只读")
        if self.verification:
            try:
                active, verified = self.verified_read()
            except ValueError:
                active, verified = Read("板卡不匹配"), self.file.arms[self.group]["mapping"][2]
            self.progress.setText(f"已覆盖 {self.observed_count()} / {len(verified)} 轴")
        for key, row in self.rows.items():
            motor = self.arm.axes[key].motor
            state = feedback_axis(read.sample, motor, now)
            last = self.arm.last.get(motor)
            if motor is None:
                text = row.motor.itemText(0)
            elif state:
                text = f"{state.position_deg:.3f}°"
            else:
                if read.sample and 0 <= now-read.sample.at <= MAX_AGE:
                    code = read.sample.states[motor-1].state
                    flag = "CAN 离线" if code == CAN_OFFLINE else f"故障 0x{code:02X}" if code not in (0, 1) else "过期"
                else:
                    flag = "过期" if last is not None else "等待反馈" if link and not failed else "断开"
                text = f"{last:.3f}° · {flag}" if last is not None else flag
            for label in (row.actual, row.current):
                label.setText(text)
            for button in row.capture:
                button.setEnabled(state is not None and bool(read.device_id))
            if self.verification:
                saved = verified.get(key)
                sample = feedback_axis(active.sample, saved[0], now) if saved else None
                if sample:
                    try:
                        self.verification.values[key] = saved[1].to_model(sample.position_deg)
                    except ValueError:
                        sample = None
                angle = self.verification.values.get(key)
                if angle is None:
                    row.live.setText("未映射")
                else:
                    axis = self.file.axes[self.group][key]
                    flag = " · 保持" if sample is None else "" if axis.minimum <= angle <= axis.maximum else " · 超范围"
                    row.live.setText(f"{angle:.4f}°{flag}")

    def view(self):
        qpos = self.scene.default_q.copy()
        for group, draft in self.drafts.items():
            for key, joint in self.joints[group].items():
                angle = draft.axes[key].angle
                if group == self.group and self.verification:
                    angle = self.verification.values.get(key, angle)
                qpos[joint.qpos] = radians(angle)
        return SimpleNamespace(session=f"calibration-{self.file.model_version}", scene=self.scene,
                               mode="hardware", arms=self.view_arms, qpos=qpos, mocap=self.scene.data.mocap_pos)

    def tick(self):
        self.refresh_status(monotonic())
        view = self.view()
        camera = self.viewport.camera
        key = (view.session, self.group, self.viewport.size(), view.qpos.tobytes(), camera.lookat.tobytes(),
               camera.distance, camera.azimuth, camera.elevation)
        if key == self.paint_key:
            return
        self.paint_key = key
        try:
            self.viewport.draw(view)
        except (RuntimeError, ValueError) as exc:
            self.viewport.setText("三维视图加载失败。调整窗口尺寸以重试。")
            self.error(exc)

    def closeEvent(self, event):
        self.timer.stop()
        for draft in self.drafts.values():
            self.disconnect(draft)
        self.viewport.close_renderer()
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--scene", default=DEFAULT_SCENE, help="内置场景或已保存的场景 / 模型版本")
    parser.add_argument("--local", type=Path, help="工作台的本地档案目录")
    parser.add_argument("--smoke", action="store_true", help="离屏渲染并退出，不打开串口")
    args = parser.parse_args(argv)
    if args.smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName(TITLE)
    app.setStyle("Fusion")
    try:
        window = CalibrationWindow(Archive(args.local) if args.local else Archive(), args.scene)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        if args.smoke:
            print(f"Calibration UI failed: {exc}", file=sys.stderr)
        else:
            W.QMessageBox.critical(None, TITLE, str(exc))
        return 1
    window.show()
    if args.smoke:
        def finish():
            image = window.viewport.pixmap()
            rendered = bool(window.viewport.renderer and image and not image.isNull())
            print(f"Calibration UI {'passed' if rendered else 'failed'}: "
                  f"{len(window.scene.groups)} groups, {len(window.rows)} selected axes")
            window.close()
            app.exit(0 if rendered else 1)

        C.QTimer.singleShot(240, finish)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
