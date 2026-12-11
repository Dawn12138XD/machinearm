"""New joint, space, calibration, telemetry, model, vision and device pages."""
from pathlib import Path
from queue import Empty

import numpy as np
import pyqtgraph as pg
import yaml
from scipy.spatial.transform import Rotation
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .backend.arm4_models import VARIANTS
from .assembly_editor import AssemblyEditor
from .backend.dm_motor_serial import list_serial_ports
from .backend.dm_motor_serial.h7 import CAN_OFFLINE
from .hardware import legacy_seed
from .joint_editor import JointEditor
from .model import GROUP_LABELS, import_model
from .policy import ROOT as POLICY_ROOT
from .records import ROOT
from .runtime import CAL_MIN_JOINT_DELTA_DEG
from .widgets import JointRow, Page, button, label, row, silent, spin


def choose_file(parent, description, pattern, initial="", save=False):
    picker = W.QFileDialog.getSaveFileName if save else W.QFileDialog.getOpenFileName
    return picker(parent, description, str(initial), pattern)[0]


def confirm(parent, message):
    return W.QMessageBox.question(parent, "确认操作", message) == W.QMessageBox.StandardButton.Yes


def item_value(box, default=None):
    value = box.currentData()
    return value if value is not None else default


def select_value(box, value):
    i = box.findData(value)
    if i >= 0:
        box.setCurrentIndex(i)


def choices(box, values, selected=None):
    with silent(box):
        box.clear()
        for text, value in values:
            box.addItem(text, value)
        select_value(box, selected)


class JointPage(Page):
    def __init__(self, window, readonly=False):
        title = "每轴反馈" if readonly else "关节角度控制"
        super().__init__(title, "角度以用户参考姿态为 0°。曲线显示参考和实际，反馈控件只读。")
        self.window, self.joint_rows = window, []
        self.readonly = readonly
        self.status = label()
        self.layout.addWidget(self.status)
        if not readonly:
            self.layout.addLayout(row(
                button("全部归零", lambda: window.group_call("move_pose"), True),
                button("停止", lambda: window.group_call("stop")),
                button("保存姿态", self.save_pose), button("加载姿态", self.load_pose)))
            self.layout.addLayout(row(
                button("开始失重示教", lambda: window.group_call("teach", True)),
                button("结束示教", lambda: window.group_call("teach", False)),
                button("保存示教", self.save_teach), button("回放", self.replay)))
        self.rows_layout = W.QVBoxLayout()
        self.layout.addLayout(self.rows_layout)
        self.finish()

    def bind(self, view, group):
        while self.rows_layout.count():
            self.rows_layout.takeAt(0).widget().deleteLater()
        self.joint_rows = []
        for i, joint in enumerate(view.scene.axes[group]):
            entry = JointRow(joint.key,
                             lambda value, k=i: self.window.call("set_joint", group, k, value,
                                                                  latest=("joint", group, k)),
                             lambda check, k=i: self.window.call("fix", group, k, check),
                             lambda torque, k=i: self.window.call("jog_teach", group, k, torque,
                                                                   latest=("teach", group, k)),
                             self.readonly)
            self.rows_layout.addWidget(entry)
            self.joint_rows.append(entry)

    def refresh(self, view, group):
        arm = view.arms[group]
        self.status.setText(f"{GROUP_LABELS.get(group, group)}  ·  {arm.owner}  ·  {arm.status}")
        for i, (entry, joint) in enumerate(zip(self.joint_rows, view.scene.axes[group])):
            entry.update_values(arm, joint, i, view.mode, view.preview_group is not None)
            entry.show_curve(self.window.history.get(view.session, group, joint.key), arm.q0[i])

    def save_pose(self):
        name, ok = W.QInputDialog.getText(self, "保存当前实测姿态", "姿态名称（字母或数字）")
        if ok and name:
            self.window.group_call("save_pose", name)

    def load_pose(self):
        path = choose_file(self, "加载姿态并执行", "姿态 (*.json)", ROOT / "poses")
        if path:
            self.window.group_call("load_pose", path)

    def save_teach(self):
        path = choose_file(self, "保存示教", "示教 (*.json)", "teach.json", save=True)
        if path:
            self.window.group_call("save_teach", path)

    def replay(self):
        path = choose_file(self, "选择示教轨迹", "示教 (*.json)")
        if path:
            self.window.group_call("replay", path)


class SpatialPage(Page):
    def __init__(self, window):
        super().__init__("空间点位控制", "选算法、目标来源和 TCP，设好目标后点「开始跟踪」。")
        self.window = window
        self.source, self.algorithm, self.frame, self.tcp = (W.QComboBox() for _ in range(4))
        for box in (self.frame, self.tcp):
            box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(18)
        choices(self.algorithm, [(key, key) for key in ("PSO", "PPO", "SAC")])
        self.source.activated.connect(lambda: window.group_call("set_source", item_value(self.source)))
        self.algorithm.activated.connect(lambda: window.group_call("choose_algorithm", self.algorithm.currentText()))
        self.frame.activated.connect(lambda: self.refresh_edit(force=True))
        self.tcp.activated.connect(lambda: window.group_call("set_tcp", item_value(self.tcp)))
        self.layout.addLayout(row(label("算法"), self.algorithm, label("目标来源"), self.source))
        self.layout.addLayout(row(label("表达参考系"), self.frame, label("TCP"), self.tcp))
        self.target_help = label("", "muted")
        self.layout.addWidget(self.target_help)
        self.xyz = [spin(-20, 20, decimals=4, step=.01) for _ in range(3)]
        self.rpy = [spin(-360, 360, decimals=2, step=5.) for _ in range(3)]
        self.pose = W.QCheckBox("使用姿态目标（固定轴 XYZ，°）")
        self.layout.addLayout(row(label("XYZ（m）"), *self.xyz))
        self.layout.addWidget(self.pose)
        self.layout.addLayout(row(label("RPY（°）"), *self.rpy))
        for widget in self.xyz+self.rpy:
            widget.valueChanged.connect(self.submit_target)
        self.pose.toggled.connect(lambda _: self.submit_target())
        self.layout.addLayout(row(button("对准当前 TCP", lambda: window.group_call("align_target")),
                                  button("开始跟踪", lambda: window.group_call("start_space"), True),
                                  button("停止", lambda: window.group_call("stop"))))
        self.status, self.position, self.metrics = label(), label(), label()
        for item in (self.status, self.position, self.metrics):
            self.layout.addWidget(item)
        self.particles = spin(8, 80, 24, 0, 1)
        self.iters = spin(4, 80, 16, 0, 1)
        self.layout.addLayout(row(label("PSO 粒子／迭代"), self.particles, self.iters,
                                  button("应用", lambda: window.group_call(
                                      "parameters", self.particles.value(), self.iters.value()))))
        self.layout.addLayout(row(button("加载策略包", self.choose_policy),
                                  button("加载迁入的旧权重", self.choose_legacy)))
        self.joints = JointPage(window, readonly=True)
        self.joints.setMinimumHeight(350)
        self.layout.addWidget(self.joints)
        self.finish()

    def bind(self, view, group):
        arm = view.arms[group]
        with silent(self.algorithm):
            select_value(self.algorithm, arm.algorithm)
        single_hardware = view.mode == "hardware" and len(view.arms) == 1
        sources = [("手动 XYZ／目标球" if single_hardware else "手动 XYZ", "manual")]
        if view.mode == "simulation":
            sources += [("仿真小球（真值）", "ball"), ("仿真双目（估计）", "stereo")]
        choices(self.source, sources, arm.source)
        frames = tuple(view.frames.transforms) if view.frames else ("world",)
        choices(self.frame, [(key, key) for key in frames], item_value(self.frame, "world"))
        candidates = view.scene.hardware_tcps(group) if view.mode == "hardware" else view.scene.tcps[group]
        if not candidates and view.mode == "simulation":
            candidates = view.scene.tcp_candidates(group)
        choices(self.tcp, [(key, key) for key in candidates], arm.tcp_key)
        self.update_target_help(view, arm)
        self.joints.bind(view, group)
        self.refresh_edit(force=True)

    def submit_target(self):
        current_source = item_value(self.source, "manual")
        if current_source == "stereo":
            return
        quat = None
        if self.pose.isChecked():
            xyzw = Rotation.from_euler("xyz", [w.value() for w in self.rpy], degrees=True).as_quat()
            quat = tuple(xyzw[[3, 0, 1, 2]])
        self.window.group_call("set_target", tuple(w.value() for w in self.xyz), quat,
                               item_value(self.frame, "world"), latest=("target", self.window.group))

    def refresh_edit(self, force=False):
        view, group = self.window.worker.view, self.window.group
        if group not in view.arms or (not force and any(w.hasFocus() for w in self.xyz+self.rpy)):
            return
        target = view.arms[group].manual
        xyz = np.asarray(target.xyz) if target else np.zeros(3)
        quat = target.quaternion if target else None
        frame = item_value(self.frame, "world")
        if frame != "world" and (not view.frames or frame not in view.frames.transforms):
            frame = "world"
        if frame != "world":
            xyz = view.frames.point(xyz, frame, "world")
        with silent(*self.xyz, *self.rpy, self.pose):
            for widget, value in zip(self.xyz, xyz):
                widget.setValue(float(value))
            self.pose.setChecked(quat is not None)
            if quat is not None:
                rotation = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])
                if frame != "world":
                    rotation = Rotation.from_matrix(view.frames.lookup(frame, "world")[:3, :3]) * rotation
                for widget, value in zip(self.rpy, rotation.as_euler("xyz", degrees=True)):
                    widget.setValue(value)

    def refresh(self, view, group):
        arm = view.arms[group]
        if view.frames and self.frame.count() == 1 and len(view.frames.transforms) > 1:
            choices(self.frame, [(key, key) for key in view.frames.transforms], "world")
        with silent(self.algorithm, self.tcp, self.source):
            select_value(self.algorithm, arm.algorithm)
            select_value(self.tcp, arm.tcp_key)
            select_value(self.source, arm.source)
        stereo = arm.source == "stereo"
        self.update_target_help(view, arm)
        for widget in self.xyz+[self.pose]:
            widget.setEnabled(not stereo)
        for widget in self.rpy:
            widget.setEnabled(not stereo and self.pose.isChecked())
        self.refresh_edit()
        target = arm.target.xyz if arm.target else None
        tcp = arm.tcp
        fmt = lambda a: "—" if a is None else ", ".join(f"{x:.4f}" for x in a)
        error = f"{np.linalg.norm(np.subtract(target, tcp))*1000:.1f} mm" if target and tcp else "—"
        self.position.setText(f"世界目标 {fmt(target)} m  |  TCP {fmt(tcp)} m  |  误差 {error}")
        self.status.setText(arm.status)
        if arm.metrics:
            error, angle, steps, ms, _ = arm.metrics
            text = f"逆解 {error*1000:.1f} mm，{steps} 代，{ms:.1f} ms"
            self.metrics.setText(text + (f"，姿态差 {np.rad2deg(angle):.1f}°" if angle is not None else ""))
        else:
            self.metrics.clear()
        self.joints.refresh(view, group)

    def update_target_help(self, view, arm):
        drag_help = ("「视图」模式下双击选球，Ctrl＋右键拖动，另按 Shift 在水平面移动。"
                     "勾选「使用姿态目标」后，Ctrl＋左键拖动可旋转。"
                     "指定世界平面或轴时，用 Ctrl＋左键平移、Ctrl＋右键旋转。")
        if view.mode == "hardware":
            text = "在 XYZ 栏输入所选参考系中的目标位置。确认零位并使能目标轴后，可启动跟踪。"
            if len(view.arms) == 1 and arm.algorithm == "PSO":
                if arm.tcp is None or view.preview_group:
                    text += " 连接并加载标定，等待姿态同步并退出标定预览后可拖动目标球。"
                else:
                    text = (f"{drag_help} 拖动时 XYZ 同步更新。确认零位并使能目标轴后点「开始跟踪」。"
                            "跟踪中拖球会更新实机目标。规划失败时查看下方状态，调整目标后重试。")
        elif arm.source == "stereo":
            text = "前往「视觉」，启动双目并在左右画面框选同一目标。定位成功后回到此页开始跟踪。"
        else:
            text = f"{drag_help} 初始球在 TCP。点「开始跟踪」后，拖动期间机械臂会持续跟随。"
            if view.scene.name == "dual":
                text = "左臂是蓝球，右臂是橙球。" + text
        if self.target_help.text() != text:
            self.target_help.setText(text)

    def choose_policy(self):
        refs = self.window.archive.list("policies")
        item, ok = W.QInputDialog.getItem(self, "策略包", "训练工具导出的版本", refs, editable=False)
        if ok and item:
            algorithm = item.split("-", 1)[0].upper()
            self.window.group_call("set_policy", algorithm, item)

    def choose_legacy(self):
        algo = self.algorithm.currentText()
        if algo not in ("PPO", "SAC"):
            self.window.notice("选择 PPO 或 SAC 后再加载")
            return
        path = choose_file(self, "旧检查点，仅供仿真验证", "PyTorch (*.pt)",
                           POLICY_ROOT / algo.lower() / "best_model.pt")
        if path:
            self.window.group_call("set_policy", algo, path, True)


class HardwarePage(Page):
    def __init__(self, window):
        super().__init__("硬件管理", "先选择与实体臂相符的场景。单台 arm4 用菜单 4 → 1，双臂分别选择左、右臂及各自 COM。")
        self.window = window
        self.binding = None
        self.port, self.device, self.calib = W.QComboBox(), W.QComboBox(), W.QComboBox()
        self.port.setEditable(True)
        self.device.currentIndexChanged.connect(self.select_device)
        self.layout.addLayout(row(label("串口"), self.port, button("刷新", self.ports)))
        self.layout.addLayout(row(label("设备档案"), self.device, button("刷新档案", self.archives)))
        self.layout.addLayout(row(button("连接并读取反馈", self.connect, True),
                                  button("断开", lambda: window.group_call("disconnect")),
                                  button("登记当前板卡", self.register)))
        self.layout.addLayout(row(label("标定档案"), self.calib,
                                  button("加载", self.load), button("确认本次零位", self.confirm)))
        self.save_flash = button("保存 H7 运动标定", self.import_board_calibration)
        self.layout.addLayout(row(self.save_flash, label("内置 arm4 · 三维同步后，需要控制实体运动时使用")))
        self.axis = W.QComboBox()
        self.layout.addLayout(row(self.axis, button("使能", lambda: self.enable(True)),
                                  button("失能", lambda: self.enable(False)),
                                  button("电机存零", self.hardware_zero)))
        self.state = label()
        self.raw = W.QTableWidget(7, 6)
        self.raw.setHorizontalHeaderLabels(["轴", "电机角 °", "速度 rad/s", "力矩 N·m", "温度 °C", "状态"])
        self.raw.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.raw.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.raw.setMinimumHeight(265)
        self.layout.addWidget(self.state)
        self.layout.addWidget(self.raw)
        self.finish()

    def ports(self):
        current = self.port.currentText().split(" · ", 1)[0].strip().upper()
        ports = list_serial_ports()
        choices(self.port, [(name + (" · 控制板" if match else ""), name)
                            for name, (_, match) in ports.items()], current)
        if current and current not in ports:
            self.port.setEditText(current)

    def compatible_archives(self, kind, fields):
        archive = self.window.archive
        matches = []
        for ref in archive.list(kind):
            try:
                metadata, _ = archive.load(kind, ref)
                if all(metadata[key] == value for key, value in fields.items()):
                    matches.append(ref)
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
                self.window.notice(f"档案 {ref} 读取失败：{error}")
        return matches

    def archives(self):
        device = item_value(self.device)
        self.refresh_archives(device, item_value(self.calib))
        if item_value(self.device) != device:
            self.port_hint()

    def refresh_archives(self, device, calibration):
        scene, group = self.binding
        refs = self.compatible_archives("devices", {"model_ref": scene.model_ref, "group": group,
                                                     "signature": scene.registry.signature(group)})
        choices(self.device, [("新设备／只读", None), *[(r, r) for r in refs]],
                device if device in refs else refs[0] if len(refs) == 1 else None)
        self.calibrations(calibration)

    def calibrations(self, selected=None):
        scene, group = self.binding
        device = item_value(self.device)
        refs = self.compatible_archives("calibrations", {"model_ref": scene.model_ref, "group": group,
                      "joint_sig": scene.registry.signature(group), "device": device}) if device else []
        choices(self.calib, [("选择标定版本", None), *[(r, r) for r in refs]],
                selected if selected in refs else refs[0] if len(refs) == 1 else None)

    def select_device(self):
        self.port_hint()
        self.calibrations()

    def bind(self, view, group):
        self.binding = view.scene, group
        self.ports()
        saved = self.window.requested_workspace
        arm = view.arms[group]
        self.refresh_archives(arm.device or saved.get("devices", {}).get(group),
                              arm.calibration.ref if arm.calibration else saved.get("calibrations", {}).get(group))
        self.port_hint()
        choices(self.axis, [("全部实体轴", None)]+[(j.key, i) for i, j in enumerate(
            view.scene.axes[group]) if j.motor is not None])

    def port_hint(self):
        ref = item_value(self.device)
        if ref is None:
            return
        try:
            fields, _ = self.window.archive.load("devices", ref)
            port = fields.get("port_hint")
            if port:
                index = self.port.findData(port)
                if index >= 0:
                    self.port.setCurrentIndex(index)
                else:
                    self.port.setEditText(port)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            self.window.notice(error)

    def refresh(self, view, group):
        arm = view.arms[group]
        self.save_flash.setEnabled(bool(view.scene.name == "arm4" and arm.device
                                       and arm.board_calibration and arm.board_calibration.calibrated
                                       and not arm.flash_busy and view.preview_group is None))
        hint = "选择 COM 后点击「连接并读取反馈」。已标定的单臂会自动同步姿态。"
        if arm.legacy_feedback:
            hint = ("若持续只有 0x81，请选择「新设备／只读」后重新连接。" if arm.device else
                    "0x81 用于查看三维姿态。使用原版 H7 时，下垂零位、方向与电机控制请在达妙网页操作。")
        elif arm.identity:
            if not arm.device:
                hint = "当前连接只读。需要运动时，请选择已有档案重新连接，或登记当前板卡。"
            elif not arm.calibration:
                hint = ("当前连接只读。核对视口姿态和板端限位后，可保存 H7 运动标定。" if arm.flash_pose else
                        "当前连接只读。可在标定页记录下垂零位，或加载已有标定版本。")
            elif not arm.confirmed:
                hint = "保持实体轴静止、失能，核对后点击「确认本次零位」。"
            else:
                hint = "本次零位已确认。选择实体轴后点击「使能」，在下表核对状态。"
        self.state.setText(f"{arm.connection}  ·  板卡 {arm.identity or '—'}  ·  档案 {arm.device or '—'}\n"
                           f"{arm.status}\n{hint}")
        for i in range(7):
            state = arm.raw[i] if i < len(arm.raw) else None
            if state is None:
                fields = ("—",)*5
            elif state.state == CAN_OFFLINE:
                fields = ("—",)*4 + ("CAN 离线",)
            else:
                fields = (f"{state.position_deg:.2f}", f"{state.velocity_rad_s:.3f}", f"{state.torque_nm:.2f}",
                          f"{state.mos_temp}/{state.coil_temp}", str(state.state))
            for j, value in enumerate((f"J{i+1}", *fields)):
                cell = self.raw.item(i, j)
                if cell is None:
                    self.raw.setItem(i, j, W.QTableWidgetItem(value))
                elif cell.text() != value:
                    cell.setText(value)

    def connect(self):
        port = self.port.currentText().split(" · ", 1)[0].strip()
        self.window.group_call("connect", port, item_value(self.device))

    def register(self):
        name, ok = W.QInputDialog.getText(self, "登记实体设备", "确认接线并输入设备 ID")
        if ok and name:
            self.window.group_call("register_device", name)

    def load(self):
        ref = item_value(self.calib)
        if ref:
            self.window.group_call("load_calibration", ref)

    def confirm(self):
        if confirm(self, "确认实体装配、关节传动和电机零点与标定一致。"):
            self.window.group_call("confirm_hardware")

    def import_board_calibration(self):
        margin, ok = W.QInputDialog.getDouble(
            self, "保存 H7 运动标定",
            "确认下垂零位与内置 arm4 一致、板端软限位适用于当前实体臂。输入每轴制动余量（°）。",
            2., .01, 180., 2)
        if ok:
            self.window.group_call("import_board_calibration", margin)

    def enable(self, enabled):
        if enabled and not confirm(self, "使能后电机会建立位置保持力矩。确认机械臂已支撑且工作区安全。"):
            return
        self.window.group_call("enable", enabled, item_value(self.axis))

    def hardware_zero(self):
        axis = item_value(self.axis)
        if axis is None:
            self.window.notice("电机存零要求选择单个实体轴")
            return
        if confirm(self, "确认该轴已失能、静止并位于机械零点。存零会使该板卡旧标定失效。"):
            self.window.group_call("hardware_zero", axis)


class CalibrationPage(Page):
    def __init__(self, window):
        super().__init__("关节标定", "先在硬件页连接板卡。内置 arm4 优先使用下垂零位和极性校正，其他装配可用工作台手动标定。")
        self.window = window
        self.flash_panel = W.QGroupBox("达妙 H7 板卡 Flash 标定")
        flash = W.QVBoxLayout(self.flash_panel)
        flash.addWidget(label("连接后读取 Flash 并同步内置 arm4。改零偏前，支撑实体臂，确认七轴失能静止并自然下垂。"
                              "翻转极性后手动转动所选轴，核对三维旋转方向。"))
        self.flash_read = button("读取板卡 Flash", lambda: window.group_call("refresh_board_calibration"))
        self.flash_capture = button("标定下垂零位", self.capture_hanging, True)
        self.flash_use = button("查看板卡姿态", lambda: window.group_call("use_board_pose"))
        flash.addLayout(row(self.flash_read, self.flash_capture, self.flash_use))
        self.flash_status = label("等待连接 H7 板卡")
        flash.addWidget(self.flash_status)
        self.flash_axis = W.QComboBox()
        self.flash_axis.addItems([f"J{i+1}" for i in range(7)])
        self.flash_details = label()
        flash.addLayout(row(self.flash_axis, self.flash_details))
        self.flash_flip = button("翻转所选轴极性", self.flip_polarity)
        self.flash_low = spin(-360., 360., decimals=1, step=.1)
        self.flash_high = spin(-360., 360., decimals=1, step=.1)
        self.flash_low.setAccessibleName("板端电机角下限")
        self.flash_high.setAccessibleName("板端电机角上限")
        self.flash_save = button("写入所选轴软限位", self.write_flash_limits)
        for control in (self.flash_read, self.flash_capture, self.flash_use, self.flash_flip,
                        self.flash_low, self.flash_high, self.flash_save):
            control.setEnabled(False)
        flash.addLayout(row(self.flash_flip, label("下限 °"), self.flash_low, label("上限 °"),
                            self.flash_high, self.flash_save))
        flash.addWidget(label("上下限使用电机角（-360° 至 +360°，间隔大于 5°）。写入失败时先核对反馈并重新读取。"
                              "需要工作台运动时，到硬件页保存 H7 运动标定并确认本次零位。"))
        self.flash_report = None
        self.flash_axis.currentIndexChanged.connect(self.show_flash_axis)
        self.layout.addWidget(self.flash_panel)
        self.enter = button("进入手动标定预览", lambda: window.group_call("begin_calibration"))
        self.exit = button("退出预览", lambda: window.call("finish_calibration"))
        self.layout.addLayout(row(self.enter, self.exit))
        self.manual_panel = W.QWidget()
        manual = W.QVBoxLayout(self.manual_panel)
        manual.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(self.manual_panel)
        self.manual_panel.hide()
        self.exit.hide()
        self.preview_box = W.QGroupBox("模型专用预览 · q（°）")
        self.preview_layout = W.QGridLayout(self.preview_box)
        self.preview = []
        manual.addWidget(self.preview_box)
        self.record_zero = button("确认并记录标定零位", self.capture_zero, True)
        manual.addWidget(self.record_zero)
        self.mapping = label("进入标定预览后，先将模型调到与实体零位一致的姿态。")
        manual.addWidget(self.mapping)
        self.direction_box = W.QGroupBox("逐轴采集正向和负向")
        directions = W.QVBoxLayout(self.direction_box)
        directions.addWidget(label("选轴并填转角绝对值。可先按预计角度预览。按模型 q 增大或减小的方向移动实体轴，保持其余轴在零位。停稳后填实测转角，点击对应的采集按钮。"))
        self.sample_axis = W.QComboBox()
        self.sample_axis.addItems([f"J{i+1}" for i in range(7)])
        self.sample_angle = spin(0., 360., decimals=2, step=.25)
        self.sample_angle.setSpecialValueText("待填写")
        self.sample_angle.setSuffix("°")
        self.sample_angle.setAccessibleName("距零位的实测关节转角")
        self.sample_angle.setToolTip(f"输入实际测得的关节转角，最少 {CAL_MIN_JOINT_DELTA_DEG:g}°。")
        directions.addLayout(row(label("实体轴"), self.sample_axis, label("距零位的实测关节转角"), self.sample_angle))
        directions.addLayout(row(button("预览正向", lambda: self.direction(1, False)),
                                 button("预览负向", lambda: self.direction(-1, False)),
                                 button("采集正向", lambda: self.direction(1, True)),
                                 button("采集负向", lambda: self.direction(-1, True))))
        manual.addWidget(self.direction_box)
        self.table = W.QTableWidget(7, 7)
        self.table.setHorizontalHeaderLabels(["电机轴", "反馈 °", "正向 Δ°", "负向 Δ°",
                                              "方向×倍率", "电机下限 °", "电机上限 °"])
        for column in (2, 3):
            self.table.horizontalHeaderItem(column).setToolTip("该方向采样时，电机反馈相对零位的变化（°）")
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(265)
        self.edits = []
        for i in range(7):
            for column, value in enumerate((f"J{i+1}", "—", "—", "—", "—")):
                item = W.QTableWidgetItem(value)
                item.setFlags(item.flags() & ~C.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, column, item)
            edits = [W.QLineEdit(), W.QLineEdit()]
            for column, edit in enumerate(edits, 5):
                self.table.setCellWidget(i, column, edit)
            self.edits.append(edits)
        self.sample_axis.currentIndexChanged.connect(lambda slot: self.table.selectRow(slot))
        self.table.currentCellChanged.connect(lambda row, *_: self.sample_axis.setCurrentIndex(row) if row >= 0 else None)
        manual.addWidget(self.table)
        self.limit_buttons = (button("采集所选轴下限", lambda: self.capture_limit(0)),
                              button("采集所选轴上限", lambda: self.capture_limit(1)),
                              button("载入旧电机限位", self.seed_legacy))
        manual.addLayout(row(*self.limit_buttons))
        self.margin = W.QLineEdit()
        self.margin.setPlaceholderText("填写一项或七项，如按轴填写时用逗号分隔")
        manual.addLayout(row(label("关节制动余量 °"), self.margin))
        self.save_button = button("保存完整标定", self.save, True)
        self.fast_button = button("一键更新软件零位", self.fast)
        manual.addLayout(row(self.save_button, self.fast_button))
        for control in (self.exit, self.record_zero, self.preview_box, self.direction_box,
                        self.save_button, self.fast_button, self.margin, *self.limit_buttons):
            control.setEnabled(False)
        self.finish()
        self.was_preview = False

    def bind(self, view, group):
        self.flash_report = None
        self.flash_axis.setCurrentIndex(0)
        while self.preview_layout.count():
            self.preview_layout.takeAt(0).widget().deleteLater()
        self.preview = []
        for i, joint in enumerate(view.scene.axes[group]):
            widget = spin(np.rad2deg(joint.lower), np.rad2deg(joint.upper),
                          np.rad2deg(view.qpos[joint.qpos]), 3, .25)
            slider = W.QSlider(C.Qt.Orientation.Horizontal)
            slider.setRange(0, 10000)
            low, high = np.rad2deg([joint.lower, joint.upper])
            slider.valueChanged.connect(lambda t, w=widget, lo=low, hi=high:
                                        w.setValue(lo+(hi-lo)*t/10000))
            widget.valueChanged.connect(self.adjust)
            widget.valueChanged.connect(lambda v, s=slider, lo=low, hi=high:
                                        self.sync_slider(s, v, lo, hi))
            self.preview.append((widget, slider))
            self.preview_layout.addWidget(label(joint.key), i, 0)
            self.preview_layout.addWidget(slider, i, 1)
            self.preview_layout.addWidget(widget, i, 2)
        self.was_preview = False

    @staticmethod
    def sync_slider(slider, value, lower, upper):
        with silent(slider):
            slider.setValue(round((value-lower)/(upper-lower)*10000))

    def refresh(self, view, group):
        arm = view.arms[group]
        active = view.preview_group == group
        draft = view.calibration_draft if active else None
        connected = view.mode == "hardware" and (arm.identity or arm.legacy_feedback)
        ready = connected and arm.device and arm.identity and view.preview_group is None
        board = self.flash_report if arm.flash_busy else arm.board_calibration
        if self.flash_report != board:
            self.flash_report = board
            self.show_flash_axis()
        editable = bool(ready and board and not arm.flash_busy)
        self.flash_read.setEnabled(bool(connected and view.preview_group is None and not arm.flash_busy))
        self.flash_use.setEnabled(bool(view.scene.name == "arm4" and arm.calibration and not arm.calibration.board_reference
                                       and ready and board and board.calibrated and not arm.flash_busy))
        self.flash_capture.setEnabled(editable)
        self.flash_flip.setEnabled(editable and board.calibrated)
        for control in (self.flash_low, self.flash_high, self.flash_save):
            control.setEnabled(editable)
        flash_state = ("已标定" if board.calibrated else "板卡尚未标定") if board else "等待板卡 Flash 回读"
        source = ("已保存的 H7 运动标定" if arm.calibration.board_reference else "手动标定档案") if arm.calibration else (
            "板卡 Flash 实时映射" if arm.flash_pose else "等待姿态映射")
        hint = ("当前为 0x81 只读反馈。原版 H7 使用达妙网页修改 Flash。" if arm.legacy_feedback else
                "登记当前板卡后可写入 Flash。" if connected and not arm.device else "")
        self.flash_status.setText(f"板卡 {arm.identity or '—'} · {flash_state} · {source}\n{arm.status}"
                                  + (f"\n{hint}" if hint else ""))
        self.flash_panel.setVisible(not active)
        self.manual_panel.setVisible(active)
        self.enter.setVisible(not active)
        self.exit.setVisible(active)
        self.enter.setEnabled(bool(ready and not arm.flash_busy))
        self.exit.setEnabled(active)
        self.record_zero.setEnabled(active and draft is None)
        self.preview_box.setEnabled(active and draft is None)
        self.direction_box.setEnabled(draft is not None)
        self.margin.setEnabled(draft is not None)
        for control in self.limit_buttons:
            control.setEnabled(draft is not None)
        self.fast_button.setEnabled(active and arm.calibration is not None and draft is None)
        complete = sum(draft.slope(i) is not None for i in range(7)) if draft else 0
        self.save_button.setEnabled(complete == 7)
        if draft:
            stage = ("七轴方向已核验。填好电机限位与制动余量，将实体七轴恢复到标定零位后保存。"
                     if complete == 7 else f"已记录标定零位。已核验 {complete}/7 轴。换轴前将上一轴恢复到零位。")
            self.mapping.setText(stage + " 如需重设零位，请退出预览后重来。")
        elif active:
            self.mapping.setText("先将实体臂摆到选定零位，并用上方角度框对齐模型，再点「确认并记录标定零位」。")
        else:
            self.mapping.setText("进入标定预览后，先将模型调到与实体零位一致的姿态。")
        if active and not self.was_preview:
            self.sample_angle.setValue(0.)
            self.sample_axis.setCurrentIndex(0)
            self.table.selectRow(0)
            current = arm.calibration
            for i, edits in enumerate(self.edits):
                values = (current.motor_min[i], current.motor_max[i]) if current else ("", "")
                for edit, value in zip(edits, values):
                    edit.setText(f"{value:.6g}" if current else "")
            self.margin.setText(", ".join(f"{angle:.6g}" for angle in np.rad2deg(current.margin)) if current else "")
        if active and (not self.was_preview or draft is not None):
            for (widget, slider), joint in zip(self.preview, view.scene.axes[group]):
                with silent(widget):
                    widget.setValue(np.rad2deg(view.qpos[joint.qpos]))
                self.sync_slider(slider, widget.value(), np.rad2deg(joint.lower), np.rad2deg(joint.upper))
        self.was_preview = active
        for i in range(7):
            state = arm.raw[i] if i < len(arm.raw) else None
            text = f"{state.position_deg:.2f}" if state and state.state != CAN_OFFLINE else "—"
            self.table.item(i, 1).setText(text)
            for column, sample in enumerate(draft.samples[i] if draft else (None, None), 2):
                self.table.item(i, column).setText(f"{sample.motor_deg:+.3f}" if sample else "—")
            slope = draft.slope(i) if draft else None
            self.table.item(i, 4).setText(f"{int(np.sign(slope)):+d} × {abs(slope):.4g}" if slope is not None else "—")

    def show_flash_axis(self):
        board = self.flash_report
        slot = self.flash_axis.currentIndex()
        if board:
            low, high = board.min_deg[slot], board.max_deg[slot]
            self.flash_details.setText(f"板卡回读  极性 {board.direction[slot]:+d}  零偏 {board.zero_deg[slot]:.2f}°  "
                                       f"软限位 [{low:.1f}°, {high:.1f}°]")
            self.flash_low.setValue(low)
            self.flash_high.setValue(high)
        else:
            self.flash_details.setText("极性、零偏、软限位待回读")

    def capture_hanging(self):
        if confirm(self, "确认实体臂已在既定自然下垂姿态，七轴均已失能并静止。板卡会以当前姿态更新 Flash 零偏。"):
            self.window.group_call("capture_board_hanging")

    def flip_polarity(self):
        slot = self.flash_axis.currentIndex()
        if confirm(self, f"确认 J{slot+1} 的旋转方向需翻转。板卡会将新极性写入 Flash。"):
            self.window.group_call("flip_board_polarity", slot)

    def write_flash_limits(self):
        board = self.flash_report
        slot = self.flash_axis.currentIndex()
        if board:
            limits = list(zip(board.min_deg, board.max_deg))
            limits[slot] = self.flash_low.value(), self.flash_high.value()
            if confirm(self, f"确认 J{slot+1} 的新范围位于实体臂安全行程内。板卡会写入七轴限位。"):
                self.window.group_call("save_board_limits", limits)

    def capture_zero(self):
        self.window.group_call("capture_calibration_zero", [widget.value() for widget, _ in self.preview])

    def direction(self, sign, capture):
        self.sample_angle.interpretText()
        method = "capture_calibration_direction" if capture else "preview_calibration_direction"
        self.window.group_call(method, self.sample_axis.currentIndex(), sign*self.sample_angle.value())

    def adjust(self):
        self.window.group_call("adjust_preview", [widget.value() for widget, _ in self.preview],
                               latest=("preview", self.window.group))

    def capture_limit(self, column):
        self.window.group_call("capture_limit", self.sample_axis.currentIndex(), ui_column=column)

    def seed_legacy(self):
        path = choose_file(self, "选择旧标定 JSON", "JSON (*.json)", ROOT / "legacy")
        if not path:
            return
        group = self.window.group
        selectable = ("left", "right") if group == "arm" else (group,)
        side, ok = W.QInputDialog.getItem(self, "来源臂", "选择旧标定所在侧", selectable, editable=False)
        if ok:
            try:
                _, _, _, lo, hi = legacy_seed(path, side, [0.]*7)
            except (KeyError, OSError, ValueError, TypeError) as error:
                self.window.notice(str(error))
                return
            for i, values in enumerate(zip(lo if lo is not None else [None]*7,
                                            hi if hi is not None else [None]*7)):
                for edit, value in zip(self.edits[i], values):
                    edit.setText(f"{value:.6g}" if value is not None and np.isfinite(value) else "")
            self.window.notice("已填入旧电机限位，请核对其适用于当前实体臂和电机基准")

    def save(self):
        try:
            values = [[float(edit.text()) if edit.text().strip() else np.nan for edit in edits]
                      for edits in self.edits]
            margin = [float(v) for v in self.margin.text().replace("，", ",").split(",")]
            if len(margin) == 1:
                margin *= 7
            if len(margin) != 7:
                raise ValueError()
        except ValueError:
            self.window.notice("电机限位和制动余量需填写数值，余量填写一项或七项")
            return
        self.window.group_call("save_calibration", *np.array(values).T, margin)

    def fast(self):
        if confirm(self, "确认实体臂已失能并静止在原标定参考姿态。将记录当前电机角作为软件零位。"):
            self.window.group_call("save_calibration", fast=True)


class MonitorPage(Page):
    def __init__(self, window):
        super().__init__("运动数据监测", "曲线、误差和导出共用同一控制会话的数据。硬件加速度由反馈速度差分估计。")
        self.window = window
        self.axes = W.QComboBox()
        self.quantity = W.QComboBox()
        self.plots = {
            "角度（°）": ("goal_rad", "ref_rad", "actual_rad"),
            "速度（rad/s）": ("ref_rad_s", "actual_rad_s"),
            "加速度（rad/s²）": ("ref_rad_s2", "actual_accel_rad_s2"),
            "参考−实际（°）": ("error_rad",),
            "力矩（N·m）": ("torque_nm",),
            "温度（°C）": ("mos_c", "coil_c"),
            "通信观测年龄（s）": ("feedback_age_s",),
            "策略输出": ("action_raw",),
        }
        self.quantity.addItems(self.plots)
        self.stats = label()
        self.layout.addLayout(row(self.axes, self.quantity, button("导出 CSV / JSON", self.export)))
        self.plot = pg.PlotWidget(background="#ffffff")
        self.plot.setMinimumHeight(330)
        self.plot.setLabel("bottom", "距最新样本", units="s")
        self.plot.showGrid(x=True, y=True, alpha=.22)
        self.legend = self.plot.addLegend()
        self.layout.addWidget(self.plot)
        self.layout.addWidget(self.stats)
        self.finish()

    def bind(self, view, group):
        choices(self.axes, [(j.key, j.key) for j in view.scene.axes[group]])
        self.axes.addItem("多轴实际角度", "*")

    def refresh(self, view, group):
        qty, key = self.quantity.currentText(), item_value(self.axes)
        if not key:
            return
        colors = ("#6b66e8", "#d07132", "#007c8d", "#008d57", "#9d3e84", "#516481", "#b33d57", "#5a5088")
        self.plot.clear()
        sources = {}
        arm = view.arms[group]
        if key == "*":
            for i, joint in enumerate(view.scene.axes[group]):
                sources[joint.key] = (self.window.history.get(view.session, group, joint.key),
                                      "actual_rad", arm.q0[i], True)
        else:
            data = self.window.history.get(view.session, group, key)
            base = arm.q0[arm.keys.index(key)] if key in arm.keys else 0.
            for column in self.plots[qty]:
                sources[column] = (data, column, base if qty == "角度（°）" else 0., "°" in qty and "C" not in qty)
        for i, (name, (data, column, zero, angle)) in enumerate(sources.items()):
            if not data:
                continue
            t = np.array([r["t_s"] for r in data])
            values = np.array([r[column] if r[column] is not None else np.nan for r in data])
            if angle:
                values = np.rad2deg(values-zero)
            self.plot.plot(t-t[-1], values, pen=pg.mkPen(colors[i % len(colors)], width=1.8),
                           name=name, connect="finite")
        data = self.window.history.get(view.session, group, key)
        good = np.array([r["error_rad"] for r in data if r["valid"] and np.isfinite(r["error_rad"])])
        age = [r["feedback_t_s"] for r in data if r["feedback_t_s"] is not None]
        hz = (len(set(age))-1)/(max(age)-min(age)) if len(set(age)) > 1 else None
        metrics = f"RMSE {np.rad2deg(np.sqrt(np.mean(good**2))):.3f}° · 最大误差 {np.rad2deg(max(abs(good))):.3f}°" if len(good) else "缺少有效样本"
        self.stats.setText(metrics + (f" · 可见反馈约 {hz:.1f} Hz" if hz else ""))

    def export(self):
        path = choose_file(self, "导出当前会话", "CSV (*.csv);;JSON (*.json)",
                           "arm-telemetry.csv", save=True)
        if path:
            self.window.call("export", path)


class ModelPage(Page):
    def __init__(self, window):
        super().__init__("模型与场景", "导入后先检查关节、执行器和 TCP，再加载。版本切换会结束所有任务。")
        self.window = window
        self.models = W.QComboBox()
        self.report = label()
        self.compatibility_report = label()
        self.compatibility_request = 0
        self.layout.addLayout(row(self.models, button("刷新", self.archives),
                                  button("导入 MJCF / URDF", self.register)))
        self.layout.addLayout(row(button("预览选中模型", self.preview),
                                  button("兼容性检查", self.compatibility),
                                  button("结束预览", window.clear_model_preview),
                                  button("加载场景", self.load, True)))
        self.models.currentIndexChanged.connect(self.clear_compatibility)
        self.layout.addWidget(self.compatibility_report)
        self.layout.addWidget(self.report)
        self.joint_editor = JointEditor(self)
        self.layout.addWidget(self.joint_editor)
        self.component_editor = AssemblyEditor(self)
        self.layout.addWidget(self.component_editor)
        self.tcp_source = None
        self.tcp_request = 0
        self.tcp_group, self.tcp_anchor = W.QComboBox(), W.QComboBox()
        self.tcp_id = W.QLineEdit("tool")
        self.tcp_id.setPlaceholderText("TCP ID")
        self.tcp_group.activated.connect(self.tcp_anchors)
        self.tcp_xyz = [spin(-20, 20, decimals=4, step=.001) for _ in range(3)]
        self.tcp_rpy = [spin(-360, 360, decimals=2, step=1.) for _ in range(3)]
        self.tcp_default = W.QCheckBox("设为本组默认 TCP")
        tools = W.QGroupBox("固定 TCP 草案")
        tcp_layout = W.QVBoxLayout(tools)
        tcp_layout.addWidget(label("在当前模型或预览模型选锚点。编辑局部 XYZ / RPY，预览后可在三维视口拖动。"))
        tcp_layout.addLayout(row(self.tcp_group, self.tcp_anchor, self.tcp_id))
        tcp_layout.addLayout(row(label("XYZ（m）"), *self.tcp_xyz))
        tcp_layout.addLayout(row(label("RPY（°）"), *self.tcp_rpy))
        tcp_layout.addWidget(self.tcp_default)
        tcp_layout.addLayout(row(button("预览 TCP", self.preview_tcp), button("恢复零偏移", self.reset_tcp),
                                 button("取消草案", self.cancel_tcp), button("另存模型版本", self.save_tcp)))
        self.layout.addWidget(tools)
        frames = W.QGroupBox("运行坐标关系")
        frame_layout = W.QVBoxLayout(frames)
        self.frame_a, self.frame_b = W.QComboBox(), W.QComboBox()
        self.frame_a.setMinimumContentsLength(15)
        self.frame_b.setMinimumContentsLength(15)
        self.frame_names = ()
        self.frame_request = 0
        self.historical_frames = None
        self.frame_time = W.QLineEdit()
        self.frame_time.setPlaceholderText("采样时刻（单调时钟 s）")
        self.frame_sample = label()
        self.relation = label()
        frame_layout.addLayout(row(label("参考系"), self.frame_a, label("部件"), self.frame_b))
        frame_layout.addLayout(row(self.frame_time, button("取当前时刻", self.copy_frame_time),
                                   button("查历史", self.query_frame_time), button("实时", self.live_frames)))
        frame_layout.addWidget(self.frame_sample)
        frame_layout.addWidget(self.relation)
        self.layout.addWidget(frames)
        self.assembly = W.QPlainTextEdit()
        self.assembly.setMaximumHeight(190)
        self.assembly.setPlainText(
            "torso: true\narms:\n"
            "  left: {variant: arm4_final_gripper, xyz_m: [0, 0.16, 0], quaternion_wxyz: [0.7071067812, -0.7071067812, 0, 0]}\n"
            "  right: {variant: arm4_final_gripper, xyz_m: [0, -0.16, 0], quaternion_wxyz: [0.7071067812, 0.7071067812, 0, 0]}\n")
        self.layout.addWidget(label("双臂装配预设 · 安装偏移相对躯干原点（m），四元数顺序 wxyz"))
        self.layout.addWidget(self.assembly)
        self.layout.addLayout(row(button("验证并另存装配", self.save),
                                  button("保存工作空间", window.save_workspace)))
        self.layout.addLayout(row(button("导入版本包", self.import_bundle),
                                  button("导出版本包", self.export_bundle),
                                  button("归档版本", self.retire)))
        self.finish()
        self.archives()

    def archives(self):
        available = [("双臂 · arm4 final gripper", "dual"), *[(key, key) for key in VARIANTS]]
        for kind, prefix in (("models", "model:"), ("scenes", "scene:")):
            available.extend((ref, prefix+ref) for ref in self.window.archive.list(kind))
        choices(self.models, available, item_value(self.models))
        self.component_editor.refresh_assets()

    def bind(self, view, group):
        self.archives()
        with silent(self.models):
            select_value(self.models, view.scene.name)
        self.inspect(view.scene)
        if self.historical_frames and self.historical_frames.session != view.session:
            self.live_frames()

    def inspect(self, scene):
        self.joint_editor.inspect(scene)
        rows = []
        for j in scene.registry.joints:
            if j.actuator < 0:
                rows.append(f"{j.key} 关节类型 {j.joint_type} · 无已识别的位置执行器")
            else:
                rows.append(f"{j.key}  qpos={j.qpos}  qvel={j.dof}  actuator={j.actuator}  gear={j.gear:g}")
        self.report.setText(f"{scene.name}  ·  {len(scene.registry.joints)} 个关节\n" +
                            "\n".join(rows))
        group = item_value(self.tcp_group)
        self.tcp_source = scene
        choices(self.tcp_group, [(GROUP_LABELS.get(g, g), g) for g in scene.groups],
                group or self.window.group)
        self.tcp_anchors()

    def tcp_anchors(self):
        group = item_value(self.tcp_group)
        names = self.tcp_source.tcp_candidates(group) if self.tcp_source else ()
        selected = item_value(self.tcp_anchor)
        if selected not in names and self.tcp_source and group:
            selected = next((key for key in self.tcp_source.tcps[group] if key in names), None)
        choices(self.tcp_anchor, [(key, key) for key in names], selected)

    def refresh(self, view, group):
        frames = self.historical_frames or view.frames
        names = tuple(frames.transforms) if frames else ()
        if self.frame_names != names:
            default = view.arms[group].tcp_key
            choices(self.frame_a, [(key, key) for key in names], item_value(self.frame_a, "world"))
            choices(self.frame_b, [(key, key) for key in names], item_value(self.frame_b, default))
            self.frame_names = names
        if frames is None:
            self.frame_sample.clear()
            self.relation.setText("无新鲜反馈坐标")
            return
        mode = "历史" if self.historical_frames else "实时"
        self.frame_sample.setText(f"{mode}采样 {frames.timestamp:.9f} s")
        a, b = item_value(self.frame_a), item_value(self.frame_b)
        if a is not None and b is not None:
            pose = frames.lookup(a, b, session=view.session)
            quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
            fmt = lambda values: ", ".join(f"{v:+.4f}" for v in values)
            self.relation.setText(f"XYZ {fmt(pose[:3, 3])} m\n四元数 wxyz {fmt(quat)}\n"
                                  f"部件局部 +Z {fmt(pose[:3, 2])}")

    def copy_frame_time(self):
        frames = self.window.worker.view.frames
        if frames is not None:
            self.frame_time.setText(f"{frames.timestamp:.9f}")
        else:
            self.window.notice("当前没有有效坐标采样")

    def query_frame_time(self):
        try:
            timestamp = float(self.frame_time.text())
        except ValueError:
            self.window.notice("输入采样时刻的秒数")
            return
        self.live_frames()
        self.window.call("frames_at", self.window.worker.view.session, timestamp, self.frame_request)

    def live_frames(self):
        self.frame_request += 1
        self.historical_frames = None

    def tcp_entry(self):
        scene, group, anchor = self.tcp_source, item_value(self.tcp_group), item_value(self.tcp_anchor)
        if scene is None or not group or not anchor:
            self.window.notice("请先加载或预览模型，再选择 TCP 锚点")
            return None
        xyzw = Rotation.from_euler("xyz", [box.value() for box in self.tcp_rpy], degrees=True).as_quat()
        return {"group": group, "id": self.tcp_id.text().strip(), "anchor": anchor,
                "xyz_m": [box.value() for box in self.tcp_xyz],
                "quaternion_wxyz": xyzw[[3, 0, 1, 2]].tolist(), "default": self.tcp_default.isChecked()}

    def preview_tcp(self):
        entry = self.tcp_entry()
        if entry:
            self.tcp_request += 1
            self.window.call("preview_tcp", self.tcp_source.name, entry, self.tcp_request)

    def reset_tcp(self):
        for box in self.tcp_xyz+self.tcp_rpy:
            box.setValue(0.)

    def cancel_tcp(self):
        self.reset_tcp()
        self.tcp_default.setChecked(False)
        self.window.clear_model_preview()

    def update_tcp_gizmo(self, identity, pose):
        entry = self.tcp_entry()
        if not entry or identity != (entry["group"], f'site:workbench_tcp_{entry["group"]}_{entry["id"]}',
                                      entry["anchor"]):
            self.window.notice("草案已更改，请重新预览再拖动")
            return
        rotation = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        for box, value in zip(self.tcp_xyz+self.tcp_rpy, (*pose[:3, 3], *rotation)):
            box.setValue(float(value))
        self.preview_tcp()

    def save_tcp(self):
        entry = self.tcp_entry()
        if entry is None:
            return
        name, ok = W.QInputDialog.getText(self, "保存 TCP 模型", "模型 ID（字母、数字）")
        if ok and name:
            self.window.call("save_tcp", self.tcp_source.name, name, entry)

    def register(self):
        path = choose_file(self, "选择模型入口和同目录资源", "模型 (*.xml *.urdf)")
        if path:
            self.window.call("import_model", path)

    def preview(self):
        self.tcp_request += 1
        self.window.call("preview_model", item_value(self.models, "dual"), self.tcp_request)

    def clear_compatibility(self, *_):
        self.compatibility_request += 1
        self.compatibility_report.clear()

    def compatibility(self):
        self.clear_compatibility()
        self.compatibility_report.setText("正在检查所选版本")
        self.window.call("compatibility", item_value(self.models, "dual"), self.compatibility_request)

    def show_compatibility(self, findings):
        labels = {"compatible": "兼容", "needs_validation": "需核验", "incompatible": "不兼容", "missing": "缺失"}
        self.compatibility_report.setText("\n".join(
            f"{f.layer} · {f.feature} · {labels[f.status]} · {f.reason}" + (f"。{f.action}" if f.action else "")
            for f in findings))

    def load(self):
        self.window.clear_model_preview()
        self.window.call("switch", item_value(self.models, "dual"), self.window.worker.view.mode)

    def import_bundle(self):
        path = choose_file(self, "导入版本包", "Archive (*.zip)")
        if path:
            self.window.call("import_archive", path)

    def version_picker(self):
        pairs = {f"{kind}/{ref}": (kind, ref) for kind in sorted(self.window.archive.KINDS)
                 for ref in self.window.archive.list(kind)}
        chosen, ok = W.QInputDialog.getItem(self, "选择版本", "档案", list(pairs), editable=False)
        return pairs[chosen] if ok and chosen else None

    def export_bundle(self):
        entry = self.version_picker()
        if entry:
            path = choose_file(self, "导出版本包", "Archive (*.zip)", "arm-profile.zip", save=True)
            if path:
                self.window.call("bundle_archive", *entry, path)

    def retire(self):
        entry = self.version_picker()
        if entry and confirm(self, "确认将该版本移入本机备份目录？"):
            self.window.call("retire_archive", *entry)

    def save(self):
        import yaml
        name, ok = W.QInputDialog.getText(self, "保存装配", "场景 ID（字母、数字）")
        if not ok or not name:
            return
        try:
            configuration = yaml.safe_load(self.assembly.toPlainText())
        except yaml.YAMLError as error:
            self.window.notice(str(error))
            return
        self.window.call("save_scene", name, configuration)


class FrameImage(W.QLabel):
    roi = C.Signal(object)
    began = C.Signal()

    def __init__(self, caption):
        super().__init__(caption)
        self.setAccessibleName(caption)
        self.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(230, 150)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Ignored)
        self.canvas = None
        self.start, self.original = None, None
        self.band = W.QRubberBand(W.QRubberBand.Shape.Rectangle, self)

    def set_frame(self, rgb, tracks, target=None):
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        self.original = (width, height)
        image = G.QImage(rgb.data, width, height, 3*width, G.QImage.Format.Format_RGB888)
        canvas = G.QPixmap.fromImage(image)
        brush = G.QPainter(canvas)
        try:
            if target is not None and target.get("bbox_xyxy_px") is not None:
                x, y, x2, y2 = target["bbox_xyxy_px"]
                color = G.QColor("#31e6ff")
                brush.setPen(G.QPen(color, 4))
                brush.drawRect(C.QRectF(x, y, x2-x, y2-y))
                score = target.get("detection_confidence")
                if score is not None:
                    font = brush.font()
                    font.setPixelSize(max(14, width//48))
                    brush.setFont(font)
                    text = f"{score:.1%}"
                    metrics = brush.fontMetrics()
                    w, h = metrics.horizontalAdvance(text)+12, metrics.height()+6
                    caption = C.QRectF(min(x, width-w), max(0, y-h), w, h)
                    brush.fillRect(caption, G.QColor("#10283b"))
                    brush.drawText(caption, C.Qt.AlignmentFlag.AlignCenter, text)
            else:
                brush.setPen(G.QPen(G.QColor("#f9d85b"), 2))
                for track in tracks:
                    x, y, x2, y2 = track["bbox_xyxy_px"]
                    brush.drawRect(C.QRectF(x, y, x2-x, y2-y))
                    brush.drawText(C.QPointF(x+2, max(12., y-4)), str(track["track_id"]))
        finally:
            brush.end()
        self.canvas = canvas
        self._scale_image()

    def _scale_image(self):
        if self.canvas is None or self.width() <= 0:
            return
        pixmap = self.canvas.scaledToWidth(self.width(), C.Qt.TransformationMode.SmoothTransformation)
        height = max(150, pixmap.height())
        if height != self.minimumHeight():
            self.setFixedHeight(height)
        self.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale_image()

    def _image_bounds(self):
        px = self.pixmap()
        return C.QRectF((self.width()-px.width())/2, (self.height()-px.height())/2,
                        px.width(), px.height())

    def mousePressEvent(self, event):
        if (self.canvas is not None and event.button() == C.Qt.MouseButton.LeftButton
                and self._image_bounds().contains(event.position())):
            self.start = event.position().toPoint()
            self.began.emit()
            self.band.setGeometry(C.QRect(self.start, self.start))
            self.band.show()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.band.setGeometry(C.QRect(self.start, event.position().toPoint()).normalized())

    def mouseReleaseEvent(self, event):
        if self.start is None or event.button() != C.Qt.MouseButton.LeftButton:
            return
        bounds = self._image_bounds()
        region = C.QRectF(C.QPointF(self.start), event.position()).normalized().intersected(bounds)
        self.band.hide()
        self.start = None
        f = self.original[0]/bounds.width()
        if region.width() > 3 and region.height() > 3:
            self.roi.emit(((region.x()-bounds.x())*f, (region.y()-bounds.y())*f,
                           region.width()*f, region.height()*f))

    def reset(self):
        self.start = self.original = self.canvas = None
        self.band.hide()
        self.setText(self.accessibleName())
        self.setFixedHeight(150)


class VisionPage(Page):
    def __init__(self, window):
        super().__init__("视觉感知", "在左侧三维视口按 Ctrl＋右键拖动黄色感知球，加 Shift 在水平面移动。"
                         "等上下两幅画面出现检测框后，用鼠标左键分别框住同一个球。"
                         "第一次框选冻结画面，匹配成功后恢复。青色框标出已定位目标。"
                         "选错或丢失时点「清除目标」重选。")
        self.window, self.stereo, self.selected = window, None, [None, None]
        self.frame, self.last_packet = -1, None
        self.frozen = None
        self.displayed = None
        self.message = label("尚未启动")
        self.layout.addLayout(row(button("启动仿真双目", self.start, True),
                                  button("暂停／恢复", self.pause), button("清除目标", self.clear),
                                  button("关闭双目", self.stop), button("导出定位评估", self.export)))
        self.layout.addWidget(self.message)
        coordinates = W.QGridLayout()
        coordinates.setColumnStretch(1, 1)
        self.truth, self.estimate, self.difference, self.norm = (label("—") for _ in range(4))
        self.confidence = label("—", "muted")
        for i, (caption, widget) in enumerate(zip(
                ("仿真真值 XYZ（m）", "解算 XYZ（m）", "差值 XYZ（mm）", "差值范数（mm）", "检测置信度"),
                (self.truth, self.estimate, self.difference, self.norm, self.confidence))):
            coordinates.addWidget(label(caption), i, 0)
            coordinates.addWidget(widget, i, 1)
        self.layout.addLayout(coordinates)
        self.left, self.right = FrameImage("左目 RGB"), FrameImage("右目 RGB")
        for i, image in enumerate((self.left, self.right)):
            image.roi.connect(lambda roi, k=i: self.select(k, roi))
            image.began.connect(self.freeze)
            self.layout.addWidget(label(image.accessibleName(), "muted"))
            self.layout.addWidget(image)
        self.finish()
        self.publish_group = None

    def start(self):
        from .vision import Stereo
        view = self.window.worker.view
        if view.mode != "simulation":
            self.window.notice("此入口提供仿真双目，实机无标定相机输入")
            return
        if view.scene.stereo_mocap is None or view.preview_group is not None:
            self.window.notice("请加载内置双臂仿真场景并退出标定预览")
            return
        if self.stereo is None:
            self.stereo = Stereo(view)
            self.publish_group = self.window.group

    def stop(self):
        if self.stereo:
            self.stereo.close()
            self.stereo = None
        self.frame, self.last_packet = -1, None
        self.frozen = None
        self.displayed = None
        self.selected = [None, None]
        for image in (self.left, self.right):
            image.reset()
        self.message.setText("双目已关闭")
        self._show_coordinates(None)

    def freeze(self):
        if self.stereo and self.frame >= 0 and self.frozen is None:
            self.stereo.paused = True
            self.frozen = self.frame

    def select(self, index, roi):
        if not self.stereo or self.frozen is None:
            return
        self.selected[index] = roi
        if all(self.selected):
            self.stereo.selection = (*self.selected, self.frozen)
            self.selected = [None, None]
            self.frozen = None

    def pause(self):
        if self.stereo:
            self.selected = [None, None]
            self.frozen = None
            self.stereo.paused = not self.stereo.paused

    def clear(self):
        if self.stereo:
            self.stereo.clear = True
            self.stereo.paused = False
            self.selected = [None, None]
            self.frozen = None

    def export(self):
        if not self.stereo:
            self.window.notice("先启动双目并定位目标")
            return
        folder = W.QFileDialog.getExistingDirectory(self, "选择视觉评估保存目录", str(ROOT))
        if folder:
            try:
                self.window.notice(f"已保存 {self.stereo.export(folder)}")
            except (OSError, ValueError) as error:
                self.window.notice(error)

    def bind(self, view, group):
        if self.stereo:
            if view.mode != "simulation" or view.session != self.stereo.session:
                self.stop()
            elif group != self.publish_group:
                self.publish_group, self.last_packet = group, None

    def _show_coordinates(self, sample):
        truth = sample.truth_world_m if sample else None
        packet = sample.packet if sample else None
        xyz = packet.get("position_world_m") if packet and packet.get("valid") else None
        confidence = "—"
        if packet and packet.get("valid"):
            scores = {
                "左目": packet.get("left", {}).get("detection_confidence"),
                "右目": packet.get("right", {}).get("detection_confidence"),
                "双目最低": packet.get("confidence", {}).get("detection_pair_min"),
            }
            confidence = " · ".join(f"{side} {score:.1%}" for side, score in scores.items()
                                    if score is not None) or "—"
        self.confidence.setText(confidence)
        self.truth.setText("—" if truth is None else ", ".join(f"{x:.4f}" for x in truth))
        self.estimate.setText("—" if xyz is None else ", ".join(f"{x:.4f}" for x in xyz))
        if truth is None or xyz is None or sample.error_m is None:
            self.difference.setText("—")
            self.norm.setText("—")
        else:
            self.difference.setText(", ".join(f"{1000*x:+.1f}" for x in np.subtract(xyz, truth)))
            self.norm.setText(f"{1000*sample.error_m:.1f}")

    def refresh(self, view, group, *, draw=True):
        if not self.stereo:
            return
        stereo = self.stereo
        if view.session != stereo.session:
            return
        if view.preview_group is None:
            stereo.snapshot = view
        sample = stereo.view
        if sample.frame != self.last_packet and sample.packet:
            self.last_packet = sample.frame
            self.window.call("publish_stereo", group, sample.packet, view.session,
                             latest=("stereo", group))
        if not draw:
            return
        text = {
            "WAIT_SELECTION": "等待框选",
            "TRACKING": "配对成功，正在跟踪",
            "VALID": "定位成功",
            "LOST": "跟踪丢失，等待目标回到画面",
            "INVALID_GEOMETRY": "双目几何质量检查未通过",
            "NO_UNAMBIGUOUS_PAIR": "未匹配到同一物体，请清除目标后重新框选左右检测框",
            "STALE_FRAME": "图像已过期，请清除目标后等新画面再框选",
        }.get(sample.status, sample.status)
        if self.frozen is not None:
            remaining = "右目" if self.selected[0] else "左目" if self.selected[1] else None
            text = f"画面已冻结，请在{remaining}框选同一物体" if remaining else "画面已冻结，拖出选框后松开左键"
        if self.frozen is None and sample is not self.displayed and sample.images:
            packet = sample.packet if sample.packet and sample.packet.get("valid") else {}
            for side, image, rgb, tracks in zip(("left", "right"), (self.left, self.right),
                                                sample.images, sample.rows):
                image.set_frame(rgb, tracks, packet.get(side))
            self.frame, self.displayed = sample.frame, sample
        self._show_coordinates(self.displayed)
        if self.displayed is not None:
            text = f"第 {self.displayed.frame} 帧 · {text}"
        self.message.setText(text)
