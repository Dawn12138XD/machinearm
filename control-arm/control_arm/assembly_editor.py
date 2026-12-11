"""Edit a candidate assembly in a component tree and an installation form."""
from copy import deepcopy

import numpy as np
import yaml
from PySide6 import QtCore as C, QtWidgets as W
from scipy.spatial.transform import Rotation

from .assembly import ROOT, ROLES
from .backend.arm4_models import VARIANTS
from .records import identifier
from .widgets import button, label, row, silent, spin

ROLE_NAMES = dict(zip(ROLES, ("环境", "躯干", "机械臂", "工具", "传感器"), strict=True))


def new_instance(name):
    return {"id": name, "role": "arm", "model": "arm4_final_gripper", "parent": ROOT,
            "parent_frame": "origin", "child_frame": "body:base_link",
            "xyz_m": [0., .75, .60], "quaternion_wxyz": [1., 0., 0., 0.]}


class AssemblyEditor(W.QGroupBox):
    def __init__(self, page):
        super().__init__("组件树装配")
        self.page, self.window = page, page.window
        self.records, self.interfaces = {}, {}
        self.active = None
        self.tree = W.QTreeWidget()
        self.tree.setHeaderLabels(["组件", "类型", "模型"])
        self.tree.setFixedHeight(156)
        self.tree.currentItemChanged.connect(self.read_current)
        self.role, self.asset, self.parent = W.QComboBox(), W.QComboBox(), W.QComboBox()
        for key, name in ROLE_NAMES.items():
            self.role.addItem(name, key)
        self.parent_frame, self.child_frame, self.tcp = W.QComboBox(), W.QComboBox(), W.QComboBox()
        for box in (self.parent_frame, self.child_frame, self.tcp):
            box.setEditable(True)
            box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(13)
        self.asset.activated.connect(self.request_interfaces)
        self.parent.activated.connect(self.request_interfaces)
        self.xyz = [spin(-20, 20, decimals=5, step=.001) for _ in range(3)]
        self.rpy = [spin(-360, 360, decimals=3, step=1.) for _ in range(3)]
        self.home = W.QLineEdit()
        self.home.setPlaceholderText("{joint2: -1.57}")
        self.contacts = W.QPlainTextEdit()
        self.contacts.setPlaceholderText("每行两个完整几何体名，仅用于刚性父子接口")
        self.contacts.setMaximumHeight(62)
        self.status = label()
        outer = W.QVBoxLayout(self)
        outer.addWidget(self.tree)
        outer.addLayout(row(button("添加", self.add), button("移除", self.remove),
                            button("读取当前场景树", self.read_scene)))
        form = W.QFormLayout()
        form.addRow("类型", self.role)
        form.addRow("模型版本", self.asset)
        form.addRow("父组件", self.parent)
        form.addRow("父接口", self.parent_frame)
        form.addRow("子接口", self.child_frame)
        form.addRow("XYZ（m）", row(*self.xyz))
        form.addRow("RPY（°）", row(*self.rpy))
        form.addRow("初始模型角 rad", self.home)
        form.addRow("组件 TCP", self.tcp)
        form.addRow("允许接触", self.contacts)
        outer.addLayout(form)
        outer.addLayout(row(button("刷新接口候选", self.request_interfaces), button("应用组件", self.apply)))
        outer.addLayout(row(button("检查并预览", self.preview), button("另存场景", self.save, True)))
        collision = W.QCheckBox("显示参与规划筛查的几何体")
        collision.toggled.connect(lambda value: setattr(self.window.viewport, "collision_overlay", value))
        outer.addWidget(collision)
        outer.addWidget(self.status)
        self.install({"instances": [new_instance("left")]})

    def install(self, configuration):
        self.records = {record["id"]: record for record in deepcopy(configuration["instances"])}
        self.contacts.setPlainText("\n".join(" ".join(pair) for pair in configuration.get("allowed_contacts", [])))
        self.rebuild(next(iter(self.records), None))

    def rebuild(self, selected=None):
        entries = {}
        with silent(self.tree):
            self.tree.clear()

            def make(name):
                if name not in entries:
                    record = self.records[name]
                    parent = make(record["parent"]) if record["parent"] in self.records else self.tree
                    item = W.QTreeWidgetItem(parent, [name, ROLE_NAMES[record["role"]], record["model"]])
                    item.setData(0, C.Qt.ItemDataRole.UserRole, name)
                    entries[name] = item
                return entries[name]

            for name in self.records:
                make(name)
            self.tree.expandAll()
            if selected is not None:
                self.tree.setCurrentItem(entries[selected])
        self.read_current(self.tree.currentItem())

    def _descendants(self, identity):
        result = {identity}
        while True:
            nested = {r["id"] for r in self.records.values() if r["parent"] in result} - result
            if not nested:
                return result - {identity}
            result.update(nested)

    @staticmethod
    def _select(box, options, value):
        with silent(box):
            box.clear()
            box.addItems(options)
            if value:
                box.setCurrentText(value)

    def read_current(self, item, _previous=None):
        self.active = item.data(0, C.Qt.ItemDataRole.UserRole) if item else None
        if not self.active:
            self.status.setText("添加组件以开始装配")
            return
        rec = self.records[self.active]
        self.role.setCurrentIndex(self.role.findData(rec["role"]))
        self.refresh_assets(rec["model"])
        invalid = self._descendants(self.active) | {self.active}
        self._select(self.parent, (ROOT, *(key for key in self.records if key not in invalid)), rec["parent"])
        angles = Rotation.from_quat(np.array(rec["quaternion_wxyz"])[[1, 2, 3, 0]]).as_euler("xyz", degrees=True)
        for box, value in zip(self.xyz+self.rpy, (*rec["xyz_m"], *angles), strict=True):
            box.setValue(float(value))
        self.home.setText(yaml.safe_dump(rec["home_rad"], default_flow_style=True).strip() if rec.get("home_rad") else "")
        self._interface_choices(rec["parent_frame"], rec["child_frame"], rec.get("tcp") or "")

    def refresh_assets(self, selected=None):
        models = ("torso", *VARIANTS, *("model:"+ref for ref in self.window.archive.list("models")))
        self._select(self.asset, models, selected or self.asset.currentText())

    def _model_refs(self):
        parent = self.records.get(self.parent.currentText())
        return self.asset.currentText(), parent["model"] if parent else None

    def _interface_choices(self, parent=None, child=None, tcp=None):
        ref, parent_ref = self._model_refs()
        own = self.interfaces.get(ref, ("origin",))
        other = self.interfaces.get(parent_ref, ("origin",))
        self._select(self.parent_frame, other, parent if parent is not None else self.parent_frame.currentText())
        self._select(self.child_frame, own, child if child is not None else self.child_frame.currentText())
        self._select(self.tcp, ("", *own[1:]), tcp if tcp is not None else self.tcp.currentText())

    def request_interfaces(self):
        self._interface_choices()
        for ref in set(self._model_refs()) - {None, "", *self.interfaces}:
            self.window.call("component_info", ref)

    def set_interfaces(self, ref, names):
        self.interfaces[ref] = names
        if self.active:
            self._interface_choices()

    def add(self):
        name, ok = W.QInputDialog.getText(self, "添加组件", "组件 ID")
        if not ok or not name:
            return
        try:
            identifier(name)
            if name in self.records or name == ROOT:
                raise ValueError("组件 ID 重复或保留")
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.records[name] = new_instance(name)
        self.rebuild(name)

    def remove(self):
        if not self.active:
            return
        if self._descendants(self.active):
            self.status.setText("请先移除下级组件或修改其父组件")
            return
        del self.records[self.active]
        self.rebuild(next(iter(self.records), None))

    def apply(self):
        if self.active is None:
            return True
        try:
            home = yaml.safe_load(self.home.text()) if self.home.text().strip() else {}
            if not isinstance(home, dict):
                raise ValueError("初始模型角格式为关节名到角度的映射")
        except (ValueError, yaml.YAMLError) as error:
            self.status.setText(str(error))
            return False
        rec = self.records[self.active]
        xyzw = Rotation.from_euler("xyz", [box.value() for box in self.rpy], degrees=True).as_quat()
        rec.update(role=self.role.currentData(), model=self.asset.currentText(), parent=self.parent.currentText(),
                   parent_frame=self.parent_frame.currentText().strip(), child_frame=self.child_frame.currentText().strip(),
                   xyz_m=[box.value() for box in self.xyz], quaternion_wxyz=xyzw[[3, 0, 1, 2]].tolist(),
                   home_rad=home, tcp=self.tcp.currentText().strip() or None)
        self.rebuild(self.active)
        return True

    def read_scene(self):
        scene = self.page.tcp_source
        if scene and scene.assembly_config:
            self.install(scene.assembly_config)
        else:
            self.status.setText("当前模型或预览版本没有组件树")

    def configuration(self):
        if not self.apply():
            return None
        pairs = [line.split() for line in self.contacts.toPlainText().splitlines() if line.strip()]
        return {"instances": deepcopy(list(self.records.values())), "allowed_contacts": pairs}

    def preview(self):
        config = self.configuration()
        if config is not None:
            self.status.setText("正在检查组件树与初始位置")
            self.page.tcp_request += 1
            self.window.call("preview_assembly", config, self.page.tcp_request, self.active)

    def save(self):
        config = self.configuration()
        if config is None:
            return
        name, ok = W.QInputDialog.getText(self, "保存组件装配", "场景 ID")
        if ok and name:
            self.window.call("save_scene", name, config)

    def move_gizmo(self, identity, pose):
        scene = self.window.preview_model
        previous = next((entry for entry in scene.assembly_config["instances"] if entry["id"] == identity[0]),
                        None) if scene and scene.assembly_config else None
        if (self.active != identity[0] or previous is None
                or (self.asset.currentText(), self.parent.currentText(), self.parent_frame.currentText(),
                    self.child_frame.currentText())
                != tuple(previous[key] for key in ("model", "parent", "parent_frame", "child_frame"))):
            self.status.setText("所选组件已变化，请重新预览")
            return
        angles = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        for box, value in zip(self.xyz+self.rpy, (*pose[:3, 3], *angles), strict=True):
            box.setValue(float(value))
        self.preview()
