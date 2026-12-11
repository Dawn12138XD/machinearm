"""Edit joint ownership and ordered PSO membership on a candidate model."""
from PySide6 import QtCore as C, QtWidgets as W

from .widgets import button, label, row


class JointEditor(W.QGroupBox):
    def __init__(self, page):
        super().__init__("关节与控制组配置")
        self.page, self.window = page, page.window
        self.source = None
        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["关节", "类型／执行器", "控制组", "参与 PSO"])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFixedHeight(210)
        self.table.currentCellChanged.connect(self.highlight)
        outer = W.QVBoxLayout(self)
        outer.addWidget(label("使用相同组名分组。清空组名可退出控制，表格顺序决定组内轴序。"))
        outer.addWidget(self.table)
        outer.addLayout(row(button("上移", lambda: self.move(-1)), button("下移", lambda: self.move(1)),
                            button("自动识别", lambda: self.populate(automatic=True)),
                            button("取消草案", self.cancel)))
        outer.addLayout(row(button("检查并预览配置", self.preview), button("另存关节配置", self.save, True)))

    def inspect(self, scene):
        if self.source is not scene:
            self.source = scene
            self.populate()

    def populate(self, automatic=False):
        if self.source is None:
            return
        registry = self.source.native_registry if automatic else self.source.registry
        groups = (tuple(dict.fromkeys(j.group for j in registry.joints if j.group is not None))
                  if automatic else self.source.groups)
        ordered = [joint for group in groups for joint in registry.group(group)]
        keys = {joint.key for joint in ordered}
        ordered.extend(joint for joint in registry.joints if joint.key not in keys)
        self.table.setRowCount(0)
        self.table.setRowCount(len(ordered))
        for index, joint in enumerate(ordered):
            supported = joint.actuator >= 0
            kind = ("自由", "球", "平移", "旋转")[joint.joint_type]
            actuator = f"{kind} / #{joint.actuator}, g={joint.gear:g}" if supported else f"{kind} / 无可控位置驱动"
            fields = [W.QTableWidgetItem(value) for value in (joint.key, actuator, joint.group or "", "")]
            for column, item in enumerate(fields):
                if column != 2 or not supported:
                    item.setFlags(item.flags() & ~C.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(index, column, item)
            check = fields[3]
            if supported:
                check.setFlags(check.flags() | C.Qt.ItemFlag.ItemIsUserCheckable)
                check.setCheckState(C.Qt.CheckState.Checked if joint.spatial else C.Qt.CheckState.Unchecked)
            fields[0].setData(C.Qt.ItemDataRole.UserRole, supported)

    def highlight(self, index, *_):
        item = self.table.item(index, 0)
        self.window.viewport.highlight_joint = item.text() if item is not None else None

    def move(self, step):
        current = self.table.currentRow()
        dest = current+step
        if current < 0 or not 0 <= dest < self.table.rowCount():
            return
        for column in range(self.table.columnCount()):
            a, b = self.table.takeItem(current, column), self.table.takeItem(dest, column)
            self.table.setItem(current, column, b)
            self.table.setItem(dest, column, a)
        self.table.setCurrentCell(dest, 0)

    def configuration(self):
        groups = {}
        for index in range(self.table.rowCount()):
            key = self.table.item(index, 0)
            name = self.table.item(index, 2).text().strip()
            if name and key.data(C.Qt.ItemDataRole.UserRole):
                spatial = self.table.item(index, 3).checkState() == C.Qt.CheckState.Checked
                groups.setdefault(name, []).append({"key": key.text(), "spatial": spatial})
        return [{"id": name, "joints": joints} for name, joints in groups.items()]

    def preview(self):
        if self.source:
            self.page.tcp_request += 1
            self.window.call("preview_joints", self.source.name, self.configuration(), self.page.tcp_request)

    def save(self):
        if self.source:
            name, ok = W.QInputDialog.getText(self, "保存关节配置", "模型 ID")
            if ok and name:
                self.window.call("save_joints", self.source.name, name, self.configuration())

    def cancel(self):
        self.window.clear_model_preview()
        self.page.inspect(self.window.worker.view.scene)
        self.populate()
