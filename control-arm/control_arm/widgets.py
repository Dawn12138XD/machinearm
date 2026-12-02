"""Reusable controls with user-command signals separate from read-only refresh."""
from collections import deque
from contextlib import contextmanager

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C, QtWidgets as W

SLIDER_TICKS = 10000


@contextmanager
def silent(*widgets):
    guards = [C.QSignalBlocker(widget) for widget in widgets]
    try:
        yield
    finally:
        for guard in guards:
            guard.unblock()


def button(label, action, primary=False):
    item = W.QPushButton(label)
    item.clicked.connect(action)
    if primary:
        item.setProperty("kind", "primary")
    return item


def row(*widgets):
    layout = W.QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def spin(low, high, value=0., decimals=2, step=.1):
    widget = W.QDoubleSpinBox()
    widget.setDecimals(decimals)
    widget.setRange(low, high)
    widget.setValue(value)
    widget.setSingleStep(step)
    widget.setKeyboardTracking(False)
    return widget


def label(text="", name=""):
    widget = W.QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(True)
    return widget


class Page(W.QScrollArea):
    def __init__(self, heading, description=""):
        super().__init__()
        self.setWidgetResizable(True)
        body = W.QWidget()
        self.layout = W.QVBoxLayout(body)
        self.layout.setContentsMargins(16, 14, 16, 18)
        self.layout.setSpacing(10)
        self.layout.addWidget(label(heading, "pageTitle"))
        if description:
            self.layout.addWidget(label(description, "muted"))
        self.setWidget(body)

    def finish(self):
        self.layout.addStretch()


class ActualSlider(W.QSlider):
    def __init__(self):
        super().__init__(C.Qt.Orientation.Horizontal)
        self.setEnabled(False)
        self.setFocusPolicy(C.Qt.FocusPolicy.NoFocus)
        self.setAccessibleName("实际角度只读")


class JointRow(W.QFrame):
    def __init__(self, key, on_goal, on_fix, on_teach, readonly=False):
        super().__init__()
        self.setObjectName("jointCard")
        self.low, self.high = -180., 180.
        self.on_goal = on_goal
        self.readonly = readonly
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(9, 7, 9, 7)
        columns = W.QVBoxLayout()
        self.name = label(key, "jointName")
        self.values = label()
        columns.addWidget(self.name)
        columns.addWidget(self.values)
        self.goal = W.QSlider(C.Qt.Orientation.Horizontal)
        self.actual = ActualSlider()
        self.goal.setAccessibleName(key+" 目标角度")
        for slider in (self.goal, self.actual):
            slider.setRange(0, SLIDER_TICKS)
            slider.setTickInterval(SLIDER_TICKS//4)
            slider.setTickPosition(W.QSlider.TickPosition.TicksBelow)
            slider.setFixedWidth(210)
        self.input = spin(-2000, 2000)
        self.input.setSuffix(" °")
        self.input.setAccessibleName(key+" 目标角度数值")
        self.input.setFixedWidth(89)
        sliders = W.QGridLayout()
        sliders.addWidget(label("目标" if not readonly else "参考"), 0, 0)
        sliders.addWidget(label("实际"), 1, 0)
        sliders.addWidget(self.goal, 0, 1)
        sliders.addWidget(self.actual, 1, 1)
        sliders.addWidget(self.input, 0, 2)
        sliders.setColumnStretch(3, 1)
        columns.addLayout(sliders)
        self.goal.valueChanged.connect(self._slide)
        self.input.valueChanged.connect(self._input)
        self.controls = []
        if not readonly:
            self.controls = [button(str(delta) if delta <= 0 else f"+{delta}", lambda _, d=delta:
                                    self.input.setValue(0. if d == 0 else self.input.value()+d))
                             for delta in (-10, -1, 0, 1, 10)]
            self.fixed = W.QCheckBox("固定")
            self.fixed.toggled.connect(on_fix)
            self.jog = [button("−外力", lambda: on_teach(-3.)),
                        button("+外力", lambda: on_teach(3.))]
            columns.addLayout(row(*self.controls, self.fixed))
            columns.addLayout(row(*self.jog))
            for tool in self.jog:
                tool.setAutoRepeat(True)
        layout.addLayout(columns)
        self.plot = pg.PlotWidget(background="#f4f8fb")
        self.plot.setFixedSize(130, 76)
        self.plot.hideAxis("bottom")
        self.plot.hideAxis("left")
        self.plot.setMouseEnabled(False, False)
        self.plot.setMenuEnabled(False)
        self.plot.reset = self.plot.clear
        self.curves = [self.plot.plot(pen=pg.mkPen(c, width=1.7)) for c in ("#8d70f0", "#007c8d")]
        layout.addWidget(self.plot)
        self.previous = None

    def _ticks(self, degrees):
        return int(np.clip(round((degrees-self.low)*SLIDER_TICKS/max(self.high-self.low, .000001)),
                           0, SLIDER_TICKS))

    def _slide(self, ticks):
        self.input.setValue(self.low+(self.high-self.low)*ticks/SLIDER_TICKS)

    def _input(self, value):
        with silent(self.goal):
            self.goal.setValue(self._ticks(value))
        self.on_goal(value)

    def update_values(self, arm, joint, index, mode, preview):
        q0 = arm.q0[index]
        lo, hi = np.rad2deg(np.array(arm.limits[index])-q0)
        new_range = (float(lo), float(hi))
        changed = new_range != self.previous
        self.low, self.high = self.previous = new_range
        hardware_absent = mode == "hardware" and joint.motor is None
        owner_can_edit = arm.owner in ("空闲", "手动")
        live_angle = bool(np.isfinite(arm.actual[index]))
        last = arm.last[index]
        last_angle = bool(np.isfinite(last))
        can_edit = (not preview and not hardware_absent and not self.readonly and owner_can_edit
                    and index not in arm.locked and (mode == "simulation" or (arm.calibration is not None and live_angle)))
        value = arm.reference[index] if self.readonly else arm.goal[index]
        status, motor = "", ""
        if hardware_absent:
            status = "虚拟轴 · 无实体反馈"
        elif live_angle:
            degrees = np.rad2deg(arm.actual[index]-q0)
            degrees = 0. if abs(degrees) < .005 else degrees
            status = f"{degrees:.2f}°" + ("  越限" if not lo-1e-4 <= degrees <= hi+1e-4 else "")
        elif last_angle:
            status = f"反馈过期 · 上次 {np.rad2deg(last-q0):.2f}°"
        else:
            status = "等待实际反馈"
        if mode == "hardware" and joint.motor is not None and arm.raw:
            state = arm.raw[joint.motor]
            motor = f" · 电机 {state.position_deg:.2f}° / 状态 {state.state}"
        desired = f" · {'参考' if self.readonly else '目标'} {np.rad2deg(value-q0):.2f}°" if np.isfinite(value) else ""
        self.values.setText(f"{status}{motor}{desired}")
        self.goal.setEnabled(can_edit)
        self.input.setEnabled(can_edit)
        self.actual.setVisible(not hardware_absent)
        if not self.readonly:
            self.fixed.setEnabled(not preview and (mode == "simulation" or bool(arm.calibration and last_angle)))
            with silent(self.fixed):
                self.fixed.setChecked(index in arm.locked)
            for tool in self.controls:
                tool.setEnabled(can_edit)
            for tool in self.jog:
                tool.setVisible(arm.owner == "示教")
        with silent(self.goal, self.input, self.actual):
            if changed:
                self.input.setRange(round(lo, 2), round(hi, 2))
                self.goal.setToolTip(f"{lo:.2f}° 至 {hi:.2f}°")
                self.actual.setToolTip(f"{lo:.2f}° 至 {hi:.2f}°")
            if np.isfinite(value) and not self.goal.isSliderDown() and not self.input.hasFocus():
                degrees = float(np.rad2deg(value-q0))
                self.input.setValue(degrees)
                self.goal.setValue(self._ticks(degrees))
            if last_angle:
                self.actual.setValue(self._ticks(float(np.rad2deg(last-q0))))

    def show_curve(self, samples, q0):
        if not samples:
            return
        t = np.array([r["t_s"] for r in samples])
        plotted = []
        for curve, key in zip(self.curves, ("ref_rad", "actual_rad")):
            values = [r[key] if r[key] is not None else np.nan for r in samples]
            values = np.rad2deg(np.asarray(values, dtype=float)-q0)
            plotted.extend(values[np.isfinite(values)])
            curve.setData(t-t[-1], values, connect="finite")
        if plotted:
            low, high = min(plotted), max(plotted)
            if high-low < 1.:
                center = (high+low)/2
                low, high = center-.5, center+.5
            self.plot.setYRange(low, high, padding=.08)


class History:
    def __init__(self):
        self.joints = {}

    def add(self, rows):
        for r in rows:
            self.joints.setdefault((r["session"], r["arm"], r["joint"]), deque(maxlen=300)).append(r)

    def get(self, session, arm, key):
        return self.joints.get((session, arm, key), ())
