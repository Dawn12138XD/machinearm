"""Shared model-angle zero -> PSO or joint targets -> one calibrated USART worker.
USART 0x81 -> motor/model angle readouts and real-arm PSO start pose.

JointReadout holds one axis's symmetric display scale and actual angles.
VIEW_HZ = 50 Hz for viewer/Tk refresh. The PSO budget is UPDATE_HZ = 25 Hz.
"""

from dataclasses import replace
from time import monotonic, sleep
import tkinter as tk
from tkinter import ttk

import mujoco as mj
import mujoco.viewer
import numpy as np

if __package__:
    from .dm_motor_serial import list_serial_ports
    from .dual_arm_control import ACCEPT_ERROR, DualArmControl, HOME_BY_SIDE, UPDATE_HZ
    from .dual_arm_hardware import JOINT_COUNT, STATE_LABELS, HardwareSession
    from .dual_arm_model import arm_actuators, view_upper_body
else:
    from dm_motor_serial import list_serial_ports
    from dual_arm_control import ACCEPT_ERROR, DualArmControl, HOME_BY_SIDE, UPDATE_HZ
    from dual_arm_hardware import JOINT_COUNT, STATE_LABELS, HardwareSession
    from dual_arm_model import arm_actuators, view_upper_body

VIEW_HZ = 2 * UPDATE_HZ
LABELS = {"left": "左臂 · 蓝球", "right": "右臂 · 橙球"}


class JointReadout:
    """value is the displayed angle (degrees), radius is the scale half-width."""

    def __init__(self, box, row, radius):
        self.radius = max(1., radius)
        self.value = tk.DoubleVar(box)
        self.scale = ttk.Scale(box, from_=-self.radius, to=self.radius, state="disabled",
                               variable=self.value, length=110)
        self.scale.grid(row=row, column=1, sticky="ew", padx=3)
        self.label = ttk.Label(box, width=25)
        self.label.grid(row=row, column=2, sticky="w")

    def show(self, angle, state):
        if not np.isfinite(angle):
            self.scale.grid_remove()
            self.label.configure(text=state)
            return
        radius = max(self.radius, abs(angle))
        if float(self.scale.cget("to")) != radius:
            self.scale.configure(from_=-radius, to=radius)
        self.value.set(angle)
        self.scale.grid()
        self.label.configure(text=f"{angle:+.2f}°  {state}")


def edit_calibration(root, side, link, path, saved):
    dialog = tk.Toplevel(root)
    dialog.title(f"{LABELS[side].split(' · ')[0]}零位与行程")
    dialog.transient(root)
    dialog.grab_set()
    pane = ttk.Frame(dialog, padding=10)
    pane.pack(fill="both", expand=True)
    cal = link.calibration
    states = link.fresh_states()
    fields = []
    ttk.Label(pane, text="零位填写模型 0° 对应的电机读数。上下限填实测电机角。空白轴可预设目标。").grid(
        row=0, columnspan=7, sticky="w")
    for col, label in enumerate(("关节", "当前电机角", "模型零位（°）", "方向 ±1", "电机/关节倍率",
                                 "电机下限（°）", "电机上限（°）")):
        ttk.Label(pane, text=label).grid(row=1, column=col, padx=4)
    for axis in range(JOINT_COUNT):
        row = axis + 2
        motor = states[axis].position_deg if states is not None else np.nan
        ttk.Label(pane, text=f"J{axis + 1}").grid(row=row, column=0)
        ttk.Label(pane, text=f"{motor:+.2f}°" if np.isfinite(motor) else "—").grid(row=row, column=1)
        limits = (cal.min_deg[axis], cal.max_deg[axis]) if cal.has_limits(axis) else ("", "")
        values = (cal.zero_deg[axis], cal.direction[axis], cal.ratio[axis], *limits)
        edits = []
        for col, value in enumerate(values, 2):
            entry = ttk.Entry(pane, width=12)
            entry.insert(0, str(value))
            entry.grid(row=row, column=col, padx=4, pady=2)
            edits.append(entry)
        fields.append(edits)

    notice = ttk.Label(pane, wraplength=580)
    notice.grid(row=9, columnspan=7, sticky="w", pady=(6, 0))

    def save():
        try:
            zero, direction, ratio, lo, hi = zip(
                *([entry.get().strip() or None for entry in row] for row in fields))
            zero, direction, ratio = (cal._angles(v) for v in (zero, direction, ratio))
            lower, upper = cal.parse_limits(list(lo), list(hi))
            updated = replace(cal, zero_deg=zero, direction=direction, ratio=ratio,
                              min_deg=lower, max_deg=upper)
            model_lower, model_upper = updated.model_limits(link.limits)
            impossible = np.flatnonzero(model_lower >= model_upper)
            if impossible.size:
                axes = "、".join(f"J{i + 1}" for i in impossible)
                raise ValueError(f"{axes} 的行程和模型限位没有交集")
            updated.save(path, side)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            notice.configure(text=str(exc))
            return False
        # Let any in-flight command finish using the original mapping.
        link.cancel()
        apply_when_closed(updated)
        return True

    def apply_when_closed(updated):
        if link.is_opening_or_connected():
            root.after(25, apply_when_closed, updated)
            return
        link.calibration = updated
        saved()
        if dialog.winfo_exists():
            dialog.destroy()

    def submit():
        save_button.state(["disabled"])
        if not save():
            save_button.state(["!disabled"])

    def fill_current_zero():
        current = link.fresh_states()
        if current is None:
            notice.configure(text="请先连接实机并等待七轴反馈")
            return
        for axis, state in enumerate(current):
            if not np.isfinite(state.position_deg):
                notice.configure(text=f"J{axis + 1} 当前反馈无效")
                return
        for axis, state in enumerate(current):
            fields[axis][0].delete(0, "end")
            fields[axis][0].insert(0, f"{state.position_deg:.4f}")
        notice.configure(text="已填入当前电机角，请点击保存生效")

    buttons = ttk.Frame(pane)
    buttons.grid(row=10, columnspan=7, pady=8)
    ttk.Button(buttons, text="当前角填入零位", command=fill_current_zero).pack(side="left", padx=(0, 8))
    save_button = ttk.Button(buttons, text="保存并断开串口" if link.is_opening_or_connected() else "保存",
                             command=submit)
    save_button.pack(side="left")


def run_panel(calibrations, calibration_path=None):
    sim = DualArmControl()
    model, data = sim.model, sim.data
    links = {}
    for side, calibration in calibrations.items():
        links[side] = HardwareSession(calibration, *sim.arms[side].model_limits)
    root = tk.Tk()
    root.title("arm4 双臂 PSO 控制")
    port_boxes = {}
    port_buttons, link_status = {}, {}
    available_ports = None
    matched_ports = set()
    port_summary = ""
    if links:
        ports_bar = ttk.Frame(root, padding=(12, 8))
        ports_bar.pack(fill="x")
        port_status = ttk.Label(ports_bar)
        port_status.grid(row=2, column=0, columnspan=10, sticky="w")

        def apply_port(side):
            link = links[side]
            box = port_boxes[side]
            selected = box.get()
            if selected and any(other != side and peer.calibration.port == selected
                                for other, peer in links.items()):
                box.set(link.calibration.port or "")
                port_status.configure(text=f"{selected} 已分配给另一侧")
                return
            try:
                link.select_port(selected)
                port_status.configure(text=port_summary)
            except RuntimeError as exc:
                box.set(link.calibration.port or "")
                port_status.configure(text=str(exc))

        def refresh_ports():
            nonlocal available_ports, matched_ports, port_summary
            try:
                devices = list_serial_ports()
            except (ImportError, OSError) as exc:
                port_status.configure(text=f"无法读取串口列表：{exc}")
                return
            available_ports = set(devices)
            matched_ports = {port for port, (_, matches) in devices.items() if matches}
            summary = "、".join(f"{port} {name}{'（匹配控制板）' if matches else ''}"
                               for port, (name, matches) in sorted(devices.items()))
            port_summary = f"Windows 当前端口：{summary}" if summary else "Windows 当前未发现串口"
            port_status.configure(text=port_summary)
            for side, box in port_boxes.items():
                link = links[side]
                selected = link.calibration.port or ""
                if selected and selected not in devices:
                    if link.is_opening_or_connected():
                        link.cancel()
                    else:
                        link.select_port(None)
                    link.status = f"{selected} 已不在 Windows 端口列表"
                box.configure(values=("", *sorted(devices)))
                box.set(selected if selected in devices else "")

        def toggle_port(side):
            link = links[side]
            if link.is_opening_or_connected():
                link.cancel()
            else:
                try:
                    if not link.calibration.port and len(matched_ports) == 1:
                        port = next(iter(matched_ports))
                        if all(peer.calibration.port != port for other, peer in links.items() if other != side):
                            port_boxes[side].set(port)
                            apply_port(side)
                    link.connect()
                except (RuntimeError, ValueError) as exc:
                    link.status = str(exc)

        for column, (side, link) in enumerate(links.items()):
            offset = column * 4
            ttk.Label(ports_bar, text=f"{LABELS[side].split(' · ')[0]}串口").grid(row=0, column=offset)
            box = ttk.Combobox(ports_bar, state="readonly", width=9)
            box.grid(row=0, column=offset + 1, padx=(4, 10))
            box.bind("<<ComboboxSelected>>", lambda _event, s=side: apply_port(s))
            port_boxes[side] = box
            button = ttk.Button(ports_bar, text="连接实机", command=lambda s=side: toggle_port(s))
            button.grid(row=0, column=offset + 2, padx=(0, 12))
            port_buttons[side] = button
            link_status[side] = ttk.Label(ports_bar, wraplength=420)
            link_status[side].grid(row=1, column=offset, columnspan=4, sticky="w")
        ttk.Button(ports_bar, text="刷新串口", command=refresh_ports).grid(row=0, column=8)
        refresh_ports()
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True)
    pane = ttk.Frame(tabs, padding=12)
    joints_pane = ttk.Frame(tabs, padding=12)
    tabs.add(pane, text="点位跟踪")
    tabs.add(joints_pane, text="关节角度")
    running, closed = False, False
    arms_on, status, align_targets, mirrored_states = {}, {}, {}, {}
    point_refresh, joint_refresh, joint_enter, joint_exit = [], [], [], []
    power_actions = {}
    joint_ids = {side: arm_actuators(model, side, gripper=True) for side in sim.arms}
    qpos_ids = {side: model.jnt_qposadr[model.actuator_trnid[ids, 0]] for side, ids in joint_ids.items()}
    sim_limits = {side: np.rad2deg(model.actuator_ctrlrange[ids]) for side, ids in joint_ids.items()}

    def configure(side):
        arm = sim.arms[side]
        link = links.get(side)
        tracking = link is not None and link.tracking.is_set()
        if arm.hardware_limits and not tracking:
            arm.set_hardware_limits()
        active = tracking or (running and arms_on[side].get())
        if active != arm.active:
            arm.set_active(data, active)

    def toggle():
        nonlocal running
        running = not running
        start.configure(text="停止仿真跟踪" if running else "开始仿真跟踪")
        for side in sim.arms:
            configure(side)

    def close():
        nonlocal closed
        closed = True

    def change_mode(_event):
        if tabs.select() == str(joints_pane):
            for link in links.values():
                link.stop_tracking()
            if running:
                toggle()
            for side in sim.arms:
                configure(side)
            for enter in joint_enter:
                enter()
        else:
            for leave in joint_exit:
                leave()

    tabs.bind("<<NotebookTabChanged>>", change_mode)

    def build_arm(side, arm, column):
        box = ttk.LabelFrame(pane, text=LABELS[side], padding=10)
        box.grid(row=1, column=column, sticky="nsew", padx=4)
        arms_on[side] = tk.BooleanVar(root, True)
        ttk.Checkbutton(box, text="运行这只臂的 PSO", variable=arms_on[side],
                        command=lambda: configure(side)).grid(row=0, columnspan=3, sticky="w")
        position = [tk.StringVar(root, f"{value:.3f}") for value in data.mocap_pos[arm.mocap]]
        for axis, (name, value) in enumerate(zip("XYZ", position)):
            ttk.Label(box, text=f"{name} / m").grid(row=3, column=axis)
            ttk.Entry(box, textvariable=value, width=9).grid(row=4, column=axis, padx=2)
        message = ttk.Label(box, wraplength=325)
        message.grid(row=6, columnspan=3, sticky="w")

        def set_xyz():
            try:
                coords = np.array([float(value.get()) for value in position])
                if not np.all(np.isfinite(coords)):
                    raise ValueError
            except ValueError:
                message.configure(text="请输入三个有限坐标")
                return
            data.mocap_pos[arm.mocap] = coords
            message.configure(text="")

        def align_ball():
            coords = data.site_xpos[arm.ik.ee_site_id]
            data.mocap_pos[arm.mocap] = coords
            for entry, value in zip(position, coords):
                entry.set(f"{value:.3f}")
            message.configure(text="")

        align_targets[side] = align_ball

        def sync_simulation():
            if arm.active:
                message.configure(text="请先停止该臂跟踪，再同步仿真姿态")
                return
            try:
                q = links[side].model_feedback_pose()
            except ValueError as exc:
                message.configure(text=str(exc))
                return
            arm.sync_pose(data, q)
            align_ball()
            message.configure(text="已用 J1–J7 反馈同步仿真，目标球已对准夹爪")

        if side in links:
            link = links[side]

            def toggle_hardware():
                if link.tracking.is_set():
                    link.stop_tracking()
                    configure(side)
                    return
                try:
                    pose, bounds = link.tracking_setup()
                    link.start(pose)
                except (RuntimeError, ValueError) as exc:
                    message.configure(text=str(exc))
                    return
                arm.set_hardware_limits(bounds)
                arm.sync_pose(data, pose)
                align_ball()
                configure(side)

            track_button = ttk.Button(box, text="开始实机跟踪", command=toggle_hardware)
            track_button.grid(row=1, columnspan=3, sticky="w")
            ttk.Button(box, text="用实机姿态同步仿真", command=sync_simulation).grid(
                row=2, columnspan=3, sticky="w", pady=(2, 4))
        ttk.Button(box, text="设置坐标", command=set_xyz).grid(row=5, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Button(box, text="对准夹爪", command=align_ball).grid(row=5, column=2, sticky="e")
        status[side] = ttk.Label(box, width=40)
        status[side].grid(row=7, columnspan=3, sticky="w")
        feedback = ttk.Frame(box)
        feedback.grid(row=8, columnspan=3, sticky="ew", pady=(6, 0))
        source, readouts = build_readouts(feedback, side)
        def refresh():
            show_readouts(side, source, readouts)
            if side in links:
                track_button.configure(text="停止实机跟踪" if link.tracking.is_set() else "开始实机跟踪")

        point_refresh.append(refresh)

    def build_readouts(box, side):
        box.columnconfigure(1, minsize=112, weight=1)
        source = ttk.Label(box, text="实际角（°）")
        source.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(box, text="−          0°          +", anchor="center").grid(row=1, column=1, sticky="ew")
        ranges = np.max(np.abs(sim_limits[side]), axis=1)
        readouts = []
        for index, radius in enumerate(ranges):
            name = f"J{index + 1}" if index < JOINT_COUNT else "J8 夹爪仿真"
            ttk.Label(box, text=name).grid(row=index + 2, column=0, sticky="w", padx=(0, 4))
            readouts.append(JointReadout(box, index + 2, radius))
        return source, readouts

    def show_readouts(side, source, readouts):
        link = links.get(side)
        q_deg = np.rad2deg(data.qpos[qpos_ids[side]])
        if link is None:
            source.configure(text="仿真实际角（°）")
            for readout, angle in zip(readouts, q_deg):
                readout.show(angle, "")
            return None
        source.configure(text="关节实际角（°）／电机原始角（°）")
        states = link.fresh_states()
        if states is not None:
            for index, (readout, state) in enumerate(zip(readouts, states)):
                angle = np.rad2deg(link.calibration.to_model(state.position_deg, index))
                power = STATE_LABELS.get(state.state, f"状态 {state.state}")
                label = f"/ {state.position_deg:+.2f}° {power}" if np.isfinite(angle) else "反馈无效"
                readout.show(angle, label)
        else:
            if not link.is_opening_or_connected():
                message = "未连接"
            else:
                message = "反馈已过期" if link.telemetry is not None else "等待反馈"
            for readout in readouts[:JOINT_COUNT]:
                readout.show(np.nan, message)
        readouts[-1].show(q_deg[-1], "")
        return states

    def build_joint_panel(side, column):
        name = LABELS[side].split(" · ")[0]
        box = ttk.LabelFrame(joints_pane, text=name, padding=8)
        box.grid(row=1, column=column, sticky="nsew", padx=4)
        link = links.get(side)
        source, readouts = build_readouts(box, side)
        bounds = [tuple(pair) for pair in sim_limits[side]]
        real_axes = range(JOINT_COUNT if link else 0)
        targets, entries, sliders = [], [], []
        edited = [False] * len(bounds)
        seeded = [False] * len(bounds)
        power_buttons = []
        realtime = False
        message = ttk.Label(box, wraplength=435)
        message.grid(row=12, columnspan=7, sticky="w")
        limits_note = ttk.Label(box, wraplength=435)
        limits_note.grid(row=11, columnspan=7, sticky="w")

        def set_target(index, value):
            low, high = bounds[index]
            angle = float(np.clip(value, low, high))
            targets[index].set(angle)
            entries[index].delete(0, "end")
            entries[index].insert(0, repr(angle))
            return angle

        def send(index, angle, *, live=False):
            if index not in real_axes:
                data.ctrl[joint_ids[side][index]] = np.deg2rad(angle)
                return
            try:
                states = link.fresh_states()
                if not link.joint_connected or states is None:
                    raise ValueError("请先连接实机并等待七轴反馈，或等待实机跟踪停止")
                if states[index].state != 1:
                    raise ValueError(f"请先使能 J{index + 1}")
                q = np.deg2rad(angle)
                if live:
                    link.request_live_position(index, q)
                else:
                    link.request("position", index, q)
                message.configure(text="")
            except (RuntimeError, ValueError) as exc:
                message.configure(text=str(exc))

        def enter_angle(index, *, send_now=False):
            edited[index] = True
            try:
                angle = float(entries[index].get())
                low, high = bounds[index]
                if not np.isfinite(angle):
                    raise ValueError("请输入有限的目标角度")
                if not low <= angle <= high:
                    raise ValueError(f"J{index + 1} 目标范围 {low:+.4f}° 至 {high:+.4f}°")
            except ValueError as exc:
                message.configure(text=str(exc))
                return
            set_target(index, angle)
            message.configure(text="")
            if send_now:
                send(index, angle)

        def slide(index, raw):
            edited[index] = True
            angle = set_target(index, float(raw))
            if realtime:
                send(index, angle, live=True)

        def set_realtime(enabled):
            nonlocal realtime
            if link:
                try:
                    link.set_realtime(enabled)
                except RuntimeError as exc:
                    message.configure(text=str(exc))
                    return
            realtime = enabled
            live_button.configure(text=f"实时调节：{'开' if realtime else '关'}")
            if enabled:
                message.configure(text="")

        def power(enabled, index=None):
            set_realtime(False)
            try:
                link.request("enable" if enabled else "disable", index)
                message.configure(text="")
            except RuntimeError as exc:
                message.configure(text=str(exc))

        ttk.Label(box, text="关节目标角（°）").grid(row=0, column=3, columnspan=2, sticky="w")
        ttk.Label(box, text="−          0°          +", anchor="center").grid(row=1, column=3, sticky="ew")
        box.columnconfigure(3, minsize=112, weight=1)
        for index, bound in enumerate(bounds):
            row = index + 2
            target = tk.DoubleVar(box)
            radius = max(1., max(map(abs, bound)))
            slider = ttk.Scale(box, from_=-radius, to=radius, variable=target, length=110,
                               command=lambda value, i=index: slide(i, value))
            slider.grid(row=row, column=3, sticky="ew", padx=3, pady=2)
            entry = ttk.Entry(box, width=9)
            entry.grid(row=row, column=4, sticky="w")
            entry.bind("<Key>", lambda _event, i=index: edited.__setitem__(i, True))
            entry.bind("<Return>", lambda _event, i=index: enter_angle(i))
            button = ttk.Button(box, text="发送", width=5, command=lambda i=index: enter_angle(i, send_now=True))
            button.grid(row=row, column=5, padx=2, pady=2)
            targets.append(target)
            entries.append(entry)
            sliders.append(slider)
            if index in real_axes:
                controls = ttk.Frame(box)
                controls.grid(row=row, column=6, sticky="w", padx=(4, 0))
                on = ttk.Button(controls, text="使能", width=5, command=lambda i=index: power(True, i))
                off = ttk.Button(controls, text="失能", width=5, command=lambda i=index: power(False, i))
                on.pack(side="left")
                off.pack(side="left", padx=(2, 0))
                power_buttons.append((on, off))

        actions = ttk.Frame(box)
        actions.grid(row=10, columnspan=7, sticky="w", pady=(6, 2))
        live_button = ttk.Button(actions, text="实时调节：关", command=lambda: set_realtime(not realtime))
        live_button.pack(side="left")
        arm_power = []
        teach_button = None
        zero_button = None
        if link:
            power_actions[side] = power
            ttk.Label(box, text="电机使能").grid(row=0, column=6, sticky="w", padx=4)
            for text, enabled in (("全部使能", True), ("全部失能", False)):
                button = ttk.Button(actions, text=text, command=lambda e=enabled: power(e))
                button.pack(side="left", padx=(5, 0))
                arm_power.append(button)

            def toggle_teach():
                set_realtime(False)
                try:
                    link.request("teach", None, not link.teach_mode)
                    message.configure(text="")
                except RuntimeError as exc:
                    message.configure(text=str(exc))

            teach_button = ttk.Button(actions, text="牵引示教：关", command=toggle_teach)
            teach_button.pack(side="left", padx=(5, 0))

            if calibration_path is not None:
                def saved():
                    load_bounds()
                    for index in real_axes:
                        edited[index] = seeded[index] = False
                        set_target(index, 0.)
                    mirrored_states.pop(side, None)
                    message.configure(text="已保存共享零位与行程，请重新连接")

                def zero_here():
                    states = link.fresh_states()
                    if not link.joint_connected or states is None:
                        message.configure(text="请先连接实机并等待七轴反馈")
                        return
                    try:
                        motor_deg = np.array([state.position_deg for state in states], dtype=float)
                        if not np.all(np.isfinite(motor_deg)):
                            raise ValueError("当前七轴反馈包含无效角度")
                        home_deg = np.rad2deg(HOME_BY_SIDE[side])
                        zero = motor_deg - link.calibration.direction * link.calibration.ratio * home_deg
                        updated = replace(link.calibration, zero_deg=zero)
                        model_lower, model_upper = updated.model_limits(link.limits)
                        impossible = np.flatnonzero(model_lower >= model_upper)
                        if impossible.size:
                            axes = "、".join(f"J{i + 1}" for i in impossible)
                            raise ValueError(f"{axes} 设零后行程与模型限位无交集，请先调整「零位与行程」")
                        updated.save(calibration_path, side)
                    except (OSError, KeyError, TypeError, ValueError) as exc:
                        message.configure(text=str(exc))
                        return
                    link.calibration = updated
                    load_bounds()
                    for index in real_axes:
                        edited[index] = seeded[index] = False
                        set_target(index, float(home_deg[index]))
                    mirrored_states.pop(side, None)
                    message.configure(text="已将当前实机位置设为自然下垂零位并同步模型")

                zero_button = ttk.Button(actions, text="一键设零", command=zero_here)
                zero_button.pack(side="left", padx=(5, 0))
                ttk.Button(actions, text="零位与行程", command=lambda: edit_calibration(
                    root, side, link, calibration_path, saved)).pack(side="left", padx=(5, 0))

        def load_bounds():
            if link is None:
                return
            lower, upper = np.rad2deg(link.calibration.model_limits(link.limits))
            for index in real_axes:
                bounds[index] = ((lower[index], upper[index]) if lower[index] < upper[index]
                                 else tuple(sim_limits[side][index]))
                radius = max(1., max(map(abs, bounds[index])))
                sliders[index].configure(from_=-radius, to=radius)
            missing = "、".join(f"J{i + 1}" for i in real_axes if not link.calibration.has_limits(i))
            limits_note.configure(text=f"未设实机行程：{missing}（当前按模型限位控制，可在控制后补填限幅）。"
                                  if missing else "")

        def enter():
            for index in real_axes:
                seeded[index] = False
            for index in range(len(bounds)):
                if index not in real_axes:
                    set_target(index, np.rad2deg(data.ctrl[joint_ids[side][index]]))

        def refresh():
            states = show_readouts(side, source, readouts)
            connected = bool(link and link.joint_connected)
            if realtime and link and (not connected or states is None
                                      or not link.realtime_enabled):
                set_realtime(False)
            for index in real_axes:
                if not connected:
                    seeded[index] = False
                if connected and states is not None and (link.teach_mode or (not edited[index] and not seeded[index])):
                    angle = np.rad2deg(link.calibration.to_model(states[index].position_deg, index))
                    if np.isfinite(angle):
                        set_target(index, angle)
                        seeded[index] = True
            if teach_button is not None:
                teach_button.configure(text=f"牵引示教：{'开' if link.teach_mode else '关'}")
                teach_button.state(["!disabled"] if connected and states is not None else ["disabled"])
            if zero_button is not None:
                zero_button.state(["!disabled"] if connected and states is not None else ["disabled"])
            if arm_power:
                arm_power[0].state(["!disabled"] if connected and states is not None else ["disabled"])
                arm_power[1].state(["!disabled"] if connected else ["disabled"])
            for index, (on, off) in enumerate(power_buttons):
                can_enable = connected and states is not None and states[index].state != 1
                on.state(["!disabled"] if can_enable else ["disabled"])
                off.state(["!disabled"] if connected else ["disabled"])

        load_bounds()
        for index in range(len(bounds)):
            set_target(index, np.rad2deg(data.ctrl[joint_ids[side][index]]))
        joint_refresh.append(refresh)
        joint_enter.append(enter)
        joint_exit.append(lambda: set_realtime(False))

    ttk.Label(pane, text="双击目标球选中 · Ctrl + 右键拖动 · 加 Shift 在水平面移动").grid(
        row=0, columnspan=2, sticky="w", padx=4, pady=(0, 8))
    for column, (side, arm) in enumerate(sim.arms.items()):
        build_arm(side, arm, column)
        build_joint_panel(side, column)
        pane.columnconfigure(column, weight=1)
        joints_pane.columnconfigure(column, weight=1)
    ttk.Label(joints_pane, text="滑块或输入框用于预设关节角。点「发送」提交，实时调节开启后拖动滑块即提交。").grid(
        row=0, columnspan=2, sticky="w", padx=4, pady=(0, 8))
    if links:
        joint_actions = ttk.Frame(joints_pane)
        joint_actions.grid(row=2, columnspan=2, sticky="ew", pady=(8, 0))
        joint_action_status = ttk.Label(joints_pane)
        joint_action_status.grid(row=3, columnspan=2, sticky="w")

        def power_connected(enabled):
            results = []
            for side, link in links.items():
                if link.joint_connected:
                    label = LABELS[side].split(" · ")[0]
                    power_actions[side](enabled)
                    results.append(label)
            joint_action_status.configure(text=f"{'、'.join(results)}：查看上方串口和各轴反馈" if results
                                          else "请先连接实机并等待反馈，或先停止实机点位输出")

        ttk.Button(joint_actions, text="使能所有已连接臂", command=lambda: power_connected(True)).pack(side="left")
        ttk.Button(joint_actions, text="失能所有已连接臂", command=lambda: power_connected(False)).pack(side="left")
    start = ttk.Button(pane, text="开始仿真跟踪", command=toggle)
    start.grid(row=2, columnspan=2, sticky="ew", padx=4, pady=(8, 0))
    root.protocol("WM_DELETE_WINDOW", close)
    for refresh in (*point_refresh, *joint_refresh):
        refresh()

    period = 1 / VIEW_HZ
    steps = round(period / model.opt.timestep)
    frame = 0
    try:
        with mj.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
            view_upper_body(viewer)
            while viewer.is_running() and not closed:
                started = monotonic()
                # sync writes mouse perturbations into mocap_pos; Tk may also move a ball.
                viewer.sync()
                root.update()
                if closed:
                    break
                if frame % 2 == 0:
                    for side, link in links.items():
                        configure(side)
                        arm = sim.arms[side]
                        states = link.fresh_states()
                        if states is None:
                            mirrored_states.pop(side, None)
                        elif not arm.active and link.joint_connected:
                            try:
                                q, _ = link.model_feedback_pose_clamped()
                            except ValueError:
                                continue
                            arm.sync_pose(data, q)
                            if states is not mirrored_states.get(side) and (
                                    side not in mirrored_states or tabs.select() == str(joints_pane) or link.teach_mode):
                                align_targets[side]()
                            mirrored_states[side] = states
                    sim.update()
                mj.mj_step(model, data, nstep=steps)
                if frame % 2 == 0:
                    for side, box in port_boxes.items():
                        link = links[side]
                        busy = link.is_opening_or_connected()
                        selected = link.calibration.port
                        if (not busy and selected and available_ports is not None
                                and selected not in available_ports):
                            link.select_port(None)
                            link.status = f"{selected} 已不在 Windows 端口列表"
                        state = "disabled" if busy else "readonly"
                        if str(box.cget("state")) != state:
                            box.configure(state=state)
                        button_text = "正在断开" if busy and link.stop.is_set() else "断开" if busy else "连接实机"
                        port_buttons[side].configure(text=button_text)
                        link_status[side].configure(text=link.status)
                    active_readouts = joint_refresh if tabs.select() == str(joints_pane) else point_refresh
                    for refresh in active_readouts:
                        refresh()
                    for side, arm in sim.arms.items():
                        point = data.mocap_pos[arm.mocap]
                        distance = np.linalg.norm(data.site_xpos[arm.ik.ee_site_id] - point)
                        state = "跟踪中" if arm.active else "保持"
                        if arm.active and arm.residual is not None and arm.residual > ACCEPT_ERROR:
                            state = "当前目标暂无可用逆解"
                        status[side].configure(text=f"{state}  |  距离 {distance * 1000:.1f} mm\n"
                                                    f"目标 {point[0]:+.3f}  {point[1]:+.3f}  {point[2]:+.3f} m")
                        if side in links and links[side].tracking.is_set():
                            links[side].publish(data.ctrl[arm.ids])
                frame += 1
                sleep(max(0., period - monotonic() + started))
    finally:
        for link in links.values():
            link.cancel()
        for link in links.values():
            if link.thread is not None:
                link.thread.join(timeout=3.5)
        root.destroy()
