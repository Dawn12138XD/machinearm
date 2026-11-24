#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂独立交互控制面板程序 (Interaction Panel GUI Module)
==================================================================
运行环境：Anaconda t88 (MuJoCo 3.4.0)
核心功能：
  1. 2D 独立悬浮图形化交互界面 (Tkinter / ttk)
  2. 7 自由度关节独立微调按钮组 ([-10°] [-1°] [+1°] [+10°] [0°]) 与连续角度滑动条
  3. 空间目标小球三维坐标全功能操控区 (X/Y/Z 轴 [-5cm] [-1cm] [+1cm] [+5cm] 微调、一键复位与随机重置)
  4. 毫秒级末端与目标距离实时几何测距高亮显示
  5. 快捷姿态预设 (全部归零 0°、工作就绪 Ready、紧凑折叠 Fold、一键对准预设 Aim)
  6. 粒子群 (PSO) 智能逼近寻优与平滑轨迹一键触发
  7. 运行模式实时切换 (手动控制 Manual / 自动正弦 Sine / 失重漂浮 Zero-G)
"""

import sys
import os
import time
import threading
from typing import Optional
import numpy as np
import tkinter as tk
from tkinter import ttk

# 相对路径导入动力学仿真与轨迹控制模块
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from trajectory_controller import TrajectoryController, TrajectoryPlanResult
from dynamics_simulator import DynamicsSimulator

# 关节名称与机械结构中文注记
JOINT_NAMES = [
    ("Joint 1", "基座旋转 (Yaw)"),
    ("Joint 2", "大臂俯仰 (Pitch)"),
    ("Joint 3", "大臂横滚 (Roll)"),
    ("Joint 4", "肘部俯仰 (Pitch)"),
    ("Joint 5", "小臂横滚 (Roll)"),
    ("Joint 6", "腕部俯仰 (Pitch)"),
    ("Joint 7", "末端旋转 (Roll)"),
]


class InteractionPanel:
    """机械臂 2D 悬浮人机交互控制面板类"""

    def __init__(
        self,
        root: tk.Tk,
        simulator: DynamicsSimulator,
        trajectory_controller: TrajectoryController,
    ):
        """
        :param root: Tkinter 根窗口实例
        :param simulator: 动力学仿真器与 PD 伺服执行引擎实例
        :param trajectory_controller: 轨迹约束与规划控制器实例
        """
        self.root = root
        self.sim = simulator
        self.tc = trajectory_controller
        self.nu = simulator.nu

        self.root.title(f"MuJoCo 7-DOF 机械臂智能控制与目标交互系统 - [{self.sim.model_name}]")
        self.root.geometry(f"750x{760 + 42 * (self.nu - 7)}")
        self.root.minsize(720, 720)
        self.root.configure(bg="#f3f4f6")

        # 样式配置
        self.style = ttk.Style()
        self.style.theme_use("clam")

        self.sliders = []
        self.val_labels = []
        self.target_val_labels = []  # X, Y, Z 显示标签
        self.updating_from_sim = True

        # 构建 UI 布局
        self._build_header()
        self._build_joint_controls()
        self._build_target_control_card()
        self._build_presets()

        self.updating_from_sim = False
        self._start_gui_loop()

    # --------------------------------------------------------------------------
    # UI 视图构建
    # --------------------------------------------------------------------------
    def _build_header(self):
        """顶部标题栏与工作模式切换单选按钮"""
        header_frame = tk.Frame(self.root, bg="#1e293b", pady=8, padx=12)
        header_frame.pack(fill="x")

        title_lbl = tk.Label(
            header_frame,
            text=f"🤖 机械臂动力学仿真控制系统 ({self.sim.model_name})",
            font=("微软雅黑", 12, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        )
        title_lbl.pack(side="left")

        mode_frame = tk.Frame(header_frame, bg="#1e293b")
        mode_frame.pack(side="right")

        self.mode_var = tk.StringVar(value=self.sim.mode)
        modes = [("手动控制", "manual"), ("自动正弦", "sine"), ("失重漂浮", "zero_g")]
        for text, val in modes:
            btn = tk.Radiobutton(
                mode_frame, text=text, variable=self.mode_var, value=val,
                command=self._on_mode_change, bg="#1e293b", fg="#e2e8f0", selectcolor="#0f172a",
                activebackground="#1e293b", activeforeground="#38bdf8", font=("微软雅黑", 9)
            )
            btn.pack(side="left", padx=4)

    def _build_joint_controls(self):
        """机械臂 7-DOF 关节独立微调按钮组与滑动条"""
        joint_frame = tk.LabelFrame(
            self.root, text=" 关节角度控制 (Joint Angle Controls) ",
            font=("微软雅黑", 9, "bold"), bg="#f3f4f6", padx=8, pady=3
        )
        joint_frame.pack(fill="x", padx=12, pady=(4, 2))

        for i in range(self.nu):
            row_frame = tk.Frame(joint_frame, bg="#ffffff", bd=1, relief="solid", padx=6, pady=2)
            row_frame.pack(fill="x", pady=1)

            name_text, desc_text = JOINT_NAMES[i] if i < len(JOINT_NAMES) else (f"Joint {i+1}", "Gripper" if i == 7 else "")
            min_d, max_d = self.sim.q_min_deg[i], self.sim.q_max_deg[i]

            lbl_title = tk.Label(
                row_frame, text=f"{name_text} [{min_d:.0f}°~{max_d:.0f}°]\n{desc_text}",
                font=("微软雅黑", 8, "bold"), width=16, anchor="w", justify="left", bg="#ffffff", fg="#334155"
            )
            lbl_title.pack(side="left", padx=(0, 4))

            # -10° 微调
            btn_m10 = tk.Button(
                row_frame, text="-10°", width=4, font=("Consolas", 8, "bold"),
                bg="#fee2e2", activebackground="#fca5a5", bd=1,
                command=lambda idx=i: self._step_joint(idx, -10.0)
            )
            btn_m10.pack(side="left", padx=1)

            # -1° 微调
            btn_m1 = tk.Button(
                row_frame, text="-1°", width=3, font=("Consolas", 8),
                bg="#ffedd5", activebackground="#fed7aa", bd=1,
                command=lambda idx=i: self._step_joint(idx, -1.0)
            )
            btn_m1.pack(side="left", padx=1)

            # 连续角度滑动条
            slider = ttk.Scale(
                row_frame, from_=min_d, to=max_d, orient="horizontal",
                command=lambda val, idx=i: self._on_slider_moved(idx, val)
            )
            slider.set(0.0)
            slider.pack(side="left", fill="x", expand=True, padx=4)
            self.sliders.append(slider)

            # +1° 微调
            btn_p1 = tk.Button(
                row_frame, text="+1°", width=3, font=("Consolas", 8),
                bg="#ffedd5", activebackground="#fed7aa", bd=1,
                command=lambda idx=i: self._step_joint(idx, 1.0)
            )
            btn_p1.pack(side="left", padx=1)

            # +10° 微调
            btn_p10 = tk.Button(
                row_frame, text="+10°", width=4, font=("Consolas", 8, "bold"),
                bg="#dcfce7", activebackground="#86efac", bd=1,
                command=lambda idx=i: self._step_joint(idx, 10.0)
            )
            btn_p10.pack(side="left", padx=1)

            # 0° 归零
            btn_zero = tk.Button(
                row_frame, text="0°", width=3, font=("Consolas", 8),
                bg="#e2e8f0", activebackground="#cbd5e1", bd=1,
                command=lambda idx=i: self._set_joint_deg(idx, 0.0)
            )
            btn_zero.pack(side="left", padx=1)

            # 实时角度指示
            val_lbl = tk.Label(
                row_frame, text="  0.0°", width=7, font=("Consolas", 9, "bold"),
                bg="#ffffff", fg="#0369a1", anchor="e"
            )
            val_lbl.pack(side="left", padx=(3, 0))
            self.val_labels.append(val_lbl)

    def _build_target_control_card(self):
        """空间目标小球控制区与实时测距卡片 (Target Sphere Position Control)"""
        target_frame = tk.LabelFrame(
            self.root, text=" 🎯 空间目标小球操控与测距 (Target Sphere 3D Position Manipulation) ",
            font=("微软雅黑", 9, "bold"), bg="#f3f4f6", padx=8, pady=4
        )
        target_frame.pack(fill="x", padx=12, pady=(2, 2))

        # 1. 目标小球 X, Y, Z 三轴坐标微调控制行
        axis_configs = [
            (0, "X 轴 (前后向)", "[-0.80m ~ +0.80m]"),
            (1, "Y 轴 (左右向)", "[-0.80m ~ +0.80m]"),
            (2, "Z 轴 (垂直向)", "[+0.05m ~ +1.10m]"),
        ]

        init_pos = self.sim.get_target_position()

        for axis_idx, axis_name, axis_range in axis_configs:
            row = tk.Frame(target_frame, bg="#ffffff", bd=1, relief="solid", padx=6, pady=2)
            row.pack(fill="x", pady=1)

            # 轴向标题
            lbl_title = tk.Label(
                row, text=f"{axis_name} {axis_range}",
                font=("微软雅黑", 8, "bold"), width=22, anchor="w", bg="#ffffff", fg="#334155"
            )
            lbl_title.pack(side="left", padx=(0, 4))

            # -5cm (-0.05m)
            btn_m5 = tk.Button(
                row, text="-5cm", width=5, font=("Consolas", 8, "bold"),
                bg="#fee2e2", activebackground="#fca5a5", bd=1,
                command=lambda a=axis_idx: self._step_target_pos(a, -0.05)
            )
            btn_m5.pack(side="left", padx=1)

            # -1cm (-0.01m)
            btn_m1 = tk.Button(
                row, text="-1cm", width=5, font=("Consolas", 8),
                bg="#ffedd5", activebackground="#fed7aa", bd=1,
                command=lambda a=axis_idx: self._step_target_pos(a, -0.01)
            )
            btn_m1.pack(side="left", padx=1)

            # 坐标数值显示
            val_lbl = tk.Label(
                row, text=f"{init_pos[axis_idx]:+.3f} m", width=12, font=("Consolas", 10, "bold"),
                bg="#f8fafc", fg="#dc2626", bd=1, relief="sunken"
            )
            val_lbl.pack(side="left", padx=6)
            self.target_val_labels.append(val_lbl)

            # +1cm (+0.01m)
            btn_p1 = tk.Button(
                row, text="+1cm", width=5, font=("Consolas", 8),
                bg="#ffedd5", activebackground="#fed7aa", bd=1,
                command=lambda a=axis_idx: self._step_target_pos(a, +0.01)
            )
            btn_p1.pack(side="left", padx=1)

            # +5cm (+0.05m)
            btn_p5 = tk.Button(
                row, text="+5cm", width=5, font=("Consolas", 8, "bold"),
                bg="#dcfce7", activebackground="#86efac", bd=1,
                command=lambda a=axis_idx: self._step_target_pos(a, +0.05)
            )
            btn_p5.pack(side="left", padx=1)

        # 2. 末端当前世界坐标与目标小球几何距离行
        row_ee = tk.Frame(target_frame, bg="#ffffff", bd=1, relief="solid", padx=8, pady=3)
        row_ee.pack(fill="x", pady=2)

        lbl_ee_title = tk.Label(
            row_ee, text="末端实时 (Joint 7):",
            font=("微软雅黑", 8, "bold"), bg="#ffffff", fg="#475569"
        )
        lbl_ee_title.pack(side="left", padx=(0, 6))

        self.lbl_ee_coords = tk.Label(
            row_ee, text="X: +0.000m  Y: +0.000m  Z: +0.000m",
            font=("Consolas", 9), bg="#ffffff", fg="#0f172a"
        )
        self.lbl_ee_coords.pack(side="left")

        self.lbl_dist = tk.Label(
            row_ee, text="距目标小球:  -- cm",
            font=("Consolas", 10, "bold"), bg="#fef3c7", fg="#b45309", padx=8, pady=1
        )
        self.lbl_dist.pack(side="right")

        # 3. 靶点快捷功能与 PSO 智能逼近按钮组
        row_act = tk.Frame(target_frame, bg="#f3f4f6")
        row_act.pack(fill="x", pady=(3, 1))

        btn_reset_tgt = tk.Button(
            row_act, text="🎯 靶点复位 (默认 0.35, 0, 0.55)",
            font=("微软雅黑", 8, "bold"), bg="#e2e8f0", activebackground="#cbd5e1", bd=1, padx=6, pady=3,
            command=self._reset_target_pos
        )
        btn_reset_tgt.pack(side="left")

        btn_rand_tgt = tk.Button(
            row_act, text="🎲 随机靶点 (泛化测试)",
            font=("微软雅黑", 8, "bold"), bg="#ffedd5", activebackground="#fed7aa", bd=1, padx=6, pady=3,
            command=self._random_target_pos
        )
        btn_rand_tgt.pack(side="left", padx=(5, 0))

        btn_reach = tk.Button(
            row_act, text="🦾 一键对准预设 (Aim)",
            font=("微软雅黑", 8, "bold"), bg="#e0f2fe", activebackground="#7dd3fc", bd=1, padx=6, pady=3,
            command=self._set_target_aim_pose
        )
        btn_reach.pack(side="left", padx=(5, 0))

        self.btn_pso = tk.Button(
            row_act, text="🧬 粒子群 (PSO) 智能逼近",
            font=("微软雅黑", 8, "bold"), bg="#fef08a", activebackground="#fde047", bd=1, padx=8, pady=3,
            command=self._run_pso_reach
        )
        self.btn_pso.pack(side="right")

    def _build_presets(self):
        """姿态预设卡片"""
        preset_frame = tk.LabelFrame(
            self.root, text=" 机械臂快捷姿态预设 ", font=("微软雅黑", 9, "bold"), bg="#f3f4f6", padx=8, pady=3
        )
        preset_frame.pack(fill="x", padx=12, pady=(1, 4))

        btn_home = tk.Button(
            preset_frame, text="🏠 全部归零 (0°)", font=("微软雅黑", 9),
            bg="#f1f5f9", activebackground="#cbd5e1", bd=1, padx=6, pady=2,
            command=self._set_home_pose
        )
        btn_home.pack(side="left", padx=4)

        btn_ready = tk.Button(
            preset_frame, text="🦾 工作就绪姿态 (Ready)", font=("微软雅黑", 9),
            bg="#f1f5f9", activebackground="#cbd5e1", bd=1, padx=6, pady=2,
            command=self._set_ready_pose
        )
        btn_ready.pack(side="left", padx=4)

        btn_fold = tk.Button(
            preset_frame, text="📦 折叠收纳姿态 (Fold)", font=("微软雅黑", 9),
            bg="#f1f5f9", activebackground="#cbd5e1", bd=1, padx=6, pady=2,
            command=self._set_fold_pose
        )
        btn_fold.pack(side="left", padx=4)

        btn_pause = tk.Button(
            preset_frame, text="⏸ 暂停/恢复仿真", font=("微软雅黑", 9),
            bg="#f1f5f9", activebackground="#cbd5e1", bd=1, padx=6, pady=2,
            command=self._toggle_pause
        )
        btn_pause.pack(side="right", padx=4)

    # --------------------------------------------------------------------------
    # 目标小球坐标操控与更新
    # --------------------------------------------------------------------------
    def _step_target_pos(self, axis: int, delta: float):
        """增量调整目标红球空间位置"""
        self.sim.step_target_position(axis, delta)
        self._refresh_target_labels()

    def _reset_target_pos(self):
        """复位目标红球到默认位置"""
        self.sim.reset_target_position()
        self._refresh_target_labels()

    def _random_target_pos(self):
        """随机设置目标红球位置"""
        self.sim.randomize_target_position()
        self._refresh_target_labels()

    def _refresh_target_labels(self):
        """刷新目标球 X, Y, Z 坐标文本"""
        tgt_p = self.sim.get_target_position()
        for a in range(3):
            if a < len(self.target_val_labels):
                self.target_val_labels[a].config(text=f"{tgt_p[a]:+.3f} m")

    # --------------------------------------------------------------------------
    # 关节交互动作逻辑处理与指令下发
    # --------------------------------------------------------------------------
    def _on_slider_moved(self, idx: int, val_str: str):
        if self.updating_from_sim:
            return
        val = float(val_str)
        self.val_labels[idx].config(text=f"{val:6.1f}°")
        # 收到指令后自动由动力学仿真器执行
        self.sim.set_target_joint_deg(idx, val)

    def _step_joint(self, idx: int, delta_deg: float):
        self.sim.step_target_joint_deg(idx, delta_deg)
        target_degs = self.sim.get_target_joint_positions_deg()
        val = target_degs[idx]
        self.sliders[idx].set(val)
        self.val_labels[idx].config(text=f"{val:6.1f}°")

    def _set_joint_deg(self, idx: int, deg_val: float):
        self.sim.set_target_joint_deg(idx, deg_val)
        target_degs = self.sim.get_target_joint_positions_deg()
        val = target_degs[idx]
        self.sliders[idx].set(val)
        self.val_labels[idx].config(text=f"{val:6.1f}°")

    def _set_home_pose(self):
        self._set_all_angles([0.0] * self.nu)

    def _set_ready_pose(self):
        ready_angles = [0.0, 30.0, 0.0, 45.0, 0.0, 15.0, 0.0]
        self._set_all_angles(ready_angles)

    def _set_fold_pose(self):
        fold_angles = [0.0, 85.0, 0.0, 100.0, 0.0, 30.0, 0.0]
        self._set_all_angles(fold_angles)

    def _set_target_aim_pose(self):
        aim_angles = [0.0, 20.0, 0.0, 50.0, 0.0, -20.0, 0.0]
        self._set_all_angles(aim_angles)

    def _set_all_angles(self, angles: list):
        for i in range(min(self.nu, len(angles))):
            self._set_joint_deg(i, angles[i])

    def _sync_all_sliders(self, degs: np.ndarray):
        """同步回写更新面板全部滑动条与文本数值"""
        self.updating_from_sim = True
        for i in range(self.nu):
            val = float(degs[i])
            self.sliders[i].set(val)
            self.val_labels[i].config(text=f"{val:6.1f}°")
        self.updating_from_sim = False

    def _toggle_pause(self):
        self.sim.toggle_pause()

    def _on_mode_change(self):
        new_mode = self.mode_var.get()
        self.sim.set_mode(new_mode)

    # --------------------------------------------------------------------------
    # 粒子群 (PSO) 智能规划与平滑轨迹自动执行
    # --------------------------------------------------------------------------
    def _run_pso_reach(self):
        """异步启动 PSO-IK 规划线程"""
        if self.sim.is_trajectory_busy():
            return
        threading.Thread(target=self._pso_worker, daemon=True).start()

    def _pso_worker(self):
        # 确保切回手动/轨迹跟踪模式
        if self.mode_var.get() != "manual":
            self.mode_var.set("manual")
            self._on_mode_change()

        self.btn_pso.config(state="disabled", text="⏳ 正在全局寻优与规划...")

        q_curr_deg = self.sim.get_target_joint_positions_deg()
        target_pos = self.sim.get_target_position()

        print("\n" + "=" * 70)
        print(" [PSO] 启动 7-DOF 粒子群逆运动学全局求解器 (带限位强约束)...")
        print(f" [PSO] 目标空间三维坐标: [{target_pos[0]:+.3f}, {target_pos[1]:+.3f}, {target_pos[2]:+.3f}] m")

        # 调用轨迹控制器完成带限位全约束规划
        plan_res: TrajectoryPlanResult = self.tc.plan_pso_trajectory(
            target_pos=target_pos,
            q_current_deg=q_curr_deg[:self.tc.nu],
            duration=2.0,
            control_hz=50.0,
            n_particles=60,
            max_iter=100,
            tolerance=0.001,
            w_reg=0.004,
        )

        print(f" [PSO] 寻优计算完成！耗时: {plan_res.elapsed_ms:.1f} ms | 收敛代数: {plan_res.iterations} 代")
        print(f" [PSO] 理论末端几何误差: {plan_res.terminal_error_m * 1000.0:.2f} mm ({plan_res.terminal_error_m * 100.0:.3f} cm)")
        print(f" [PSO] 最优关节配置(度): {np.round(plan_res.target_q_deg, 1).tolist()}")
        print(" [PSO] 启动五次多项式平滑轨迹流自动执行 (T = 2.0s)...")
        print("=" * 70 + "\n")

        # 将平滑轨迹数组交由动力学执行引擎自动流式推进
        def on_step_callback(step_deg):
            self.root.after(0, self._sync_all_sliders, step_deg)

        def on_finished_callback():
            self.root.after(0, lambda: self.btn_pso.config(state="normal", text="🧬 粒子群 (PSO) 智能逼近"))

        auxiliary_deg = q_curr_deg[self.tc.nu:]
        trajectory_deg = np.column_stack((
            plan_res.trajectory_deg,
            np.broadcast_to(auxiliary_deg, (len(plan_res.trajectory_deg), len(auxiliary_deg))),
        ))
        self.sim.execute_trajectory_stream(
            trajectory_deg=trajectory_deg,
            dt=0.02,
            on_step=on_step_callback,
            on_finished=on_finished_callback,
        )

    # --------------------------------------------------------------------------
    # 定时器循环与状态监测刷新 (20 Hz)
    # --------------------------------------------------------------------------
    def _start_gui_loop(self):
        def update_timer():
            if not self.sim.is_running:
                self.root.destroy()
                return

            mode = self.sim.mode
            target_angles = self.sim.get_target_joint_positions_deg()
            ee_p = self.sim.get_ee_position()
            ee_d = self.sim.get_ee_distance()
            tgt_p = self.sim.get_target_position()

            # 1. 在正弦/失重模式或鼠标拖拽受力时，自动回写刷新关节滑块与数值显示
            viewer = self.sim.viewer_handle
            is_drag = (viewer and viewer.perturb.active != 0)
            if mode in ["sine", "zero_g"] or is_drag:
                self.updating_from_sim = True
                for i in range(self.nu):
                    deg_val = float(target_angles[i])
                    self.sliders[i].set(deg_val)
                    self.val_labels[i].config(text=f"{deg_val:6.1f}°")
                self.updating_from_sim = False

            # 2. 同步目标小球坐标标签 (支持 3D 鼠标拖动时的动态回显)
            for a in range(3):
                if a < len(self.target_val_labels):
                    self.target_val_labels[a].config(text=f"{tgt_p[a]:+.3f} m")

            # 3. 实时刷新末端坐标与目标点几何距离
            self.lbl_ee_coords.config(
                text=f"X: {ee_p[0]:+.3f}m  Y: {ee_p[1]:+.3f}m  Z: {ee_p[2]:+.3f}m"
            )
            dist_cm = ee_d * 100.0
            if dist_cm < 3.0:
                self.lbl_dist.config(text=f"距目标: {dist_cm:4.1f} cm (已抵达)", bg="#dcfce7", fg="#15803d")
            else:
                self.lbl_dist.config(text=f"距目标: {dist_cm:4.1f} cm", bg="#fef3c7", fg="#b45309")

            self.root.after(50, update_timer)

        self.root.after(50, update_timer)


# ==============================================================================
# 独立运行入口
# ==============================================================================
def main():
    """单独运行该程序时，自动组装动力学引擎并启动 UI"""
    print("=" * 65)
    print("        启动机械臂独立交互控制面板程序 (Interaction Panel)        ")
    print("=" * 65)

    sim = DynamicsSimulator()
    tc = TrajectoryController(sim.model)

    # 启动后台物理动力学仿真线程
    sim.start_in_thread()

    root = tk.Tk()
    panel = InteractionPanel(root, simulator=sim, trajectory_controller=tc)

    def on_closing():
        sim.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop()
        print("\n交互面板与仿真环境已安全退出。")


if __name__ == "__main__":
    main()
