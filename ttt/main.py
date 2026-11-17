#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo 7-DOF 机械臂控制与仿真主工程入口 (Main Orchestrator Entrypoint)
==================================================================
运行环境：Anaconda t88 (MuJoCo 3.4.0)
系统架构重构说明：
  1. 轨迹控制与规划模块：[trajectory_controller.py]
     - 包含 PSO 全局逆解寻优、关节物理限位与速度全约束、五次多项式平滑轨迹规划。
  2. 刚体动力学与 PD 伺服自动执行模块：[dynamics_simulator.py]
     - 包含 MuJoCo 刚体动力学建模 (Implicitfast 积分器 500 Hz)、阶梯 PD 闭环控制律、
       收到关节角度改变指令后自动执行机制与 3D 视窗鼠标扰动交互。
  3. 独立人机交互面板程序：[interaction_panel.py]
     - 包含 2D 独立悬浮 Tkinter 控制界面、7 自由度微调、姿态预设与末端测距卡片。
"""

import os
import sys
import tkinter as tk

# 引入重构后的三大核心独立模块
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from trajectory_controller import TrajectoryController
from dynamics_simulator import DynamicsSimulator
from interaction_panel import InteractionPanel


def main():
    # 1. 确定加载模型代号 (默认 arm4)
    target_model = sys.argv[1] if len(sys.argv) > 1 else "arm4"

    print("=" * 70)
    print(f"      MuJoCo 机械臂控制与仿真系统总成启动 (主模型: {target_model})      ")
    print("=" * 70)
    print(" [架构解耦模式]：")
    print("   -> 轨迹控制模块: trajectory_controller.py (PSO-IK + 限位约束 + 五次多项式)")
    print("   -> 动力学执行器: dynamics_simulator.py    (刚体力学建模 + 阶梯 PD + 指令自动执行)")
    print("   -> 交互面板模块: interaction_panel.py      (2D 独立悬浮控制面板 + 状态监控)")
    print("=" * 70 + "\n")

    # 2. 实例化刚体动力学仿真器与 PD 伺服自动执行引擎
    simulator = DynamicsSimulator(model_name=target_model)

    # 3. 实例化轨迹控制与多重约束规划器
    trajectory_controller = TrajectoryController(simulator.model)

    # 4. 在独立守护线程中启动刚体动力学推演与 3D 视窗渲染 (500 Hz)
    simulator.start_in_thread()

    # 5. 构建并启动独立 2D 图形控制面板 (主线程 Tkinter)
    root = tk.Tk()
    panel = InteractionPanel(
        root=root,
        simulator=simulator,
        trajectory_controller=trajectory_controller,
    )

    def on_closing():
        simulator.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        simulator.stop()
        print("\n主仿真引擎与交互面板已安全终止退出。")


if __name__ == "__main__":
    main()
