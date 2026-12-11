#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Startup options -> T-shaped dual-arm PSO or an explicit single-arm variant."""

import argparse
import os
from pathlib import Path
import sys

if __package__:
    from .arm4_models import VARIANTS
else:
    from arm4_models import VARIANTS

DEFAULT_HARDWARE_CONFIG = Path(__file__).resolve().with_name("arm4_calibration.json")


def hardware_config_path():
    configured = os.environ.get("ARM_HARDWARE_CONFIG", "").strip().strip('"')
    if configured:
        return Path(configured)
    path = DEFAULT_HARDWARE_CONFIG
    if not path.exists():
        template = path.with_name("arm4_calibration.example.json").read_text(encoding="utf-8")
        try:
            with path.open("x", encoding="utf-8") as output:
                output.write(template)
        except FileExistsError:
            pass
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="arm4 T 型双臂实时 PSO 控制")
    parser.add_argument("single_arm_variant", nargs="?", choices=VARIANTS,
                        help="explicitly open the legacy single-arm panel")
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument("--hardware-config", help="JSON with per-arm USART and calibration")
    hardware.add_argument("--hardware", action="store_true",
                          help="load arm4_calibration.json or ARM_HARDWARE_CONFIG")
    args = parser.parse_args(argv)
    if args.single_arm_variant:
        if args.hardware_config or args.hardware:
            parser.error("USART control is available in dual-arm PSO mode")
        return run_single_arm(args.single_arm_variant)
    if __package__:
        from .dual_arm_app import run_panel
        from .dual_arm_hardware import MotorCalibration
    else:
        from dual_arm_app import run_panel
        from dual_arm_hardware import MotorCalibration
    path = args.hardware_config
    try:
        if args.hardware:
            path = hardware_config_path()
        calibrations = MotorCalibration.load(path) if path is not None else {}
    except (ValueError, OSError) as exc:
        if args.hardware and (path is None or path == DEFAULT_HARDWARE_CONFIG):
            parser.error(f"{DEFAULT_HARDWARE_CONFIG}\n请检查该文件中的关节标定数据。\n{exc}")
        parser.error(f"{path}: {exc}")
    run_panel(calibrations, path)
    return 0


def run_single_arm(target_model):
    import tkinter as tk

    if __package__:
        from .trajectory_controller import TrajectoryController
        from .dynamics_simulator import DynamicsSimulator
        from .interaction_panel import InteractionPanel
    else:
        from trajectory_controller import TrajectoryController
        from dynamics_simulator import DynamicsSimulator
        from interaction_panel import InteractionPanel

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
    sys.exit(main())
