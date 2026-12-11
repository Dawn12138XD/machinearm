"""Read-only USART probe used by start.bat and the standalone CLI."""

import argparse
from math import isfinite
import os
import re
import sys

if __package__:
    from . import BAUD_RATE, DmMotorSerial, detect_control_port
else:
    from __init__ import BAUD_RATE, DmMotorSerial, detect_control_port


def format_value(value: float, unit: str) -> str:
    return f"{value:+.2f} {unit}" if isfinite(value) else "无效"


def main(argv=None):
    parser = argparse.ArgumentParser(description="检测 dm-motor-h7 USART1，读取七轴状态。")
    parser.add_argument("port", nargs="?", help="控制板串口，例如 COM3。省略时读取 ARM_COM_PORT 或自动查找。")
    port = (parser.parse_args(argv).port or os.environ.get("ARM_COM_PORT", "")).strip().upper()
    if port and not re.fullmatch(r"COM[1-9][0-9]*", port):
        print("请输入 Windows 串口名，例如 COM3。", file=sys.stderr)
        return 1

    stage = "打开串口"
    state_timeout = ping_timeout = None
    try:
        if not port:
            stage = "自动查找串口"
            port = detect_control_port()
            print(f"自动找到控制板串口 {port}。")
            stage = "打开串口"
        with DmMotorSerial(port) as link:
            stage = "查询七轴 0x30"
            try:
                states = link.query_joint_states()
            except TimeoutError as exc:
                state_timeout = exc
            stage = "Ping 0xF0"
            try:
                link.handshake()
            except TimeoutError as exc:
                ping_timeout = exc
            stage = "关闭串口"
    except ImportError:
        print("请在 t88 安装 ttt/dm_motor_serial/requirements.txt 中的 pySerial。", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        device = f"{port} " if port else ""
        print(f"{device}{stage}失败：{exc}", file=sys.stderr)
        return 1

    if ping_timeout:
        print(f"{port} Ping 0xF0：{ping_timeout}", file=sys.stderr)
    else:
        print(f"{port} 收到 PONG（0xF1）。")
    if state_timeout:
        print(f"{port} 查询七轴 0x30 失败：{state_timeout}。已释放串口。", file=sys.stderr)
        print(f"请核对串口连接到运行 dm-motor-h7 固件的 STM32 USART1（{BAUD_RATE}，8N1）。"
              "USB-to-CAN 直连电机时使用转接器自己的协议。", file=sys.stderr)
        return 1

    print(f"{port} 收到 {len(states)} 轴状态（0x81），已释放串口。")
    for index, state in enumerate(states, 1):
        label = {0: "失能", 1: "使能"}.get(state.state, f"状态 {state.state}")
        print(f"J{index} {label} | 实际角 {format_value(state.position_deg, '°')} | "
              f"速度 {format_value(state.velocity_rad_s, 'rad/s')} | "
              f"力矩 {format_value(state.torque_nm, 'N·m')} | MOS/线圈温度 {state.mos_temp}/{state.coil_temp} °C")
    return 0


if __name__ == "__main__":
    sys.exit(main())
