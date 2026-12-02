"""USART probe used by start.bat. Optional ACK checks use rejected requests."""

import argparse
from math import isfinite
import os
import re
from struct import pack
import sys

if __package__:
    from . import (BAUD_RATE, DISABLE_JOINT, ENABLE_JOINT, JOINT_COUNT, POSITION_JOINT,
                   PROBE_TIMEOUT, CommandRejectedError, DmMotorSerial, detect_control_port)
    from .h7 import ACK_WAIT, FeedbackReader, read_board_calibration
else:
    from __init__ import (BAUD_RATE, DISABLE_JOINT, ENABLE_JOINT, JOINT_COUNT, POSITION_JOINT,
                          PROBE_TIMEOUT, CommandRejectedError, DmMotorSerial, detect_control_port)
    from h7 import ACK_WAIT, FeedbackReader, read_board_calibration


def format_value(value: float, unit: str) -> str:
    return f"{value:+.2f} {unit}" if isfinite(value) else "无效"


def verify_command_rejections(link):
    """Confirm the original H7 parser's non-actuating branches and matching ACKs."""
    # main.c checks the index before touching an axis, and 0x02 checks len < 1.
    probes = ((ENABLE_JOINT, bytes([JOINT_COUNT])),
              (POSITION_JOINT, pack("<Bf", JOINT_COUNT, 0.)),
              (DISABLE_JOINT, b""))
    for command, payload in probes:
        link.discard_input()
        link.send(command, payload)
        try:
            link.wait_for_ack(command)
        except CommandRejectedError as exc:
            print(f"预期的 0x82 应答 · {exc}")
        else:
            raise ValueError(f"0x{command:02X} 接受了应被拒绝的参数，停止核验")
    if any(axis.state != 0 for axis in link.query_joint_states()):
        raise ValueError("核验结束时七轴未全部回报失能")
    print("使能、位置和失能的拒绝应答均通过核验，七轴前后均回报失能。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="检测 dm-motor-h7 USART1，读取七轴状态。")
    parser.add_argument("port", nargs="?", help="控制板串口，例如 COM3。省略时读取 ARM_COM_PORT 或自动查找。")
    parser.add_argument("--calibration", action="store_true", help="同时只读查询达妙 Flash 标定。")
    parser.add_argument("--verify-command-ack", action="store_true",
                        help="在七轴失能的原版 H7 上核验使能、位置和失能的拒绝应答。")
    args = parser.parse_args(argv)
    port = (args.port or os.environ.get("ARM_COM_PORT", "")).strip().upper()
    if port and not re.fullmatch(r"COM[1-9][0-9]*", port):
        print("请输入 Windows 串口名，例如 COM3。", file=sys.stderr)
        return 1

    stage = "打开串口"
    ping_timeout = None
    try:
        if not port:
            stage = "自动查找串口"
            port = detect_control_port()
            print(f"自动找到控制板串口 {port}。")
            stage = "打开串口"
        with DmMotorSerial(port) as link:
            stage = "Ping 0xF0"
            try:
                link.handshake(timeout=ACK_WAIT)
            except TimeoutError as exc:
                ping_timeout = exc
            stage = "查询七轴状态"
            sample = FeedbackReader(legacy_timeout=PROBE_TIMEOUT).read(link)
            if ping_timeout:
                try:
                    link.handshake()
                except TimeoutError as exc:
                    ping_timeout = exc
                else:
                    ping_timeout = None
            if args.verify_command_ack:
                stage = "核验原版 H7"
                if ping_timeout or sample is None or sample.ages is not None:
                    raise ValueError("需要收到原版 H7 的 0xF1 与 0x81")
                if any(axis.state != 0 for axis in sample.states):
                    raise ValueError("要求七轴均在线并处于失能状态")
            if args.calibration or args.verify_command_ack:
                stage = "查询 Flash 标定"
                calibration = read_board_calibration(link)
            if args.verify_command_ack:
                stage = "核验命令拒绝应答"
                verify_command_rejections(link)
            stage = "关闭串口"
    except ImportError:
        print("请在 t88 安装 control-arm/requirements.txt 中的 pySerial。", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        device = f"{port} " if port else ""
        print(f"{device}{stage}失败：{exc}", file=sys.stderr)
        return 1

    if ping_timeout:
        print(f"{port} Ping 0xF0：{ping_timeout}", file=sys.stderr)
    else:
        print(f"{port} 收到 PONG（0xF1）。")
    if sample is None:
        print(f"{port} 未收到 0x84 或 0x81 七轴状态。已释放串口。", file=sys.stderr)
        print(f"请核对串口连接到运行 dm-motor-h7 固件的 STM32 USART1（{BAUD_RATE}，8N1）。"
              "USB-to-CAN 直连电机时使用转接器自己的协议。", file=sys.stderr)
        return 1

    protocol = f"0x84，板卡 {sample.identity}" if sample.identity else "0x81，原版 H7"
    print(f"{port} 收到 {len(sample.states)} 轴状态（{protocol}），已释放串口。")
    for index, state in enumerate(sample.states, 1):
        label = {0: "失能", 1: "使能", 15: "CAN 离线"}.get(state.state, f"状态 {state.state}")
        age = f" | CAN 年龄 {sample.ages[index-1]*1000:.0f} ms" if sample.ages is not None else ""
        print(f"J{index} {label} | 实际角 {format_value(state.position_deg, '°')} | "
              f"速度 {format_value(state.velocity_rad_s, 'rad/s')} | "
              f"力矩 {format_value(state.torque_nm, 'N·m')} | MOS/线圈温度 {state.mos_temp}/{state.coil_temp} °C"
              f"{age}")
    if args.calibration or args.verify_command_ack:
        print("Flash 下垂标定已保存。" if calibration.calibrated else "Flash 未标定，显示板端默认值。")
        side = ("未设", "右臂", "左臂", "保留")[calibration.arm_side]
        print(f"Flash 臂侧标志 · {side}")
        for index, (direction, zero, low, high) in enumerate(zip(
                calibration.direction, calibration.zero_deg, calibration.min_deg, calibration.max_deg, strict=True), 1):
            print(f"J{index} 方向 {direction:+d} | 零偏 {zero:+.3f} ° | 电机软限位 [{low:+.1f}, {high:+.1f}] °")
    return 0


if __name__ == "__main__":
    sys.exit(main())
