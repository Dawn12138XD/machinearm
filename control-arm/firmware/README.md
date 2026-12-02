# 达妙 MC02 STM32H723 固件

此目录基于 `ttt/dm-motor-h7` 固件，保留双 CAN、电机寄存器量程探测、MIT 柔顺控制、原板载 LCD 和 Flash 标定。Control Arm 通过独立的受保护指令读取反馈并提交逐关节和 PSO 的位置参考。[main.c:27](main.c#L27) · [Control Arm 实机操作](../README.md#实机连接标定与存零)

## 构建、刷写和只读核验

- 在本目录执行 `powershell -ExecutionPolicy Bypass -File .\flash.ps1 -BuildOnly`。需要 STM32Cube 的 CMake、Ninja 和 Arm GCC 工具包。输出为 `build/local-flash/dm_motor_h7.elf`、HEX 和 BIN，构建失败时脚本返回非零并报告缺失工具或编译错误。[flash.ps1:1](flash.ps1#L1) · [CMakeLists.txt:1](CMakeLists.txt#L1)
- 执行同一脚本加 `-ProbeOnly` 验证 SWD。多个探头时提供 `-StLinkSerial`。预先将目标板 `0x08000000` 起 1 MiB Flash 读到本机并复读比对。刷写使用同一脚本，默认连接方式为 `UR`，默认请求 400 kHz。可按探头能力指定 `-SwdFrequencyKHz 1000`。脚本核验目标器件 ID `0x483`、写入结果和复位；失败时查看 ST-Link、目标电源、SWDIO、SWCLK、GND、NRST 与错误输出。链接脚本为标定保留末尾 128 KiB，日常升级使用分段擦写。全片擦除会清掉 Flash 标定。[flash.ps1:15](flash.ps1#L15) · [STM32H723VGTX_FLASH.ld:9](STM32H723VGTX_FLASH.ld#L9)
- 复位后在 `control-arm/` 用 t88 执行 `python -m control_arm.backend.dm_motor_serial COM11 --calibration`，将 COM11 换成实际串口。成功时打印 PONG、七轴实际角、Flash 零偏和限位，然后释放端口。有 `0x84` 时还显示板卡身份与 CAN 年龄。原版 `0x81` 也可配合 `0x83` 回读驱动内置 `arm4` 的三维显示。CAN 离线或年龄过大时，检查电机供电、两路 CAN 与终端匹配。[__main__.py:21](../control_arm/backend/dm_motor_serial/__main__.py#L21) · [工作台映射](../README.md#达妙-h7-板卡-flash-标定)

## 串口协议

USART1 使用 921600 baud、8N1、无流控，PA9 为 TX、PA10 为 RX。外接 USB-UART 时 TX/RX 对接并共地。FDCAN1（PD0/PD1）负责 J2、J5–J7，FDCAN2（PB5/PB6）负责 J1、J3、J4。两条总线均使用 1 Mbps 和两端 120 Ω 终端匹配。达妙电机 ID 为 1–7，串口索引为 0–6。[Core/Src/usart.c:41](Core/Src/usart.c#L41) · [main.c:382](main.c#L382)

帧为 `AA 55 CMD LEN DATA XOR`，校验为 CMD、LEN 和 DATA 逐字节异或，数值为小端。状态记录 `<BfffBB` 依次为状态、实际电机角（°）、rad/s、N·m 和两路 °C。`0x82` 载荷为原命令和结果码，0 为板端受理，非零时工作台停止发送参考。[main.c:211](main.c#L211)

| 命令 | 数据与行为 |
| --- | --- |
| `30 → 81` | 七轴传统状态，板端每 50 ms 主动发送 `81`。状态 `0x0F` 表示 CAN 离线，原固件按 600 ms 判定。 |
| `18 → 82` | 达妙七轴软限位写入 Flash。J1–J7 依序各传一组交错的小端 `int16` 下限、上限，单位 0.1 电机°，共 28 字节。每组须位于 ±360° 内且跨度大于 5°。工作台在 ACK 后以 `19 03` 校验全部七组。 |
| `19 01 → 83 + 82` | 以板端当前七轴反馈记录自然下垂零偏，并执行 Flash 保存。 |
| `19 02 → 83 + 82` | 写入七个 `int8` 极性（±1）及七个 `float32` 零偏（电机°），保存到同一 Flash 配置。 |
| `19 03 → 83 + 82` | 只读达妙 Flash 标定，共 64 字节。包含标定标志、7 个有符号方向、7 个 float32 零偏（°）、7 个 int16 下限和 7 个 int16 上限（0.1°）。 |
| `32 → 84` | 四字节随机回显、7×15 字节原始 CAN 记录、7 个 uint16 年龄（ms）和四字节 UID 摘要，共 127 字节。65535 表示未知或超出表示范围。 |
| `2B → 82` | 受保护的单轴使能。检查 CAN 年龄、状态、温度及当前位置后调用达妙 MIT 使能。 |
| `2A → 82` | 轴掩码加七个 float32 电机角（°）。所有选中轴均通过使能、CAN、温度、Flash 软限位和 MIT 量程检查后，才一次更新各轴目标。 |
| `2C → 82` | 收回受管理的参考。新鲜 CAN 时保持实测位置，反馈过期时保持当前板端参考。 |
| `2D → 82` | 受保护的电机存零，需要该轴失能、静止并有新鲜 CAN。ACK 表示板卡转发，存零结果由角度回读核验。 |
| `01–04 / 10–21 / 31` | 原达妙命令保留，包括 `16` 算法设置、`17` 同步运动和 `20` 电机存零。工作台通过 `02` 失能，通过 `2D` 调用带反馈保护的同一电机存零路径。 |
| `F0 → F1` | Ping/Pong。 |

Flash 处理沿用达妙固件。工作台对三项写入均要求匹配身份、七轴失能和近时 CAN 反馈，等待 ACK 后发独立查询并核对配置。ACK 非零或回读不一致时显示故障，复位板卡后读回配置可核验实际持久化。下垂零偏、极性和软限位保存在末尾保留的 Flash 扇区。[main.c:770](main.c#L770) · [main.c:790](main.c#L790) · [User/arm_kin_dyn.c:101](User/arm_kin_dyn.c#L101) · [工作台 Flash 标定](../README.md#达妙-h7-板卡-flash-标定)

控制循环为 2 ms。受保护位置参考每轴租约 300 ms，最近 CAN 帧超过 150 ms 或电机状态异常时收回参考。板端位置表示按实际读取的 PMAX，读取值非法时回退至 ±12.5 rad。基础局部参考速度、加速度分别为 2.8 rad/s、9.5 rad/s²，默认 MIT 基础刚度 5.5、阻尼 0.45，沿用达妙控制算法。主机将板端软限位换算到关节坐标，应用标定行程、制动余量和 MJCF 限位。板载保存的零偏是下垂参考，电机存零修改电机自身角度基准，MJCF 零位由模型定义。[main.c:46](main.c#L46) · [main.c:341](main.c#L341) · [main.c:1050](main.c#L1050) · [User/arm_kin_dyn.c:72](User/arm_kin_dyn.c#L72)
