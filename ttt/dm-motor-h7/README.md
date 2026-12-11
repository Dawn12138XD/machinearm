# 7-DOF 机械臂全关节实时柔顺控制系统 (OpenArm 2.0 规格)

本工程是专为 **达妙科技（Damiao）MC02 主控板（STM32H723VGT6 @ 480 MHz）** 与 **达妙一体化 QDD 关节电机** 深度定制的 7 自由度机械臂运控固件与 Web 上位机交互系统。

系统全面实现了类似 OpenArm 2.0 的全关节实时协作交互功能，支持 **双路独立受控电源（PC13/PC14）**、**双路 FDCAN 总线分流（FDCAN1/FDCAN2）**、**低延迟加速度受限轨迹平滑发生器** 以及 **纯正 MIT 模式柔顺阻抗控制**。配合基于现代浏览器 **Web Serial API** 开发的免驱轻量化网页控制面板，可在无需安装任何第三方环境的情况下，实现 7 关节毫米级平滑运控、姿态 3D 渲染与全状态实时遥测。

---

## 一、 系统架构与拓扑

```mermaid
graph TD
    PC["💻 上位机控制端 (Chrome / Edge 浏览器)"] -- "Web Serial API (921600 Baud)" --> USART1["⚡ 主控 USART1 (PA9/PA10)"]
    
    subgraph MC02["🎛️ MC02 主控板 (STM32H723VGT6 @ 480MHz)"]
        USART1 --> PARSER["二进制协议编解码器"]
        PARSER --> TRAJ["加速度受限轨迹平滑器 (2ms 循环)"]
        TRAJ --> IMPEDANCE["MIT 柔顺阻抗控制器 (Kp=3.0, Kd=0.35)"]
        
        POW1["供电通道 1 (PC14)"] --> XT30_1["XT30-1 VCCout1"]
        POW2["供电通道 2 (PC13)"] --> XT30_2["XT30-2 VCCout2"]
        
        IMPEDANCE -- "Motor 2, 5, 6, 7" --> FDCAN1["FDCAN1 (1M, PD0/PD1)<br>RAM Offset: 0"]
        IMPEDANCE -- "Motor 1, 3, 4" --> FDCAN2["FDCAN2 (1M, PB5/PB6)<br>RAM Offset: 1280"]
    end
    
    XT30_1 -.-> M2["J2 肩俯仰 (0x02)"]
    XT30_1 -.-> M5["J5 腕旋转 (0x05)"]
    XT30_1 -.-> M6["J6 腕俯仰 (0x06)"]
    XT30_1 -.-> M7["J7 腕侧摆 (0x07)"]
    FDCAN1 ==> M2 & M5 & M6 & M7
    
    XT30_2 -.-> M1["J1 肩旋转 (0x01)"]
    XT30_2 -.-> M3["J3 肩横摆 (0x03)"]
    XT30_2 -.-> M4["J4 肘关节 (0x04)"]
    FDCAN2 ==> M1 & M3 & M4
```

---

## 二、 硬件接线与关节分配

系统采用分段双总线与双电源供电设计，降低单路母线电流应力与单条 CAN 总线的通信负载。

| 关节编号 | 关节名称 | 电机 CAN ID | 通讯总线 | 主控引脚 (RX/TX) | 动力供电 | 控制引脚 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **J1** | 基座/肩旋转 | `0x01` | **CAN2 (FDCAN2)** | PB5 / PB6 | XT30-2 (VCCout2) | **PC13** |
| **J2** | 肩俯仰 | `0x02` | **CAN1 (FDCAN1)** | PD0 / PD1 | XT30-1 (VCCout1) | **PC14** |
| **J3** | 肩横摆 | `0x03` | **CAN2 (FDCAN2)** | PB5 / PB6 | XT30-2 (VCCout2) | **PC13** |
| **J4** | 肘关节 | `0x04` | **CAN2 (FDCAN2)** | PB5 / PB6 | XT30-2 (VCCout2) | **PC13** |
| **J5** | 腕旋转 | `0x05` | **CAN1 (FDCAN1)** | PD0 / PD1 | XT30-1 (VCCout1) | **PC14** |
| **J6** | 腕俯仰 | `0x06` | **CAN1 (FDCAN1)** | PD0 / PD1 | XT30-1 (VCCout1) | **PC14** |
| **J7** | 腕侧摆/末端 | `0x07` | **CAN1 (FDCAN1)** | PD0 / PD1 | XT30-1 (VCCout1) | **PC14** |

> [!IMPORTANT]
> 1. **双总线终端电阻**：CAN1 和 CAN2 两条独立总线的物理末端均需确保接有 $120\,\Omega$ 终端匹配电阻。
> 2. **Master ID 说明**：在达妙电机上位机配置中，Master ID 均设为 `0x00`（或与各电机 ID 一致）。MCU 侧采用全通掩码（Mask `0x000`）接收，通过反馈数据帧第 0 字节低 4 位（`rx_data[0] & 0x0F`）自动精准识别所属电机。

---

## 三、 核心算法与控制原理

### 1. 7-DOF 三维空间多体动力学重力补偿 (3D Spatial Gravity Compensation)
固件在 `User/arm_ctrl_alg.c` 中内置了与 SolidWorks 导出的 `arm4.urdf` 完全同构的 7 自由度空间运动学与质心动力学模型（包含全部 7 级连杆的真实质量 $m_k$、局部质心偏移 $\mathbf{c}_k$、RPY 变换与正位水平基座安装矩阵）：
$$\tau_{g,i}(\hat{\mathbf{q}}) = \sum_{k=i}^{6} \hat{\mathbf{a}}_i(\hat{\mathbf{q}}) \cdot \Big( \big(\mathbf{r}_{\text{com},k}(\hat{\mathbf{q}}) - \mathbf{p}_i(\hat{\mathbf{q}})\big) \times (-m_k \mathbf{g}) \Big)$$
- 在 2ms (500 Hz) 定时控制循环中，基于卡尔曼滤波后的无噪关节角 $\hat{\mathbf{q}}$ 实时解算重力前馈力矩并注入 MIT 指令的 `tor_ff` 通道（含使能 250ms 软启动斜坡与安全限幅），使机械臂运动到位后稳稳悬停，彻底消除重力下垂与回落。

### 2. 二阶运动学卡尔曼滤波与临界阻尼预平滑 (2-State Kinematic Kalman Filter)
针对 CAN 反馈帧中 16-bit 位置与 12-bit 速度的量化噪声，每个关节运行二阶运动学卡尔曼滤波器 $\mathbf{x}_i = [\hat{p}_i, \hat{v}_i]^T$ 融合位置与速度量测，并对上位机离散阶跃角度指令施加严格临界阻尼（$\zeta = 1.0$）二阶预滤波，消除指令阶跃抖动。

### 3. C1 连续抛物线无超调制动 + 到位临界阻尼防回弹 (Zero-Rebound Control)
- **消除轨迹超调回弹**：采用 $C^1$ 光滑拼接的线性-抛物线减速制动律 $v_{\text{des}}(e) = \text{sign}(e)\sqrt{2 a_{\text{dec}}(|e| - 0.5 e_{\text{lin}})}$（留有 18% 减速度裕量）替代传统比例限幅，数学上严格保证任意跨度阶跃指令均零超调刹停，并限制参考轨迹超前实际位置的最大偏差（防松手橡皮筋回弹）。
- **液压缓冲式防回弹阻尼**：根据各关节等效转动惯量匹配阻尼，并在接近目标区域（`< 13.8°`）及检测到反向回弹速度趋势时，在电机驱动器 20 kHz 本地环内平滑提升 `kd_eff` 至临界阻尼区间（$\zeta \ge 1.02$），彻底吸收到位动能，杜绝回弹摆动。

### 4. 目标位置与实际位置闭环反馈修正调节器 (Closed-Loop Position Trim)
在 MCU 侧构建低带宽抗扰外环修正器，计算平滑参考轨迹与卡尔曼实测位置的偏差 $e_{\text{fb}} = p_{\text{ref}} - \hat{p}$：
- 包含一阶低通比例微调 $\Delta p_P$ 与**速度门控抗饱和条件积分** $\Delta p_I$（高速段抑制积分累积防过冲，到位段全速消除摩擦与负载静差；一旦越过目标点立即执行 `0.82` 快速泄放防回弹），实现 `< 0.1°` 稳态定位精度。

### 5. STM32H7 10KB 共享 Message RAM 分区
STM32H7 的 FDCAN1 与 FDCAN2 共用一块 10 KB (2560 Words) 的 Message RAM。为防止双通道 FIFO 和 TxBuffer 发生内存重叠踩踏：
- **FDCAN1**：`MessageRAMOffset = 0`
- **FDCAN2**：`MessageRAMOffset = 1280` (0x500 Words)

---

## 四、 串口通信协议 (921600 Baud)

二进制帧格式：
`[0xAA] [0x55] [CMD] [LEN] [DATA 0 ... DATA N-1] [CHKSUM]`
- `CHKSUM = CMD ^ LEN ^ DATA[0] ^ ... ^ DATA[LEN-1]`

### 1. PC → MCU 控制指令集
| CMD 码 | 功能 | 载荷长度 (LEN) | 载荷数据定义 |
| :---: | :--- | :---: | :--- |
| `0x01` | 单关节使能 | 1 | `[joint_idx (0~6)]` |
| `0x02` | 单关节失能 | 1 | `[joint_idx (0~6)]` |
| `0x03` | 全部使能 | 0 | 无 |
| `0x04` | 全部失能 (急停) | 0 | 无 |
| `0x10` | MIT 单轴目标角度 | 5 | `[idx(1B)][target_deg(4B float LE)]` |
| `0x14` | 全关节批量目标角度 | 28 | `[deg_J1(4B)] ... [deg_J7(4B)]` |
| `0x15` | 设置刚度与阻尼 | 13 | `[idx(1B, 0xFF代表全关节)][kp(4B)][kd(4B)][max_vel(4B)]` |
| `0x16` | 设置防回弹/重力补偿/卡尔曼参数 | 17 | `[flags(1B)][grav_scale(4B)][fb_ki(4B)][kf_r_scale(4B)][anti_rebound(4B)]` |
| `0x20` | 保存当前位置为零点 | 1 | `[joint_idx (0~6)]` |
| `0x21` | 清除电机报警错误 | 1 | `[joint_idx (0~6)]` |
| `0x30` | 状态轮询请求 | 0 | 无 |
| `0xF0` | 心跳 Ping | 0 | 无 |

### 2. MCU → PC 反馈报文
- **`0x81` 全关节批量遥测反馈（50ms 自动周期上报）**：
  载荷长度 105 字节（7 × 15 字节）：
  每个关节包含：`[state(1B)][pos_deg(4B float)][vel_rads(4B float)][tor_nm(4B float)][Tmos(1B)][Tcoil(1B)]`
- **`0x82` 命令执行应答**：`[orig_cmd(1B)][result(1B: 0=成功, 1=失败)]`
- **`0xF1` 心跳 Pong**：响应 `0xF0` 心跳。

---

## 五、 Web 控制面板与 3D 仿真数字孪生

本工程提供了基于现代 Web 技术与 Three.js 开发的轻量化单页控制面板，通过 Web Serial API 直接操作串口，并集成了 **arm4 真实 3D 机械臂仿真数字孪生系统**。

### 1. 3D 仿真模型特性
- **真实 URDF 运动学链**：严格解析 `arm4.urdf` 运动学树（包含 7 个独立转动关节的 Origin RPY 姿态与轴向向量 Axis）；
- **全 STL 连杆模型流式渲染**：包含基座 `base_link` 及 7 级连杆 `joint1.STL` ~ `joint7.STL` 高精度三维 Mesh，采用工业金属质感 PBR 材质与各关节专属配色；
- **双姿态数字孪生**：
  - **实体机械臂（Actual Arm）**：根据电机回传的实际角度实时同步旋转；
  - **半透明幽灵机械臂（Target Ghost Arm）**：直观展示滑动条当前设定的期望姿态，偏差与跟踪状态一目了然；
- **全交互视口**：支持鼠标左键 360° 无死角旋转、右键平移、滚轮无级缩放、一键重置视角（🔄）以及沉浸式全屏视图切换（⛶）；
- **纯离线运行支持**：Three.js 核心库与 STLLoader 均本地离线内置于 `libs/`，无需联网即可毫秒级启动。

### 2. 启动方式
双击运行根目录下的脚本：
```cmd
run_panel.bat
```
脚本将自动启动纯 ASCII 轻量级本地多线程 HTTP 服务器并自动在默认浏览器中打开页面：
`http://localhost:8080/arm_control_panel.html`

> [!TIP]
> 推荐使用 **Google Chrome** 或 **Microsoft Edge** 浏览器（原生支持 Web Serial API）。

### 3. 界面操作流程
1. 点击右上角 **「连接串口」**，在弹出的系统对话框中选中 MC02 的虚拟串口设备，确认波特率为 `921600`。
2. 连接成功后，顶部通信指示灯亮绿，系统状态区实时显示通信帧率（约 20 Hz 上报频率）及在线电机数。
3. 点击 **「全部使能」**（或对单个关节单独点击使能），此时 MC02 会同时自动拉高 PC13 和 PC14 供电引脚，并向电机下发 MIT 使能帧，使能成功后状态标签变为绿色。
4. 拖动关节滑动条或在输入框中输入目标角度（-360° ~ +360°），3D 仿真模型和真实物理机械臂将即刻平滑、柔顺地同步转动。
5. 随时可点击右上角红色 **「紧急停止」** 按钮一键失能全部关节并切断动力输出。

---

## 六、 固件编译与烧录

### 1. 开发工具链
- **编译器**：Arm GNU Toolchain (`arm-none-eabi-gcc` 14+)
- **构建系统**：`CMake` (>= 3.21) + `Ninja`
- **烧录器**：`STM32CubeProgrammer CLI` (ST-Link V2/V3)

### 2. 命令行一键编译与烧录

在项目根目录下打开 PowerShell 执行：

```powershell
# 1. 导入工具链环境变量 (根据本地实际路径)
$env:Path = "C:\Users\FREE\AppData\Local\stm32cube\bundles\gnu-tools-for-stm32\14.3.1+st.2\bin;C:\Users\FREE\AppData\Local\stm32cube\bundles\cmake\4.4.0+st.1\bin;C:\Users\FREE\AppData\Local\stm32cube\bundles\ninja\1.13.2+st.1\bin;C:\Users\FREE\AppData\Local\stm32cube\bundles\programmer\2.23.0\bin;" + $env:Path

# 2. 生成工程与编译
ninja -C build

# 3. 通过 ST-Link 一键下载并复位运行
STM32_Programmer_CLI.exe -c port=SWD -d "build/dm_motor_h7.bin" 0x08000000 -v -rst
```

---

## 七、 工程目录结构索引

```
dm-motor-h7/
├── .vscode/                     # VS Code 任务、调试与 IntelliSense 配置
├── Core/                        # STM32 HAL 外设初始化与中断服务
│   ├── Inc/                     # fdcan.h, gpio.h, tim.h, usart.h, main.h
│   └── Src/                     # fdcan.c, gpio.c, tim.c, usart.c, stm32h7xx_it.c
├── Drivers/                     # ST 官方 CMSIS 与 STM32H7xx HAL 驱动库
├── User/                        # 达妙电机运控协议与 BSP 支持库
│   ├── bsp_fdcan.c / .h         # 双通道 FDCAN 过滤器、波特率与接收回调
│   ├── dm_motor_ctrl.c / .h     # 电机参数结构体与寄存器批量解析
│   ├── dm_motor_drv.c / .h      # MIT/POS/SPD 报文打包、双总线自动路由
│   └── delay.c / .h             # 微秒级硬件定时延时
├── archive/                     # 历史参考例程归档目录 (详见 archive/README.md)
├── arm_control_panel.html       # 7-DOF 机械臂 Web Serial 实时控制面板
├── CMakeLists.txt               # CMake 顶层构建脚本
├── CMakePresets.json            # CMake 预设配置
├── clock.c                      # 480MHz 系统主频与外设时钟配置
├── main.c                       # 主控制循环、串口协议机、轨迹平滑与柔顺阻抗控制
├── README.md                    # 项目工程完整架构与开发指南文档
├── run_panel.bat                # Web 控制面板一键启动批处理脚本
├── start_web.ps1                # 本地纯 ASCII 轻量化 HTTP 托管服务器
├── startup_stm32h723xx.c        # C 语言启动文件与完整中断向量表映射
├── STM32H723VGTX_FLASH.ld       # STM32H723VGT6 链接脚本 (1MB Flash / 320KB RAM)
└── toolchain-arm-none-eabi.cmake# 交叉编译工具链定义文件
```
