# MuJoCo 机械臂模型转换工具 (URDF to MJCF Converter)

专门用于将 SolidWorks SW2URDF 导出的机械臂模型转换并优化为 MuJoCo 原生 MJCF 格式的成熟转换工具。

---

## 解决的核心问题
1. **突破 20 万面限制**：
   SolidWorks 导出的 `joint2`、`joint3`、`joint5` 高达 26~32 万面，直接加载会导致 MuJoCo 报错崩溃。转换器自动采用快速二次误差降采样算法（Fast-Quadric decimation），将各连杆网格轻量化至约 2.5~3 万面，并自动输出为 `.obj` 格式。
2. **解决 ROS `package://` 路径解析失败**：
   自动解开并清洁 ROS 格式包前缀，重映射为标准相对路径。
3. **修复 SolidWorks 零限位死锁**：
   SW2URDF 默认导出的 `0 0` 范围会导致关节锁定无法转动，程序自动重置为标准连续转动限位 `[-π, +π]`。
4. **惯量张量自平衡（balanceinertia）**：
   自动启用惯量对角平衡，防止数值不稳定或弹飞。
5. **电机驱动与场景自动构建**：
   自动生成每个关节的驱动器（`<motor>` 或 `<position>`），并自动配备带阴影、地面棋盘格和天际光照的 `scene.xml`。

---

## 文件结构

```text
converter/
├── converter.py      # 核心转换处理脚本
├── view.py           # 交互仿真查看器
└── README.md         # 说明文档
```

---

## 快速使用

### 1. 运行转换
在已激活 `t88` 的终端中执行：
```powershell
& "D:\software\Anaconda\envs\t88\python.exe" converter/converter.py
```
或进入目录后执行：
```powershell
python converter.py
```

### 2. 交互式仿真预览
```powershell
& "D:\software\Anaconda\envs\t88\python.exe" converter/view.py
```
或进入目录后执行：
```powershell
python view.py
```

---

## 自定义转换参数

`converter.py` 支持丰富的命令行参数：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--urdf` | `..\arm4\urdf\arm4.urdf` | 输入 URDF 路径 |
| `--meshes` | `..\arm4\meshes` | 原始网格目录 |
| `--output` | `..\models\arm4` | 转换后 MJCF 输出目录 |
| `--target-faces` | `30000` | 单个网格的最大目标三角面数（0 表示不减面） |
| `--mesh-format` | `obj` | 输出网格格式（推荐 obj） |
| `--floating-base`| 关闭（默认固定底座） | 添加此参数将允许基座在空中浮动 |
| `--actuator` | `position` | 执行器控制模式：`motor`（力矩控制）或 `position`（位置伺服） |

示例：指定位置伺服控制与 20000 目标面数：
```powershell
python converter/converter.py --actuator position --target-faces 20000
```
