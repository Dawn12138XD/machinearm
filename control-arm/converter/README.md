# URDF 转换

主平台在「模型 → 导入 MJCF / URDF」调用转换器。URDF 的网格放在 URDF 目录或上一级目录的 `meshes` 内。程序保留原始 URDF，执行网格转换及 MuJoCo 接口校验，得到可预览和加载的 MJCF 版本。缺少依赖、找不到网格或 MuJoCo 编译失败时提示具体原因。导入单臂后在空间页选择已确认的 TCP 锚点。[../control_arm/model.py:178](../control_arm/model.py#L178)

从本目录也可运行 `python converter.py --urdf <URDF路径> --meshes <网格目录> --output <新输出目录>`。输出 `scene.xml`、机械臂 XML 和相对网格。转换参数默认每网格目标 30000 面、底座抬高 0.35 m、独立位置执行器。调整面数会影响渲染细节和生成时间。按设备确认轴方向、物理参数及执行器映射后再使用。[converter.py:304](converter.py#L304)
