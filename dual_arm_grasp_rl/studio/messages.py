"""双臂抓取 Studio 预览插件共享消息定义。"""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class GraspSceneConfig(messages.Snapshot):
    """UI -> Sim：课程阶段、随机种子、左右支撑台高度、夹爪开合与策略推理开关。"""

    stage: int = 2
    seed: int = 0
    left_z: float = 0.42
    right_z: float = 0.46
    grip_close: bool = False
    run_policy: bool = False


@dataclasses.dataclass(frozen=True)
class ReloadPolicyEvent(messages.Event):
    """UI -> Sim：重新从磁盘加载最新训练权重。"""


@dataclasses.dataclass(frozen=True)
class ResetSceneEvent(messages.Event):
    """UI -> Sim：按当前参数重置双臂姿态与目标方块。"""


@dataclasses.dataclass(frozen=True)
class GraspTelemetry(messages.Snapshot):
    """Sim -> UI：双臂末端距目标距离、抬升高度与策略加载状态遥测。"""

    sim_time: float = 0.0
    left_dist: float = 0.0
    right_dist: float = 0.0
    left_lift: float = 0.0
    right_lift: float = 0.0
    policy_loaded: str = "未加载"
