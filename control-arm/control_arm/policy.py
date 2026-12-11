"""Verified checkpoint -> actor-only inference using the shared model contract."""
from dataclasses import dataclass
import io
from pathlib import Path
from zipfile import is_zipfile

import numpy as np

from .backend.arm4_models import ARM4_DIR, VARIANTS
from .records import Archive, digest
from .rl_contract import DELTA, OBSERVATION, PERIOD, POLICY_ACCEL, POLICY_SPEED, QVEL_SCALE

ROOT = ARM4_DIR.parent / "policies"
SAC_LEGACY = {
    "158743ca51224fa874a8b4338f5b7874705320e83ac76e2b76df9ecf73dd4131",
}


def read_checkpoint(path):
    import torch
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 100_000_000 or not is_zipfile(path):
        raise ValueError("请选择小于 100 MB 的 PyTorch ZIP 格式检查点")
    return torch.load(path, weights_only=True, map_location="cpu")


def contract(scene, group, algorithm, pose_mode=False, delta=DELTA,
             qvel=QVEL_SCALE, constrained=True):
    if (scene.name not in VARIANTS or group != "arm" or algorithm not in ("PPO", "SAC")
            or (algorithm == "SAC" and scene.name != "arm4")):
        raise ValueError("现有策略契约限单臂 arm4 变体；SAC 训练匹配 arm4 原版")
    tcp = "body:joint7"
    if algorithm == "PPO" and scene.frame_exists("site:gripper_reference"):
        tcp = "site:gripper_reference"
    joints = [j.key for j in scene.axes[group] if j.motor is not None]
    if joints != [f"joint{i}" for i in range(1, 8)]:
        raise ValueError("策略需要按训练顺序排列的七个关节")
    fields = list(OBSERVATION)
    if pose_mode:
        fields[-1:-1] = ["joint7_quaternion_world_wxyz", "quaternion_geodesic_error_rad"]
    return dict(model=scene.model_ref, arm4_variant=scene.name, algorithm=algorithm,
                joints=joints, tcp=tcp, tcp_semantics="legacy-v1", observables=fields,
                pose_mode=bool(pose_mode), inputs=36 if pose_mode else 31, outputs=7,
                velocity_scale_rad_s=float(qvel), residual_rad=float(delta), period_s=PERIOD,
                action="actual_plus_clipped_normalized_residual",
                normalization="training-model-joint-range; velocity divided by velocity_scale_rad_s",
                limiter={"speed_rad_s": POLICY_SPEED, "accel_rad_s2": POLICY_ACCEL,
                         "braking": "discrete-distance-v1"} if constrained else "legacy",
                architecture="ppo_256_256_128_ln_tanh" if algorithm == "PPO" else "sac_256_256_relu",
                format="torch-weights-only")


@dataclass(frozen=True)
class Policy:
    algorithm: str
    tcp: str
    orientation_body: int
    pose_mode: bool
    delta: float
    velocity_scale: float
    lower: np.ndarray
    upper: np.ndarray
    actor: object
    reference: str | None = None

    def predict(self, observation):
        import torch
        with torch.inference_mode():
            values = self.actor(torch.from_numpy(observation)).reshape(-1).numpy()
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Actor 动作无效")
        return values


def _actor(algorithm, inputs, state):
    import torch
    from torch import nn
    if algorithm == "PPO":
        from .backend.ppo.ppo_agent import actor_network
        actor = actor_network(inputs, 7)
        weights = {key.removeprefix("actor."): value for key, value in state["model_state"].items()
                   if key.startswith("actor.")}
        actor.load_state_dict(weights)
        return nn.Sequential(actor, nn.Tanh()).eval()
    from .backend.sac.sac_agent import Actor
    actor = Actor(inputs, 7)
    actor.load_state_dict(state["actor"])
    actor.eval()

    def deterministic(x):
        mean, _ = actor(x)
        return torch.tanh(mean)
    return deterministic


def create_package(scene, algorithm, path, archive=None, *, evaluation=None):
    archive = archive or Archive()
    import torch
    path = Path(path)
    state = read_checkpoint(path)
    fields = state.get("extra_info", {}).get("deployment_contract")
    if not fields or fields != contract(scene, "arm", algorithm, fields.get("pose_mode", False),
                                         fields.get("residual_rad", DELTA)):
        raise ValueError("检查点缺少或不匹配本平台训练契约")
    _actor(algorithm, fields["inputs"], state)
    if algorithm == "PPO":
        weights = {"model_state": {key: value for key, value in state["model_state"].items()
                                   if key.startswith("actor.")}}
    else:
        weights = {"actor": state["actor"]}
    payload = io.BytesIO()
    torch.save(weights, payload)
    return archive.save("policies", f"{algorithm.lower()}-{scene.name}",
                        {"contract": fields, "evaluation": evaluation}, {"actor.pt": payload.getvalue()})


def load_policy(scene, group, algorithm, path, *, archive=None, legacy=False):
    import torch
    archive = archive or Archive()
    torch.set_num_threads(1)
    if legacy:
        path = Path(path) if path else ROOT / algorithm.lower() / "best_model.pt"
        state = read_checkpoint(path)
        meta = state.get("extra_info", {})
        if algorithm == "PPO":
            if meta.get("arm4_variant") != scene.name or type(meta.get("pose_mode")) is not bool:
                raise ValueError("旧 PPO 检查点的 arm4 版本或任务类型缺失/不匹配")
        elif algorithm != "SAC" or digest(path.read_bytes()) not in SAC_LEGACY or scene.name != "arm4":
            raise ValueError("旧 SAC 只能加载已核验的 arm4 权重")
        fields = contract(scene, group, algorithm, meta.get("pose_mode", False),
                          meta.get("delta_q_max", DELTA), constrained=False)
    else:
        manifest, directory = archive.load("policies", path)
        fields = manifest["contract"]
        expected = contract(scene, group, algorithm, fields["pose_mode"], fields["residual_rad"])
        if fields != expected:
            raise ValueError("策略文件、模型、TCP、关节顺序、归一化或约束契约不兼容")
        state = read_checkpoint(archive.asset(directory, "actor.pt"))
    if not np.isfinite(fields["residual_rad"]) or not 0 < fields["residual_rad"] <= .1:
        raise ValueError("策略动作增量参数超出合法范围")
    axes = [j for j in scene.axes[group] if j.motor is not None]
    bounds = scene.model.jnt_range[[j.id for j in axes]]
    actor = _actor(algorithm, fields["inputs"], state)
    policy = Policy(algorithm, fields["tcp"], scene.model.body("joint7").id, fields["pose_mode"],
                    fields["residual_rad"], fields["velocity_scale_rad_s"],
                    bounds[:, 0].copy(), bounds[:, 1].copy(), actor, None if legacy else path)
    policy.predict(np.zeros(fields["inputs"], dtype=np.float32))
    return policy
