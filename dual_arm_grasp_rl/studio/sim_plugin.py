"""双臂任意点位抓取 Studio 仿真端插件（支持热重载与纯 NumPy 策略推理）。"""

from __future__ import annotations

import pathlib
import sys
from typing import Dict

import messages as user_messages
import mujoco
from mujoco.studio import messages, plugin
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dual_arm_grasp_rl.dual_arm_env import CURRICULUM_STAGES, MAX_DELTA_Q, PREGRASP_Z_OFFSET
from dual_arm_grasp_rl.scene_builder import (
    ARM_JOINT_NAMES,
    CUBE_HALF_SIZE,
    GRIPPER_JOINT_NAME,
    GRIPPER_OPEN_Q,
    HOME_Q,
    PEDESTAL_HALF_Z,
    SIDES,
    build_dual_arm_grasp_spec,
)

CKPT_DIR = REPO_ROOT / "dual_arm_grasp_rl" / "checkpoints"


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


class NumpyActor:
    """无 PyTorch 依赖的 4 层 MLP Actor 推理器（支持双臂独立权重与旧版共享权重）。"""

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = weights
        self.dual = "left_l0_w" in weights and "right_l0_w" in weights

    def _forward_one(self, obs: np.ndarray, prefix: str = "") -> np.ndarray:
        x = obs @ self.w[f"{prefix}l0_w"].T + self.w[f"{prefix}l0_b"]
        x = np.tanh(_layernorm(x, self.w[f"{prefix}l1_w"], self.w[f"{prefix}l1_b"]))
        x = x @ self.w[f"{prefix}l3_w"].T + self.w[f"{prefix}l3_b"]
        x = np.tanh(_layernorm(x, self.w[f"{prefix}l4_w"], self.w[f"{prefix}l4_b"]))
        x = x @ self.w[f"{prefix}l6_w"].T + self.w[f"{prefix}l6_b"]
        x = np.tanh(_layernorm(x, self.w[f"{prefix}l7_w"], self.w[f"{prefix}l7_b"]))
        return np.tanh(x @ self.w[f"{prefix}l9_w"].T + self.w[f"{prefix}l9_b"])

    def __call__(self, obs_pair: np.ndarray) -> np.ndarray:
        if not self.dual:
            return self._forward_one(obs_pair, "")
        act_l = self._forward_one(obs_pair[0:1], "left_")
        act_r = self._forward_one(obs_pair[1:2], "right_")
        return np.concatenate([act_l, act_r], axis=0)


class SimPlugin(plugin.SimPlugin):
    """构建双臂抓取 MjSpec 场景并支持实时策略推理。"""

    stage: int = 2
    seed: int = 0
    left_z: float = 0.42
    right_z: float = 0.46
    grip_close: bool = False
    run_policy: bool = False
    reset_requested: bool = True

    spec: mujoco.MjSpec | None = None
    actor: NumpyActor | None = None
    reach_actor: NumpyActor | None = None
    grasp_actor: NumpyActor | None = None
    _in_grasp: Dict[str, bool] | None = None
    policy_label: str = "未找到权重(请先训练)"
    _step_counter: int = 0
    _prev_action: Dict[str, np.ndarray] | None = None

    def _load_actor(self) -> None:
        self.reach_actor = None
        self.grasp_actor = None
        self.actor = None
        for r_name, g_name in (
            ("best_reach_model_actor.npz", "best_grasp_model_actor.npz"),
            ("reach_model_actor.npz", "grasp_model_actor.npz"),
        ):
            rp, gp = CKPT_DIR / r_name, CKPT_DIR / g_name
            if rp.exists() and gp.exists():
                rdata = np.load(rp)
                gdata = np.load(gp)
                self.reach_actor = NumpyActor({k: rdata[k] for k in rdata.files})
                self.grasp_actor = NumpyActor({k: gdata[k] for k in gdata.files})
                self.policy_label = f"2-Stage({r_name}+{g_name})"
                return

        for name in ("best_model_actor.npz", "latest_model_actor.npz"):
            p = CKPT_DIR / name
            if p.exists():
                data = np.load(p)
                self.actor = NumpyActor({k: data[k] for k in data.files})
                self.policy_label = name
                return
        self.policy_label = "未找到权重(请先训练)"

    def _apply_reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        mujoco.mj_resetData(model, data)
        rng = np.random.default_rng(self.seed)
        cfg = CURRICULUM_STAGES[int(np.clip(self.stage, 0, 2))]
        self._step_counter = 0
        self._in_grasp = {"left": False, "right": False}
        self._prev_action = {
            "left": np.zeros(8, dtype=np.float32),
            "right": np.zeros(8, dtype=np.float32),
        }

        z_map = {"left": self.left_z, "right": self.right_z}
        for side in SIDES:
            q_idx = [model.joint(f"{side}_{j}").qposadr[0] for j in ARM_JOINT_NAMES]
            a_idx = [model.actuator(f"{side}_{j}_pos").id for j in ARM_JOINT_NAMES]
            data.qpos[q_idx] = HOME_Q[side]
            data.ctrl[a_idx] = HOME_Q[side]

            gjid = model.joint(f"{side}_{GRIPPER_JOINT_NAME}").id
            gq_adr = model.jnt_qposadr[gjid]
            ga_id = model.actuator(f"{side}_{GRIPPER_JOINT_NAME}_pos").id
            g_cmd = 0.22 if (self.grip_close and not self.run_policy) else GRIPPER_OPEN_Q
            data.qpos[gq_adr] = g_cmd
            data.ctrl[ga_id] = g_cmd

            x = float(rng.uniform(*cfg.x_range))
            y_abs = float(rng.uniform(*cfg.y_abs_range))
            y = y_abs if side == "left" else -y_abs
            z_surf = float(z_map[side])
            yaw = float(rng.uniform(*cfg.yaw_range))

            ped_id = model.body_mocapid[model.body(f"{side}_pedestal").id]
            data.mocap_pos[ped_id] = [x, y, z_surf - PEDESTAL_HALF_Z]
            data.mocap_quat[ped_id] = [1.0, 0.0, 0.0, 0.0]

            ojid = model.joint(f"{side}_object_free").id
            qadr = model.jnt_qposadr[ojid]
            data.qpos[qadr : qadr + 3] = [x, y, z_surf + CUBE_HALF_SIZE + 0.001]
            data.qpos[qadr + 3 : qadr + 7] = [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]

        mujoco.mj_forward(model, data)

    def _build_side_obs(self, model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
        y_sign = 1.0 if side == "left" else -1.0
        side_id = 1.0 if side == "left" else -1.0
        z_surf = self.left_z if side == "left" else self.right_z

        q_idx = [model.joint(f"{side}_{j}").qposadr[0] for j in ARM_JOINT_NAMES]
        v_idx = [model.joint(f"{side}_{j}").dofadr[0] for j in ARM_JOINT_NAMES]
        jids = [model.joint(f"{side}_{j}").id for j in ARM_JOINT_NAMES]
        qmin = model.jnt_range[jids, 0]
        qmax = model.jnt_range[jids, 1]

        q_norm = 2.0 * (data.qpos[q_idx] - qmin) / (qmax - qmin) - 1.0
        dq_norm = np.clip(data.qvel[v_idx] / 3.0, -1.0, 1.0)

        gjid = model.joint(f"{side}_{GRIPPER_JOINT_NAME}").id
        gmin, gmax = model.jnt_range[gjid]
        gq = float(data.qpos[model.jnt_qposadr[gjid]])
        grip_norm = 2.0 * (gq - gmin) / (gmax - gmin) - 1.0

        mount_pos = data.site(f"{side}_mount_reference").xpos
        tip_pos = data.site(f"{side}_gripper_tip").xpos
        obj_pos = data.body(f"{side}_object").xpos

        tcp_local = (tip_pos - mount_pos).copy()
        tcp_local[1] *= y_sign
        obj_local = (obj_pos - mount_pos).copy()
        obj_local[1] *= y_sign
        rel_pos = (obj_pos - tip_pos).copy()
        rel_pos[1] *= y_sign

        dist = float(np.linalg.norm(obj_pos - tip_pos))
        z_above = float(obj_pos[2] - (z_surf + CUBE_HALF_SIZE))

        og = model.geom(f"{side}_object_geom").id
        pf = model.geom(f"{side}_pad_fixed").id
        pm = model.geom(f"{side}_pad_moving").id
        f_hit, m_hit = False, False
        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 != og and g2 != og:
                continue
            other = g2 if g1 == og else g1
            f_hit = f_hit or (other == pf)
            m_hit = m_hit or (other == pm)

        prev_act = self._prev_action[side] if self._prev_action else np.zeros(8, dtype=np.float32)
        return np.concatenate(
            [
                np.array([side_id], dtype=np.float32),
                q_norm.astype(np.float32),
                dq_norm.astype(np.float32),
                np.array([grip_norm], dtype=np.float32),
                tcp_local.astype(np.float32),
                obj_local.astype(np.float32),
                rel_pos.astype(np.float32),
                np.array([dist, z_above], dtype=np.float32),
                np.array([1.0 if f_hit else 0.0, 1.0 if m_hit else 0.0], dtype=np.float32),
                prev_act,
            ]
        )

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self._load_actor()
        self.spec = build_dual_arm_grasp_spec()
        self.handle.set_model(
            self.spec,
            watch=[str(REPO_ROOT / "dual_arm_grasp_rl" / "scene_builder.py")],
        )
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        if self.reset_requested:
            self.reset_requested = False
            self._apply_reset(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self._load_actor()
            self.handle.reload()

    @messages.handler
    def on_config(self, snapshot: user_messages.GraspSceneConfig) -> None:
        need_reload = (
            self.stage != snapshot.stage
            or self.seed != snapshot.seed
            or self.left_z != snapshot.left_z
            or self.right_z != snapshot.right_z
            or self.grip_close != snapshot.grip_close
        )
        self.stage = snapshot.stage
        self.seed = snapshot.seed
        self.left_z = snapshot.left_z
        self.right_z = snapshot.right_z
        self.grip_close = snapshot.grip_close
        self.run_policy = snapshot.run_policy
        if self.run_policy and self.actor is None and (self.reach_actor is None or self.grasp_actor is None):
            self._load_actor()
        if need_reload:
            self.reset_requested = True
            self.handle.reload()

    @messages.handler
    def on_reload_policy(self, event: user_messages.ReloadPolicyEvent) -> None:
        del event
        self._load_actor()

    @messages.handler
    def on_reset_event(self, event: user_messages.ResetSceneEvent) -> None:
        del event
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        model, data = event.model, event.data
        self._step_counter += 1
        has_two_stage = self.reach_actor is not None and self.grasp_actor is not None
        if self.run_policy and (has_two_stage or self.actor is not None) and (self._step_counter % 10 == 0):
            if self._prev_action is None:
                self._prev_action = {"left": np.zeros(8, dtype=np.float32), "right": np.zeros(8, dtype=np.float32)}
            if self._in_grasp is None:
                self._in_grasp = {"left": False, "right": False}
            obs_pair = np.stack([self._build_side_obs(model, data, s) for s in SIDES], axis=0)
            raw_acts = None
            if has_two_stage:
                r_acts = np.clip(self.reach_actor(obs_pair), -1.0, 1.0)
                g_acts = np.clip(self.grasp_actor(obs_pair), -1.0, 1.0)
                acts = np.zeros_like(r_acts)
                grip_overrides = [None, None]
                for idx_s, side in enumerate(SIDES):
                    tip = data.site(f"{side}_gripper_tip").xpos
                    obj = data.body(f"{side}_object").xpos
                    pre_dist = float(np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip))
                    dist = float(np.linalg.norm(obj - tip))
                    align = max(0.0, float(-data.body(f"{side}_joint7").xmat.reshape(3, 3)[2, 0]))
                    if not self._in_grasp[side] and pre_dist < 0.024 and align > 0.90:
                        self._in_grasp[side] = True
                    elif self._in_grasp[side] and dist > 0.080:
                        self._in_grasp[side] = False
                    if self._in_grasp[side]:
                        pf = data.geom(f"{side}_pad_fixed").xpos
                        pm = data.geom(f"{side}_pad_moving").xpos
                        pad_mid = 0.5 * (pf + pm)
                        pre_pd = float(np.linalg.norm(obj - pad_mid))
                        pre_dz = float(pad_mid[2] - obj[2])
                        acts[idx_s] = g_acts[idx_s]
                        if not (pre_pd < 0.026 and abs(pre_dz) < 0.024):
                            grip_overrides[idx_s] = -1.0
                    else:
                        acts[idx_s] = r_acts[idx_s]
                        grip_overrides[idx_s] = -0.840339  # 对应 GRIPPER_OPEN_Q (-0.22 rad)
            else:
                acts = np.clip(self.actor(obs_pair), -1.0, 1.0)
                grip_overrides = [None, None]
            for idx_s, side in enumerate(SIDES):
                act = acts[idx_s]
                self._prev_action[side] = act.astype(np.float32)
                q_idx = [model.joint(f"{side}_{j}").qposadr[0] for j in ARM_JOINT_NAMES]
                jids = [model.joint(f"{side}_{j}").id for j in ARM_JOINT_NAMES]
                a_idx = [model.actuator(f"{side}_{j}_pos").id for j in ARM_JOINT_NAMES]
                q_cmd = np.clip(data.qpos[q_idx] + MAX_DELTA_Q * act[:7], model.jnt_range[jids, 0], model.jnt_range[jids, 1])
                data.ctrl[a_idx] = q_cmd

                gjid = model.joint(f"{side}_{GRIPPER_JOINT_NAME}").id
                gmin, gmax = model.jnt_range[gjid]
                ga_id = model.actuator(f"{side}_{GRIPPER_JOINT_NAME}_pos").id
                grip_act_val = float(act[7]) if grip_overrides[idx_s] is None else grip_overrides[idx_s]
                data.ctrl[ga_id] = gmin + 0.5 * (grip_act_val + 1.0) * (gmax - gmin)

        l_tip = data.site("left_gripper_tip").xpos
        r_tip = data.site("right_gripper_tip").xpos
        l_obj = data.body("left_object").xpos
        r_obj = data.body("right_object").xpos
        l_dist = float(np.linalg.norm(l_obj - l_tip))
        r_dist = float(np.linalg.norm(r_obj - r_tip))
        l_lift = max(0.0, float(l_obj[2]) - (self.left_z + CUBE_HALF_SIZE))
        r_lift = max(0.0, float(r_obj[2]) - (self.right_z + CUBE_HALF_SIZE))
        self.handle.send_to_viewer(
            user_messages.GraspTelemetry(
                sim_time=float(data.time),
                left_dist=l_dist,
                right_dist=r_dist,
                left_lift=l_lift,
                right_lift=r_lift,
                policy_loaded=self.policy_label,
            )
        )
