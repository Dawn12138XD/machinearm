"""交互式双臂抓取 Web 演示程序（支持鼠标拖拽/滑块移动方块 + 点击开始抓取）。

职责：
    - 基于 Python 标准库 `http.server` + `mujoco.Renderer` 离屏渲染提供零外部依赖的本地 Web 控制台；
    - 支持在 3D 画面中直接点击/拖拽移动左、右小方块（连同支撑台同步移动），或通过滑块精确调节 (x, y, z, yaw)；
    - 点击“开始抓取”后，自动执行 `1A 物理有界 IK (Reach) -> 自动交接 -> RL 抓取策略 (Grasp)` 闭环演示；
    - 避免 Windows 远程桌面下原生 OpenGL 窗口黑屏或不可见的问题，浏览器打开即可交互操作。

用法：
    python -m dual_arm_grasp_rl.interactive_demo
    python -m dual_arm_grasp_rl.interactive_demo --port 8765 --stage 1
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Dict, Tuple
import webbrowser

import cv2
import mujoco as mj
import numpy as np

from .dual_arm_env import (
    CURRICULUM_STAGES,
    DualArmGraspEnv,
    PREGRASP_Z_OFFSET,
)
from .ppo_shared import SharedPPOAgent
from .scene_builder import (
    CUBE_HALF_SIZE,
    GRIPPER_OPEN_Q,
    HOME_Q,
    PEDESTAL_HALF_Z,
    SIDES,
)

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
RENDER_WIDTH = 960
RENDER_HEIGHT = 600

# 安全工作空间边界（覆盖全桌面实测可达范围）
SAFE_X_RANGE = (0.20, 0.43)
SAFE_Y_ABS_RANGE = (0.12, 0.42)
SAFE_Z_RANGE = (0.33, 0.52)


def _list_available_checkpoints() -> list[str]:
    """扫描 checkpoints 目录下的可用 Grasp 策略权重文件名。"""
    preferred = [
        "v4_best_all.pt",
        "v3_merged_best.pt",
        "handoff_merged_best.pt",
        "pbrs_merged_best.pt",
        "handoff_best_grasp_model.pt",
        "pbrs_clean_best_grasp_model.pt",
        "best_grasp_model.pt",
    ]
    existing = {p.name for p in CHECKPOINT_DIR.glob("*.pt")}
    ordered = [name for name in preferred if name in existing]
    for name in sorted(existing):
        if name not in ordered and ("grasp" in name or "merged" in name):
            ordered.append(name)
    return ordered


class DemoController:
    """线程安全的仿真状态、交互控制与推理循环控制器。

    Brief:
        封装 `DualArmGraspEnv`、离屏 `mujoco.Renderer`、相机参数以及 `SharedPPOAgent`，
        响应前端移动方块、开始抓取、重置机械臂、切换模型等指令并持续渲染 JPEG 帧。
    """

    def __init__(self, checkpoint_name: str, stage: int = 1) -> None:
        self.lock = threading.Lock()
        self.env = DualArmGraspEnv(
            stage=stage,
            phase="full",
            progress_reward=True,
        )
        self.renderer: mj.Renderer | None = None

        self.camera = mj.MjvCamera()
        self._set_camera_preset("default")

        self.stage = int(np.clip(stage, 0, 2))
        self.available_models = _list_available_checkpoints()
        if checkpoint_name not in self.available_models and self.available_models:
            checkpoint_name = self.available_models[0]
        self.model_name = checkpoint_name
        self.grasp_agent = self._load_agent(checkpoint_name)

        self.mode = "IDLE"  # IDLE | RUNNING | DONE
        self.in_grasp: Dict[str, bool] = {"left": False, "right": False}
        self.arm_state: Dict[str, str] = {"left": "reach", "right": "reach"}  # reach | grasp | retract | safe_hold
        self.side_phases: Dict[str, str] = {"left": "reach", "right": "reach"}
        self._jam_steps: Dict[str, int] = {"left": 0, "right": 0}
        self._prev_grasp_tip: Dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._retract_steps: Dict[str, int] = {"left": 0, "right": 0}
        self._retract_target_z: Dict[str, float] = {"left": 0.50, "right": 0.50}
        self._recovery_count: Dict[str, int] = {"left": 0, "right": 0}
        self.obs: Dict[str, np.ndarray] = {}
        self.last_info: Dict[str, Any] = {}
        self.cube_pose: Dict[str, Dict[str, float]] = {}

        self._latest_jpeg: bytes = b""
        self._last_cam_vectors: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._render_dirty: bool = True
        self._first_frame_ready = threading.Event()
        self._stop_event = threading.Event()

        self.randomize_scene(stage=self.stage)

        self._thread = threading.Thread(target=self._sim_loop, daemon=True)
        self._thread.start()
        self._first_frame_ready.wait(timeout=5.0)

    def _load_agent(self, checkpoint_name: str) -> SharedPPOAgent:
        ckpt_path = CHECKPOINT_DIR / checkpoint_name
        agent = SharedPPOAgent(obs_dim=self.env.obs_dim, action_dim=self.env.action_dim, device="cpu")
        agent.load(str(ckpt_path))
        for net in agent.networks.values():
            net.eval()
        return agent

    def _set_camera_preset(self, preset: str) -> None:
        mj.mjv_defaultCamera(self.camera)
        if preset == "top":
            self.camera.lookat[:] = [0.33, 0.0, 0.42]
            self.camera.distance = 1.10
            self.camera.azimuth = 180.0
            self.camera.elevation = -88.0
        elif preset == "left":
            self.camera.lookat[:] = [0.33, 0.20, 0.46]
            self.camera.distance = 0.85
            self.camera.azimuth = 125.0
            self.camera.elevation = -26.0
        elif preset == "right":
            self.camera.lookat[:] = [0.33, -0.20, 0.46]
            self.camera.distance = 0.85
            self.camera.azimuth = 235.0
            self.camera.elevation = -26.0
        else:
            self.camera.lookat[:] = [0.33, 0.0, 0.48]
            self.camera.distance = 1.25
            self.camera.azimuth = 180.0
            self.camera.elevation = -32.0

    def _sync_cube_pose_from_env(self) -> None:
        for side in SIDES:
            qadr = self.env._obj_qpos_adr[side]
            pos = self.env.data.qpos[qadr : qadr + 3]
            quat = self.env.data.qpos[qadr + 3 : qadr + 7]
            yaw = float(2.0 * np.arctan2(quat[3], quat[0]))
            self.cube_pose[side] = {
                "x": round(float(pos[0]), 4),
                "y": round(float(pos[1]), 4),
                "z": round(float(self.env._surface_z[side]), 4),
                "yaw": round(yaw, 4),
            }

    def _apply_cube_pose_locked(self, side: str, x: float, y: float, z_surf: float, yaw: float) -> None:
        """在仿真空闲时把指定侧支撑台与方块移动到目标位姿并刷新物理前置量。"""
        x = float(np.clip(x, *SAFE_X_RANGE))
        if side == "left":
            y = float(np.clip(y, SAFE_Y_ABS_RANGE[0], SAFE_Y_ABS_RANGE[1]))
        else:
            y = float(np.clip(y, -SAFE_Y_ABS_RANGE[1], -SAFE_Y_ABS_RANGE[0]))
        z_surf = float(np.clip(z_surf, *SAFE_Z_RANGE))
        yaw = float(np.clip(yaw, -np.pi, np.pi))

        self.env._surface_z[side] = z_surf
        mid = self.env._ped_mocap_id[side]
        self.env.data.mocap_pos[mid] = [x, y, z_surf - PEDESTAL_HALF_Z]
        self.env.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        qadr = self.env._obj_qpos_adr[side]
        self.env.data.qpos[qadr : qadr + 3] = [x, y, z_surf + CUBE_HALF_SIZE + 0.001]
        self.env.data.qpos[qadr + 3 : qadr + 7] = [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]
        dadr = self.env._obj_dof_adr[side]
        self.env.data.qvel[dadr : dadr + 6] = 0.0

        mj.mj_forward(self.env.model, self.env.data)
        self.cube_pose[side] = {
            "x": round(x, 4),
            "y": round(y, 4),
            "z": round(z_surf, 4),
            "yaw": round(yaw, 4),
        }

    def _reset_arms_keep_cubes_locked(self) -> None:
        """保留用户当前摆放的方块位置，仅将双臂复位到 HOME_Q 并清空抓取状态。"""
        saved = {side: dict(self.cube_pose[side]) for side in SIDES}
        mj.mj_resetData(self.env.model, self.env.data)
        self.env.step_count = 0
        for side in SIDES:
            q_init = np.clip(HOME_Q[side], self.env._arm_qmin[side], self.env._arm_qmax[side])
            self.env.data.qpos[self.env._arm_qpos_idx[side]] = q_init
            self.env.data.ctrl[self.env._arm_act_idx[side]] = q_init
            self.env.data.qpos[self.env._grip_qpos_idx[side]] = GRIPPER_OPEN_Q
            self.env.data.ctrl[self.env._grip_act_idx[side]] = GRIPPER_OPEN_Q
            self.env._prev_action[side].fill(0.0)
            self.env._prev_lift[side] = 0.0
            self.env._pinched_once[side] = False
            self.env._success_flags[side] = False
            self.env._dropped_flags[side] = False
            p = saved[side]
            self._apply_cube_pose_locked(side, p["x"], p["y"], p["z"], p["yaw"])

        for _ in range(10):
            mj.mj_step(self.env.model, self.env.data)
        self._refresh_env_baselines_locked()

    def _refresh_env_baselines_locked(self) -> None:
        contacts = self.env._inspect_pad_contacts()
        for side in SIDES:
            tip = self.env.data.site_xpos[self.env._tip_site_id[side]]
            obj = self.env.data.xpos[self.env._obj_body_id[side]]
            dist = float(np.linalg.norm(obj - tip))
            self.env._prev_dist[side] = dist
            self.env._prev_pre_dist[side] = float(
                np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip)
            )
            pf = self.env.data.geom_xpos[self.env._pad_fixed_geom_id[side]]
            pm = self.env.data.geom_xpos[self.env._pad_moving_geom_id[side]]
            self.env._prev_pad_dist[side] = float(np.linalg.norm(obj - 0.5 * (pf + pm)))
            j7_xmat = self.env.data.xmat[self.env._j7_body_id[side]].reshape(3, 3)
            align = max(0.0, float(-j7_xmat[2, 0]))
            gmin, gmax = self.env._grip_range[side]
            grip_q = float(self.env.data.qpos[self.env._grip_qpos_idx[side]])
            grip_close_ratio = float(np.clip((grip_q - gmin) / max(gmax - gmin, 1e-6), 0.0, 1.0))
            fixed_hit, moving_hit = contacts[side]
            lift_h = max(0.0, float(obj[2]) - (self.env._surface_z[side] + CUBE_HALF_SIZE))
            self.env._prev_phi[side] = self.env._compute_potential(
                dist=dist,
                align=align,
                grip_close_ratio=grip_close_ratio,
                fixed_hit=fixed_hit,
                moving_hit=moving_hit,
                is_valid_pinch=False,
                lift_h=lift_h,
            )
            pad_dz = float(0.5 * (pf[2] + pm[2]) - obj[2])
            self.env._prev_progress[side] = self.env._compute_progress_score(
                pad_dist=self.env._prev_pad_dist[side],
                pad_dz=pad_dz,
                align=align,
                grip_close_ratio=grip_close_ratio,
                fixed_hit=fixed_hit,
                moving_hit=moving_hit,
                is_valid_pinch=False,
                lift_h=lift_h,
            )

        self.env._ik_goal_cache.clear()
        for side in SIDES:
            self.env._ik_last_tip[side] = None
            self.env._ik_stall_steps[side] = 0
            self.env._ik_escape_steps[side] = 0
        self.in_grasp = {"left": False, "right": False}
        self.arm_state = {"left": "reach", "right": "reach"}
        self.side_phases = {"left": "reach", "right": "reach"}
        self._jam_steps = {"left": 0, "right": 0}
        self._prev_grasp_tip = {"left": None, "right": None}
        self._retract_steps = {"left": 0, "right": 0}
        self._recovery_count = {"left": 0, "right": 0}
        self.obs = {side: self.env._get_side_obs(side) for side in SIDES}
        self.last_info = {}

    def randomize_scene(self, stage: int | None = None) -> None:
        with self.lock:
            if stage is not None:
                self.stage = int(np.clip(stage, 0, 2))
            self.mode = "IDLE"
            self.obs = self.env.reset(stage=self.stage)
            self.in_grasp = {"left": False, "right": False}
            self.arm_state = {"left": "reach", "right": "reach"}
            self.side_phases = {"left": "reach", "right": "reach"}
            self._jam_steps = {"left": 0, "right": 0}
            self._prev_grasp_tip = {"left": None, "right": None}
            self._retract_steps = {"left": 0, "right": 0}
            self._recovery_count = {"left": 0, "right": 0}
            self.last_info = {}
            self._sync_cube_pose_from_env()
            self._render_frame_locked()

    def reset_arm_only(self) -> None:
        with self.lock:
            self.mode = "IDLE"
            self._reset_arms_keep_cubes_locked()
            self._render_frame_locked()

    def move_cube(self, side: str, x: float, y: float, z: float, yaw: float) -> Dict[str, Any]:
        if side not in SIDES:
            raise ValueError(f"Unknown side: {side}")
        with self.lock:
            if self.mode == "RUNNING":
                self._reset_arms_keep_cubes_locked()
            elif self.mode == "DONE":
                self._reset_arms_keep_cubes_locked()
            self.mode = "IDLE"
            self._apply_cube_pose_locked(side, x, y, z, yaw)
            self._refresh_env_baselines_locked()
            self._render_frame_locked()
            return self._build_state_locked()

    def pick_at_screen(self, side: str, u_norm: float, v_norm: float) -> Dict[str, Any]:
        """将画面归一化坐标 (u_norm in [-1,1], v_norm in [-1,1]) 投影到对应支撑台平面并移动方块。"""
        if side not in SIDES:
            raise ValueError(f"Unknown side: {side}")
        with self.lock:
            if self._last_cam_vectors is None:
                self._render_frame_locked()
            pos, forward, up = self._last_cam_vectors
            right = np.cross(forward, up)
            right /= max(float(np.linalg.norm(right)), 1e-8)

            fovy = float(self.env.model.vis.global_.fovy)
            tan_half_y = float(np.tan(np.deg2rad(0.5 * fovy)))
            tan_half_x = tan_half_y * (RENDER_WIDTH / RENDER_HEIGHT)
            ray = forward + (u_norm * tan_half_x) * right + (v_norm * tan_half_y) * up
            ray /= max(float(np.linalg.norm(ray)), 1e-8)

            cur = self.cube_pose[side]
            target_z = cur["z"] + CUBE_HALF_SIZE
            if abs(ray[2]) > 1e-4:
                t = (target_z - float(pos[2])) / float(ray[2])
                if t > 0.05:
                    hit = pos + t * ray
                    if self.mode != "IDLE":
                        self._reset_arms_keep_cubes_locked()
                        self.mode = "IDLE"
                    self._apply_cube_pose_locked(side, float(hit[0]), float(hit[1]), cur["z"], cur["yaw"])
                    self._refresh_env_baselines_locked()
                    self._render_frame_locked()
            return self._build_state_locked()

    def start_grasp(self) -> Dict[str, Any]:
        with self.lock:
            if self.mode == "DONE":
                self._reset_arms_keep_cubes_locked()
            elif self.mode == "IDLE":
                self._refresh_env_baselines_locked()
            self.mode = "RUNNING"
            return self._build_state_locked()

    def stop_grasp(self) -> Dict[str, Any]:
        with self.lock:
            if self.mode == "RUNNING":
                self.mode = "IDLE"
            return self._build_state_locked()

    def update_camera(self, action: str, d_az: float = 0.0, d_el: float = 0.0, d_dist: float = 0.0) -> None:
        with self.lock:
            if action == "preset":
                return
            if action in ("default", "top", "left", "right"):
                self._set_camera_preset(action)
            else:
                self.camera.azimuth = float((self.camera.azimuth + d_az) % 360.0)
                self.camera.elevation = float(np.clip(self.camera.elevation + d_el, -89.0, -5.0))
                self.camera.distance = float(np.clip(self.camera.distance + d_dist, 0.55, 2.20))
            self._render_frame_locked()

    def set_model(self, model_name: str) -> Dict[str, Any]:
        if model_name not in self.available_models:
            raise ValueError(f"Model not found: {model_name}")
        agent = self._load_agent(model_name)
        with self.lock:
            self.model_name = model_name
            self.grasp_agent = agent
            return self._build_state_locked()

    def _step_once_locked(self) -> None:
        r_acts = self.env.compute_ik_reach_actions()
        g_acts, *_ = self.grasp_agent.act_pair(self.obs, deterministic=True)
        act_dict = {}
        side_phases = {}

        for side in SIDES:
            tip = self.env.data.site_xpos[self.env._tip_site_id[side]].copy()
            obj = self.env.data.xpos[self.env._obj_body_id[side]].copy()
            surf_z = float(self.env._surface_z[side])
            pre_dist = float(np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip))
            dist = float(np.linalg.norm(obj - tip))
            align = max(0.0, float(-self.env.data.xmat[self.env._j7_body_id[side]].reshape(3, 3)[2, 0]))
            f_hit, m_hit = self.env._inspect_pad_contacts()[side]
            pinched = bool(self.last_info.get(f"{side}_pinched", False))
            lift_h = max(0.0, float(obj[2]) - (surf_z + CUBE_HALF_SIZE))
            state = self.arm_state[side]

            if state == "reach":
                obj_on_table = 0.295 <= float(obj[2]) <= 0.56 and 0.14 <= float(obj[0]) <= 0.58 and abs(float(obj[1])) <= 0.46
                if not obj_on_table:
                    self.arm_state[side] = "safe_hold"
                    self._retract_target_z[side] = max(surf_z + 0.11, 0.50)
                elif pre_dist < 0.024 and align > 0.90:
                    self.arm_state[side] = "grasp"
                    self.in_grasp[side] = True
                    self._jam_steps[side] = 0
                    self._prev_grasp_tip[side] = tip
            elif state == "grasp":
                prev_t = self._prev_grasp_tip[side]
                disp = float(np.linalg.norm(tip - prev_t)) if prev_t is not None else 1.0
                self._prev_grasp_tip[side] = tip

                at_surface = float(tip[2]) <= surf_z + 0.028
                if at_surface and not pinched and lift_h < 0.015 and disp < 0.0020:
                    self._jam_steps[side] += 1
                else:
                    self._jam_steps[side] = 0

                dropped_off = float(obj[2]) < surf_z - 0.030 and not pinched
                lost_far = dist > 0.080 and not (f_hit or m_hit)
                jammed = self._jam_steps[side] >= 15

                if (dropped_off or lost_far or jammed) and self._recovery_count[side] < 3:
                    self.arm_state[side] = "retract"
                    self.in_grasp[side] = False
                    self._jam_steps[side] = 0
                    self._retract_steps[side] = 0
                    self._retract_target_z[side] = max(surf_z, float(obj[2])) + 0.11
                    self._recovery_count[side] += 1
            elif state == "retract":
                self._retract_steps[side] += 1
                if float(tip[2]) >= self._retract_target_z[side] - 0.018 or self._retract_steps[side] >= 28:
                    self.env._ik_goal_cache.pop(side, None)
                    self.env._ik_last_tip[side] = None
                    self.env._ik_stall_steps[side] = 0
                    self.env._ik_escape_steps[side] = 0
                    # 若方块掉落在工作台面内，重置其支撑参考面并回到 Reach 避障重抓；掉出桌外则悬停安全位
                    in_table_xy = 0.16 <= float(obj[0]) <= 0.56 and abs(float(obj[1])) <= 0.44
                    if float(obj[2]) >= 0.295 and in_table_xy:
                        if float(obj[2]) < surf_z - 0.025:
                            self.env._surface_z[side] = max(0.32, float(obj[2]) - CUBE_HALF_SIZE)
                        self.arm_state[side] = "reach"
                    else:
                        self.arm_state[side] = "safe_hold"

            cur = self.arm_state[side]
            if cur == "grasp":
                act_dict[side] = g_acts[side]
                side_phases[side] = "grasp"
            elif cur in ("retract", "safe_hold"):
                act_dict[side] = self.env.compute_ik_retract_action(side, self._retract_target_z[side])
                side_phases[side] = "reach"
            else:
                act_dict[side] = r_acts[side]
                side_phases[side] = "reach"

        self.side_phases = {s: self.arm_state[s] for s in SIDES}
        self.obs, _, done, info = self.env.step(act_dict, side_phases=side_phases)
        self.last_info = info
        if done:
            self.mode = "DONE"

    def _render_frame_locked(self) -> None:
        # 仅标记脏帧，由独占 OpenGL 上下文的 _sim_loop 线程统一渲染，避免跨线程黑屏
        self._render_dirty = True

    def _render_on_owner_thread_locked(self, renderer: mj.Renderer) -> None:
        renderer.update_scene(self.env.data, camera=self.camera)
        c = renderer.scene.camera[0]
        self._last_cam_vectors = (
            np.asarray(c.pos, dtype=np.float64).copy(),
            np.asarray(c.forward, dtype=np.float64).copy(),
            np.asarray(c.up, dtype=np.float64).copy(),
        )
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            self._latest_jpeg = buf.tobytes()
        self._render_dirty = False
        self._first_frame_ready.set()

    def _sim_loop(self) -> None:
        renderer = mj.Renderer(self.env.model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                with self.lock:
                    need_render = self._render_dirty
                    if self.mode == "RUNNING":
                        self._step_once_locked()
                        need_render = True
                    if need_render:
                        self._render_on_owner_thread_locked(renderer)
                dt = time.perf_counter() - t0
                all_in_grasp = self.in_grasp["left"] and self.in_grasp["right"]
                target_period = 0.026 if all_in_grasp else 0.016
                time.sleep(max(0.004, target_period - dt))
        finally:
            renderer.close()

    def get_jpeg(self) -> bytes:
        with self.lock:
            return self._latest_jpeg

    def _build_state_locked(self) -> Dict[str, Any]:
        contacts = self.env._inspect_pad_contacts()
        sides_state: Dict[str, Any] = {}
        for side in SIDES:
            obj = self.env.data.xpos[self.env._obj_body_id[side]]
            lift_h = max(0.0, float(obj[2]) - (self.env._surface_z[side] + CUBE_HALF_SIZE))
            f_hit, m_hit = contacts[side]
            sides_state[side] = {
                "phase": "grasp" if self.in_grasp[side] else "reach",
                "lift": round(lift_h, 4),
                "fixed_hit": bool(f_hit),
                "moving_hit": bool(m_hit),
                "success": bool(self.env._success_flags[side]),
                "dropped": bool(self.env._dropped_flags[side]),
            }
        return {
            "mode": self.mode,
            "step": int(self.env.step_count),
            "stage": self.stage,
            "model": self.model_name,
            "models": self.available_models,
            "cubes": self.cube_pose,
            "sides": sides_state,
            "ranges": {
                "x": list(SAFE_X_RANGE),
                "y_abs": list(SAFE_Y_ABS_RANGE),
                "z": list(SAFE_Z_RANGE),
                "stage_cfg": {
                    "x": list(CURRICULUM_STAGES[self.stage].x_range),
                    "y_abs": list(CURRICULUM_STAGES[self.stage].y_abs_range),
                    "z": list(CURRICULUM_STAGES[self.stage].z_range),
                    "yaw": list(CURRICULUM_STAGES[self.stage].yaw_range),
                },
            },
        }

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return self._build_state_locked()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>双臂抓取交互式演示台 | Dual-Arm Grasp Demo</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #263449;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #111c33;
  }
  header h1 {
    margin: 0;
    font-size: 17px;
    font-weight: 600;
  }
  .badge {
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--card);
    border: 1px solid var(--border);
  }
  .badge.IDLE { color: var(--accent); }
  .badge.RUNNING { color: var(--amber); border-color: var(--amber); }
  .badge.DONE { color: var(--green); border-color: var(--green); }
  .layout {
    display: grid;
    grid-template-columns: minmax(520px, 1fr) 390px;
    gap: 16px;
    padding: 16px;
    flex: 1;
  }
  @media (max-width: 1020px) {
    .layout { grid-template-columns: 1fr; }
  }
  .viewport-panel, .control-panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
  }
  .btn-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  button {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 13px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  button:hover { border-color: var(--accent); }
  button.active {
    background: rgba(56, 189, 248, 0.18);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary {
    background: var(--green);
    border-color: #16a34a;
    color: #052e16;
    font-weight: 700;
    font-size: 15px;
    padding: 11px 16px;
  }
  button.primary:hover { filter: brightness(1.08); }
  button.warn {
    background: rgba(245, 158, 11, 0.18);
    border-color: var(--amber);
    color: #fde68a;
  }
  .canvas-wrap {
    position: relative;
    background: #020617;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border);
    aspect-ratio: 960 / 600;
    user-select: none;
  }
  #sim-img {
    width: 100%;
    height: 100%;
    display: block;
    object-fit: contain;
    cursor: crosshair;
  }
  .hint {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.5;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-title {
    font-size: 13px;
    font-weight: 700;
    color: var(--accent);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .slider-row {
    display: grid;
    grid-template-columns: 56px 1fr 56px;
    gap: 8px;
    align-items: center;
    font-size: 12px;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }
  select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 13px;
    width: 100%;
  }
  .row-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .status-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .status-box {
    background: #1a2436;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
    line-height: 1.6;
  }
  .ok { color: var(--green); font-weight: 700; }
  .wait { color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>🤖 双臂抓取交互式演示台（1A 物理有界 IK + RL Grasp）</h1>
  <span id="mode-badge" class="badge IDLE">待机 IDLE · Step 0</span>
</header>

<div class="layout">
  <div class="viewport-panel">
    <div class="toolbar">
      <div class="btn-group">
        <button id="tool-left" class="active" onclick="setTool('left')">🟦 拖拽左方块</button>
        <button id="tool-right" onclick="setTool('right')">🟥 拖拽右方块</button>
        <button id="tool-orbit" onclick="setTool('orbit')">🎥 旋转视角</button>
      </div>
      <div class="btn-group">
        <button onclick="camPreset('default')">默认视角</button>
        <button onclick="camPreset('top')">俯视</button>
        <button onclick="camPreset('left')">左臂</button>
        <button onclick="camPreset('right')">右臂</button>
      </div>
    </div>

    <div class="canvas-wrap">
      <img id="sim-img" src="/stream.mjpg" draggable="false" />
    </div>

    <div class="hint">
      操作提示：在当前模式下，直接在画面中<b>点击或按住拖动</b>即可把对应方块（连同支撑台）移到目标位置；切换到<b>旋转视角</b>可拖拽调整观察角度，鼠标滚轮可缩放远近。摆好位置后点击右侧<b>“开始抓取”</b>！
    </div>
  </div>

  <div class="control-panel">
    <button class="primary" onclick="startGrasp()">▶ 开始抓取 (Start Grasp)</button>
    <div class="row-2">
      <button onclick="resetArm()">↺ 重置机械臂 (保留位置)</button>
      <button class="warn" onclick="randomize()">🎲 随机摆放位置</button>
    </div>

    <div class="card">
      <div class="card-title"><span>策略与课程范围</span></div>
      <div class="row-2">
        <div>
          <div class="hint">Grasp 模型</div>
          <select id="model-select" onchange="changeModel(this.value)"></select>
        </div>
        <div>
          <div class="hint">随机范围 (Stage)</div>
          <select id="stage-select" onchange="randomizeStage(this.value)">
            <option value="0">Stage 0 (中心小范围)</option>
            <option value="1" selected>Stage 1 (中等范围)</option>
            <option value="2">Stage 2 (全范围+大角度)</option>
          </select>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>🟦 左方块位姿 (Left)</span><span id="left-tag" class="wait">Reach待命</span></div>
      <div class="slider-row"><span>X (前)</span><input id="l-x" type="range" min="0.20" max="0.43" step="0.002" oninput="onSlider('left')" /><span id="l-x-v"></span></div>
      <div class="slider-row"><span>Y (左)</span><input id="l-y" type="range" min="0.12" max="0.42" step="0.002" oninput="onSlider('left')" /><span id="l-y-v"></span></div>
      <div class="slider-row"><span>Z (高)</span><input id="l-z" type="range" min="0.33" max="0.52" step="0.002" oninput="onSlider('left')" /><span id="l-z-v"></span></div>
      <div class="slider-row"><span>Yaw</span><input id="l-yaw" type="range" min="-3.14" max="3.14" step="0.02" oninput="onSlider('left')" /><span id="l-yaw-v"></span></div>
    </div>

    <div class="card">
      <div class="card-title"><span>🟥 右方块位姿 (Right)</span><span id="right-tag" class="wait">Reach待命</span></div>
      <div class="slider-row"><span>X (前)</span><input id="r-x" type="range" min="0.20" max="0.43" step="0.002" oninput="onSlider('right')" /><span id="r-x-v"></span></div>
      <div class="slider-row"><span>Y (右)</span><input id="r-y" type="range" min="-0.42" max="-0.12" step="0.002" oninput="onSlider('right')" /><span id="r-y-v"></span></div>
      <div class="slider-row"><span>Z (高)</span><input id="r-z" type="range" min="0.33" max="0.52" step="0.002" oninput="onSlider('right')" /><span id="r-z-v"></span></div>
      <div class="slider-row"><span>Yaw</span><input id="r-yaw" type="range" min="-3.14" max="3.14" step="0.02" oninput="onSlider('right')" /><span id="r-yaw-v"></span></div>
    </div>

    <div class="status-grid">
      <div class="status-box" id="left-status">左臂：待命</div>
      <div class="status-box" id="right-status">右臂：待命</div>
    </div>
  </div>
</div>

<script>
let currentTool = 'left';
let dragging = false;
let lastMouse = null;
let sliderBusy = false;
let lastPickTs = 0;

function setTool(t) {
  currentTool = t;
  for (const id of ['left', 'right', 'orbit']) {
    document.getElementById('tool-' + id).classList.toggle('active', id === t);
  }
  document.getElementById('sim-img').style.cursor = t === 'orbit' ? 'grab' : 'crosshair';
}

async function apiPost(url, data = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data),
  });
  return await res.json();
}

function applyState(st) {
  const badge = document.getElementById('mode-badge');
  badge.className = 'badge ' + st.mode;
  const modeLabel = st.mode === 'IDLE' ? '待机 IDLE' : (st.mode === 'RUNNING' ? '抓取中 RUNNING' : '已结束 DONE');
  badge.textContent = `${modeLabel} · Step ${st.step}`;

  const sel = document.getElementById('model-select');
  if (sel.options.length === 0 && st.models) {
    for (const m of st.models) {
      const opt = document.createElement('option');
      opt.value = m;
      opt.textContent = m;
      sel.appendChild(opt);
    }
  }
  sel.value = st.model;
  document.getElementById('stage-select').value = String(st.stage);

  if (!sliderBusy && st.cubes) {
    const l = st.cubes.left, r = st.cubes.right;
    document.getElementById('l-x').value = l.x; document.getElementById('l-x-v').textContent = l.x.toFixed(3);
    document.getElementById('l-y').value = l.y; document.getElementById('l-y-v').textContent = l.y.toFixed(3);
    document.getElementById('l-z').value = l.z; document.getElementById('l-z-v').textContent = l.z.toFixed(3);
    document.getElementById('l-yaw').value = l.yaw; document.getElementById('l-yaw-v').textContent = l.yaw.toFixed(2);

    document.getElementById('r-x').value = r.x; document.getElementById('r-x-v').textContent = r.x.toFixed(3);
    document.getElementById('r-y').value = r.y; document.getElementById('r-y-v').textContent = r.y.toFixed(3);
    document.getElementById('r-z').value = r.z; document.getElementById('r-z-v').textContent = r.z.toFixed(3);
    document.getElementById('r-yaw').value = r.yaw; document.getElementById('r-yaw-v').textContent = r.yaw.toFixed(2);
  }

  for (const side of ['left', 'right']) {
    const s = st.sides[side];
    const el = document.getElementById(side + '-status');
    const tag = document.getElementById(side + '-tag');
    const statusText = s.success ? '<span class="ok">✔ 抓取成功</span>' : (s.dropped ? '❌ 掉落' : `阶段: ${s.phase}`);
    el.innerHTML = `<b>${side === 'left' ? '左臂' : '右臂'}</b> · ${statusText}<br>抬升: ${s.lift.toFixed(3)} m | 接触: ${s.fixed_hit ? 'F' : '-'}/${s.moving_hit ? 'M' : '-'}`;
    tag.textContent = s.success ? '✔ 成功' : (s.phase === 'grasp' ? 'RL Grasp' : '1A IK Reach');
    tag.className = s.success ? 'ok' : 'wait';
  }
}

async function onSlider(side) {
  sliderBusy = true;
  const p = side === 'left' ? 'l-' : 'r-';
  const x = parseFloat(document.getElementById(p + 'x').value);
  const y = parseFloat(document.getElementById(p + 'y').value);
  const z = parseFloat(document.getElementById(p + 'z').value);
  const yaw = parseFloat(document.getElementById(p + 'yaw').value);
  document.getElementById(p + 'x-v').textContent = x.toFixed(3);
  document.getElementById(p + 'y-v').textContent = y.toFixed(3);
  document.getElementById(p + 'z-v').textContent = z.toFixed(3);
  document.getElementById(p + 'yaw-v').textContent = yaw.toFixed(2);
  const st = await apiPost('/api/move_cube', { side, x, y, z, yaw });
  sliderBusy = false;
  applyState(st);
}

async function startGrasp() { applyState(await apiPost('/api/start')); }
async function resetArm() { applyState(await apiPost('/api/reset_arm')); }
async function randomize() {
  const stage = parseInt(document.getElementById('stage-select').value);
  applyState(await apiPost('/api/randomize', { stage }));
}
async function randomizeStage(v) {
  applyState(await apiPost('/api/randomize', { stage: parseInt(v) }));
}
async function changeModel(name) {
  applyState(await apiPost('/api/set_model', { model: name }));
}
async function camPreset(preset) {
  await apiPost('/api/camera', { action: preset });
}

const img = document.getElementById('sim-img');
function sendPick(ev) {
  const now = performance.now();
  if (now - lastPickTs < 35) return;
  lastPickTs = now;
  const rect = img.getBoundingClientRect();
  const uNorm = ((ev.clientX - rect.left) / rect.width) * 2.0 - 1.0;
  const vNorm = 1.0 - ((ev.clientY - rect.top) / rect.height) * 2.0;
  apiPost('/api/pick_at', { side: currentTool, u_norm: uNorm, v_norm: vNorm }).then(applyState);
}

img.addEventListener('mousedown', (ev) => {
  dragging = true;
  lastMouse = { x: ev.clientX, y: ev.clientY };
  if (currentTool === 'left' || currentTool === 'right') {
    sendPick(ev);
  }
});
window.addEventListener('mouseup', () => { dragging = false; lastMouse = null; });
img.addEventListener('mousemove', (ev) => {
  if (!dragging) return;
  if (currentTool === 'orbit' && lastMouse) {
    const dx = ev.clientX - lastMouse.x;
    const dy = ev.clientY - lastMouse.y;
    lastMouse = { x: ev.clientX, y: ev.clientY };
    apiPost('/api/camera', { action: 'orbit', d_az: -dx * 0.45, d_el: -dy * 0.35 });
  } else if (currentTool === 'left' || currentTool === 'right') {
    sendPick(ev);
  }
});
img.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  apiPost('/api/camera', { action: 'orbit', d_dist: ev.deltaY * 0.0008 });
}, { passive: false });

async function pollState() {
  try {
    const res = await fetch('/api/state');
    applyState(await res.json());
  } catch (e) {}
  setTimeout(pollState, 180);
}
pollState();
</script>
</body>
</html>
"""


def make_handler(controller: DemoController):
    """绑定 DemoController 的 HTTP 请求处理器工厂。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/state":
                self._send_json(controller.get_state())
            elif self.path.startswith("/stream.mjpg"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        jpg = controller.get_jpeg()
                        if jpg:
                            self.wfile.write(b"--FRAME\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.035)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            try:
                data = self._read_json()
                if self.path == "/api/move_cube":
                    st = controller.move_cube(
                        data["side"],
                        float(data["x"]),
                        float(data["y"]),
                        float(data["z"]),
                        float(data["yaw"]),
                    )
                    self._send_json(st)
                elif self.path == "/api/pick_at":
                    st = controller.pick_at_screen(
                        data["side"],
                        float(data["u_norm"]),
                        float(data["v_norm"]),
                    )
                    self._send_json(st)
                elif self.path == "/api/start":
                    self._send_json(controller.start_grasp())
                elif self.path == "/api/stop":
                    self._send_json(controller.stop_grasp())
                elif self.path == "/api/reset_arm":
                    controller.reset_arm_only()
                    self._send_json(controller.get_state())
                elif self.path == "/api/randomize":
                    controller.randomize_scene(data.get("stage"))
                    self._send_json(controller.get_state())
                elif self.path == "/api/camera":
                    controller.update_camera(
                        str(data.get("action", "orbit")),
                        float(data.get("d_az", 0.0)),
                        float(data.get("d_el", 0.0)),
                        float(data.get("d_dist", 0.0)),
                    )
                    self._send_json(controller.get_state())
                elif self.path == "/api/set_model":
                    self._send_json(controller.set_model(str(data["model"])))
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


def _find_free_port(start_port: int) -> int:
    for port in range(start_port, start_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双臂抓取交互式 Web 演示台")
    parser.add_argument("--port", type=int, default=8765, help="本地 HTTP 服务起始端口")
    parser.add_argument("--stage", type=int, default=1, choices=[0, 1, 2], help="初始课程阶段范围")
    parser.add_argument("--checkpoint", type=str, default="v4_best_all.pt", help="默认加载的 Grasp 权重文件名")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    port = _find_free_port(args.port)
    controller = DemoController(checkpoint_name=args.checkpoint, stage=args.stage)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(controller))
    url = f"http://127.0.0.1:{port}/"
    print(f"[interactive_demo] 服务已启动: {url} (模型={controller.model_name}, stage={controller.stage})", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()
        server.server_close()


if __name__ == "__main__":
    main()
