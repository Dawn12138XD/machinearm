"""双臂任意点位抓取场景与共享 PPO 闭环自动化测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from dual_arm_grasp_rl.dual_arm_env import ACT_DIM, OBS_DIM, DualArmGraspEnv
from dual_arm_grasp_rl.ppo_shared import SharedPPOAgent
from dual_arm_grasp_rl.scene_builder import CUBE_HALF_SIZE, build_dual_arm_grasp_model


def test_scene_static_and_damping() -> None:
    model, _ = build_dual_arm_grasp_model()
    assert model.nu == 16, f"期望 16 个执行器，实际为 {model.nu}"
    for i in range(model.nu):
        assert model.actuator_biasprm[i, 2] < 0.0, (
            f"执行器 {model.actuator(i).name} 的 biasprm[2] 必须严格为负"
        )


def test_curriculum_stages_and_rollout() -> None:
    env = DualArmGraspEnv(stage=0, seed=7)
    rng = np.random.default_rng(7)
    for stage in (0, 1, 2):
        obs = env.reset(stage=stage)
        for side in ("left", "right"):
            assert obs[side].shape == (OBS_DIM,)
            assert np.all(np.isfinite(obs[side]))
            obj_z = float(env.data.xpos[env._obj_body_id[side]][2])
            expected_z = env._surface_z[side] + CUBE_HALF_SIZE
            assert abs(obj_z - expected_z) < 0.008, (
                f"Stage {stage} {side} 方块未稳停在支撑面上: {obj_z:.4f} vs {expected_z:.4f}"
            )

        for _ in range(25):
            actions = {
                "left": rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32),
                "right": rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32),
            }
            obs, rewards, done, info = env.step(actions)
            for side in ("left", "right"):
                assert np.all(np.isfinite(obs[side]))
                assert np.isfinite(rewards[side])
            if done:
                break


def test_shared_ppo_update_and_checkpoint() -> None:
    env = DualArmGraspEnv(stage=0, seed=11)
    agent = SharedPPOAgent(obs_dim=OBS_DIM, action_dim=ACT_DIM, buffer_steps=32, batch_size=16, update_epochs=2)
    obs = env.reset()
    next_done = False
    for _ in range(32):
        act_dict, obs_t, act_t, logprob_t, value_t = agent.act_pair(obs)
        next_obs, rewards, done, _ = env.step(act_dict)
        reward_lr = torch.tensor([rewards["left"], rewards["right"]], dtype=torch.float32, device=agent.device)
        d_val = 1.0 if done else 0.0
        done_lr = torch.tensor([d_val, d_val], dtype=torch.float32, device=agent.device)
        agent.buffer.add(obs_t, act_t, logprob_t, reward_lr, done_lr, value_t)
        obs = next_obs if not done else env.reset()
        next_done = done

    stats = agent.update(obs, next_done)
    assert np.isfinite(stats["pg_loss"])
    assert np.isfinite(stats["vf_loss"])
    assert np.isfinite(stats["entropy"])

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_ckpt.pt"
        agent.save(ckpt_path, stage=1, total_steps=32)
        meta = agent.load(ckpt_path)
        assert meta["stage"] == 1 and meta["total_steps"] == 32


if __name__ == "__main__":
    test_scene_static_and_damping()
    test_curriculum_stages_and_rollout()
    test_shared_ppo_update_and_checkpoint()
    print("ALL TESTS PASSED")
