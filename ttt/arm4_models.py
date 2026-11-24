"""arm4 variant -> shared MJCF selection and end-effector geometry."""

from pathlib import Path

import mujoco

ARM4_DIR = Path(__file__).resolve().parents[1] / "models" / "arm4"
VARIANTS = {"arm4": "", "arm4_final": "_final", "arm4_final_gripper": "_final_gripper"}


def arm4_path(variant, *, scene=True):
    stem = "scene" if scene else "arm4"
    return ARM4_DIR / f"{stem}{VARIANTS[variant]}.xml"


def arm_dofs(model):
    gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint8_pos")
    if gripper < 0:
        return model.nu
    joint = model.actuator_trnid[gripper, 0]
    if (model.nu != 8 or gripper != 7 or model.jnt_qposadr[joint] != 7
            or model.jnt_dofadr[joint] != 7):
        raise ValueError("expected joint8_pos after the seven arm axes")
    return 7


def tcp_site(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_reference")


def tcp_position(data, body_id, site_id):
    return data.site_xpos[site_id] if site_id >= 0 else data.xpos[body_id]


def ppo_artifact_dir(base, category, variant):
    root = Path(base) / category
    return str(root if variant == "arm4" else root / variant)
