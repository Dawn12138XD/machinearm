"""Archive integrity -> compiled scene -> feature-level compatibility report."""
from dataclasses import dataclass

import numpy as np
import yaml

from .model import Scene
from .policy import contract
from .records import digest


@dataclass(frozen=True)
class Finding:
    layer: str
    feature: str
    status: str
    code: str
    reason: str
    action: str = ""


def prepare_scene(archive, name):
    """Validate the reference closure before compiling the candidate."""
    pending = [name] if name.startswith(("model:", "scene:")) else []
    files = {}
    while pending:
        kind, ref = pending.pop().split(":", 1)
        if (kind, ref) in files:
            continue
        fields, path = archive.load(kind+"s", ref)
        files[kind, ref] = digest((path/"manifest.yaml").read_bytes())
        pending.extend(f"{category.removesuffix('s')}:{key}"
                       for category, key in archive.references(kind+"s", fields))
    return files


def domain_signatures(scene):
    model = scene.model

    def arrays(*names):
        return b"".join(name.encode()+np.asarray(getattr(model, name)).tobytes() for name in names)

    joints = tuple((group, scene.registry.signature(group), tuple(j.key for j in axes if j.spatial))
                   for group, axes in scene.axes.items())
    bodies = tuple(model.body(i).name for i in range(model.nbody))
    tcp = {group: [(key, scene.frame_body(key)) for key in keys] for group, keys in scene.tcps.items()}
    kinematics = arrays("body_parentid", "body_pos", "body_quat", "jnt_bodyid", "jnt_type", "jnt_pos", "jnt_axis")
    dynamics = arrays("body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_damping", "dof_armature",
                      "dof_frictionloss", "actuator_gear", "actuator_gainprm", "actuator_biasprm", "geom_bodyid",
                      "geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
                      "geom_friction", "geom_solimp", "geom_solref", "mesh_vert")
    tcp_geometry = arrays("site_bodyid", "site_pos", "site_quat")
    return {"关节映射": digest(repr(joints).encode()), "运动学": digest(repr(bodies).encode()+kinematics),
            "动力学": digest(dynamics), "TCP": digest(repr(tcp).encode()+tcp_geometry)}


def inspect(archive, name, *, hardware_bindings=None, active_scene=None):
    findings = []
    try:
        references = prepare_scene(archive, name)
    except FileNotFoundError as error:
        return (Finding("文件", "版本与资源", "missing", "FILE_MISSING", str(error), "重新导入完整版本包"),)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        return (Finding("文件", "版本与资源", "incompatible", "FILE_INVALID", str(error), "检查清单和资源校验值"),)
    try:
        scene = Scene(name, archive)
    except FileNotFoundError as error:
        return (Finding("文件", "场景资源", "missing", "MODEL_FILE_MISSING", str(error), "补齐模型和网格"),)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        return (Finding("模型", "场景仿真", "incompatible", "MODEL_INVALID", str(error), "修正模型结构或装配"),)
    checksum = digest(repr((scene.tcp_base_hash, sorted(references.items()))).encode())
    findings.append(Finding("文件", "版本与资源", "compatible", "FILES_OK",
                            f"通过校验及编译，版本档案 {len(references)} 份，SHA-256 {checksum[:12]}"))
    if active_scene is not None:
        active = domain_signatures(active_scene)
        for feature, signature in domain_signatures(scene).items():
            same = signature == active[feature]
            findings.append(Finding("模型", feature, "compatible" if same else "needs_validation",
                                    "SEMANTIC_MATCH" if same else "SEMANTIC_CHANGE",
                                    f"与运行场景语义签名{'一致' if same else '有变化'} · {signature[:12]}"))
    for group, axes in scene.axes.items():
        found = bool(axes)
        findings.append(Finding("模型", f"{group} 关节控制", "compatible" if found else "missing",
                                "JOINTS_OK" if found else "JOINTS_MISSING", f"独立位置轴 {len(axes)} 个",
                                "" if found else "检查执行器传动、角限位和控制组"))
        if not scene.hardware_tcps(group):
            findings.append(Finding("设备", group, "incompatible", "DEVICE_MAPPING_MISSING",
                                    "当前场景没有已确认的实体映射及 TCP", "可加载纯仿真场景"))
        elif not hardware_bindings or group not in hardware_bindings:
            findings.append(Finding("设备", group, "missing", "DEVICE_PROFILE_MISSING",
                                    "尚无绑定设备及标定", "在硬件页选择对应档案并确认零位"))
        else:
            findings.append(hardware_bindings[group])
        spatial = [j for j in axes if j.spatial]
        tcp = scene.tcps[group]
        candidates = scene.tcp_candidates(group) if spatial and not tcp else ()
        findings.append(Finding("算法", f"{group} PSO", "compatible" if spatial and tcp else
                                "needs_validation" if candidates else "missing", "PSO_AXES_TCP",
                                f"定位轴 {len(spatial)} 个，已定义 TCP {len(tcp)} 个",
                                "确认 TCP 候选" if candidates else ""))
        for algorithm in ("PPO", "SAC"):
            try:
                contract(scene, group, algorithm)
                findings.append(Finding("算法", f"{group} {algorithm}", "needs_validation", "POLICY_REQUIRED",
                                        "存在训练契约", "另行加载并校验匹配策略包"))
            except ValueError as error:
                findings.append(Finding("算法", f"{group} {algorithm}", "incompatible", "POLICY_CONTRACT",
                                        str(error)))
    return tuple(findings)
