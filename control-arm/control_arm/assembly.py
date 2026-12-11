"""Versioned components -> fixed mounting tree -> namespaced MuJoCo scene.

An instance maps one component interface to its parent's interface. Native
MjSpec attachment rewrites object references, including those outside bodies.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .backend.arm4_models import VARIANTS
from .backend.dual_arm_model import SCENE
from .records import digest, identifier


ROLES = ("environment", "torso", "arm", "tool", "sensor")
ROOT = "world"
MOUNT_PREFIX = "__workbench_mount__/"
# Touching or shallow nominal contact does not invalidate an assembly.
PENETRATION_TOLERANCE = .002  # metres


@dataclass(frozen=True)
class Instance:
    id: str
    role: str
    model: str
    parent: str
    parent_frame: str
    child_frame: str
    xyz: np.ndarray
    quat: np.ndarray
    home: dict
    tcp: str | None


def _instances(config):
    if not isinstance(config, dict) or not isinstance(config.get("instances"), list):
        raise ValueError("组件装配需提供 instances 列表")
    if set(config) - {"instances", "allowed_contacts"}:
        raise ValueError("组件装配包含未知字段")
    instances = {}
    required = {"id", "role", "model", "parent", "parent_frame", "child_frame", "xyz_m", "quaternion_wxyz"}
    for row in config["instances"]:
        if not isinstance(row, dict) or not required <= set(row) or set(row) - required - {"home_rad", "tcp"}:
            raise ValueError("组件实例缺少安装字段或有未知字段")
        name, role, reference, parent, parent_frame, child_frame = (row[k] for k in
                  ("id", "role", "model", "parent", "parent_frame", "child_frame"))
        identifier(name)
        identifier(parent)
        if name == ROOT or name in instances:
            raise ValueError(f"组件 ID 重复或保留 {name}")
        if role not in ROLES or not all(isinstance(v, str) and v for v in (reference, parent_frame, child_frame)):
            raise ValueError(f"{name} 的组件类型、模型或安装接口无效")
        xyz, quat = np.asarray(row["xyz_m"], dtype=float), np.asarray(row["quaternion_wxyz"], dtype=float)
        if (xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all()
                or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1., atol=1e-6, rtol=0)):
            raise ValueError(f"{name} 需要有限 XYZ 和单位四元数")
        home = row.get("home_rad", {})
        tcp = row.get("tcp")
        if not isinstance(home, dict) or any(not isinstance(k, str) or not isinstance(v, (int, float))
                                             or isinstance(v, bool) or not np.isfinite(v) for k, v in home.items()):
            raise ValueError(f"{name} 的 home_rad 必须是关节名到有限模型角的映射")
        if tcp is not None and (not isinstance(tcp, str) or role not in ("arm", "tool")):
            raise ValueError(f"{name} 的 TCP 必须从机械臂或工具的刚体或站点选择")
        instances[name] = Instance(name, role, reference, parent, parent_frame, child_frame,
                                   xyz, quat/np.linalg.norm(quat), home, tcp)
    if not any(i.role == "arm" for i in instances.values()):
        raise ValueError("运行场景至少需要一只机械臂")
    if any(i.parent != ROOT and i.parent not in instances for i in instances.values()):
        raise ValueError("找不到父组件")
    ordered, remaining, placed = [], dict(instances), {ROOT}
    while remaining:
        ready = [i for i in remaining.values() if i.parent in placed]
        if not ready:
            raise ValueError("组件树有循环")
        for inst in ready:
            ordered.append(inst)
            placed.add(inst.id)
            del remaining[inst.id]
    return ordered


def _add_names(spec):
    for kind in ("bodies", "joints", "geoms"):
        values = getattr(spec, kind)
        used = {value.name for value in values}
        for index, value in enumerate(values):
            if not value.name:
                name = f"__wb_{kind}_{index}"
                while name in used:
                    name += "_"
                value.name = name
                used.add(name)


def _source(reference, archive):
    from .model import Scene, _model_layers, builtin_digest

    if reference == "torso":
        spec, checksum = mj.MjSpec.from_file(str(SCENE)), digest(SCENE.read_bytes())
    elif reference in VARIANTS:
        scene = Scene(reference, archive, component=True)
        spec, checksum = scene.spec, builtin_digest(reference)
    elif reference.startswith("model:"):
        base, _ = _model_layers(reference, archive)
        if base == "dual" or base.startswith("scene:"):
            raise ValueError("组件请选单个模型版本，场景版本可单独加载")
        scene = Scene(reference, archive, component=True)
        spec = scene.spec
        parts, item = [], reference
        while item.startswith("model:"):
            fields, directory = archive.load("models", item[6:])
            parts.append(digest((directory/"manifest.yaml").read_bytes()))
            item = fields.get("tcp_base", fields.get("joint_base", ""))
        parts.append(scene.tcp_base_hash)
        checksum = digest(repr(parts).encode())
    else:
        raise ValueError(f"模型 {reference} 不存在或未指定版本")
    _add_names(spec)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    return spec, model, data, checksum


def _frame(model, key):
    if key == "origin":
        return 0, None
    kind, delimiter, name = key.partition(":")
    if delimiter and kind in ("body", "site") and name:
        obj = mj.mjtObj.mjOBJ_BODY if kind == "body" else mj.mjtObj.mjOBJ_SITE
        index = mj.mj_name2id(model, obj, name)
        if index >= 0:
            return (index, None) if kind == "body" else (int(model.site_bodyid[index]), index)
    raise ValueError(f"找不到安装接口 {key}（请选择 origin、body:名称或 site:名称）")


def _rigid_to_world(model, body):
    while body:
        if model.body_jntnum[body] or model.body_mocapid[body] >= 0:
            return False
        body = int(model.body_parentid[body])
    return True


def _pose(data, body, site=None):
    from .model import transform

    if site is None:
        return transform(data.xpos[body], data.xmat[body])
    return transform(data.site_xpos[site], data.site_xmat[site])


@dataclass(frozen=True)
class Assembly:
    spec: mj.MjSpec
    groups: tuple
    member_groups: dict
    tcp_keys: dict
    home: dict
    checksums: dict
    interfaces: dict
    mounts: dict
    parents: dict
    allowed_contacts: tuple


def build_assembly(config, archive):
    """Compose body transforms and attach complete named component graphs."""
    from .model import _marker, transform

    instances = _instances(config)
    scene = mj.MjSpec.from_string("""<mujoco model="workbench_assembly">
        <option timestep=".002" integrator="implicitfast"/>
        <visual><global offwidth="960" offheight="720"/></visual>
        <worldbody><light pos="1 -1 3" dir="-1 1 -3" directional="true"/></worldbody>
        </mujoco>""")
    scene.copy_during_attach = True
    library, info, member_groups, tcp_keys, home, interfaces, mounts = {}, {}, {}, {}, {}, {}, {}
    by_id = {item.id: item for item in instances}
    for item in instances:
        if item.model not in library:
            library[item.model] = _source(item.model, archive)
            info[item.model] = interface_names(library[item.model][1])
        spec, model, data, _ = library[item.model]
        child_body, child_site = _frame(model, item.child_frame)
        if not _rigid_to_world(model, child_body):
            raise ValueError(f"{item.id} 的子安装接口必须固定在组件基体")
        if item.parent == ROOT:
            if item.parent_frame != "origin":
                raise ValueError("世界根接口必须为 origin")
            mount_body, mount_local = scene.worldbody, np.eye(4)
            parent_group = None
            parent_key = "world"
        else:
            parent = by_id[item.parent]
            _, parent_model, parent_data, _ = library[parent.model]
            body, site = _frame(parent_model, item.parent_frame)
            if body == 0:
                mount_body = scene.body(MOUNT_PREFIX+item.parent)
                mount_local = _pose(parent_data, body, site)
            else:
                mount_body = scene.body(f"{item.parent}/{parent_model.body(body).name}")
                mount_local = np.linalg.solve(_pose(parent_data, body), _pose(parent_data, body, site))
            parent_group = member_groups[item.parent]
            parent_key = _attached_key(item.parent, item.parent_frame, body, site)
        if item.role == "arm" and parent_group is not None:
            raise ValueError("独立控制臂请安装在公共基座或环境上")
        group = item.id if item.role == "arm" else parent_group
        member_groups[item.id] = group
        rot, mount_quat = np.empty(9), np.empty(4)
        mj.mju_quat2Mat(rot, item.quat)
        attachment = mount_local @ transform(item.xyz, rot) @ np.linalg.inv(_pose(data, child_body, child_site))
        mj.mju_mat2Quat(mount_quat, attachment[:3, :3].flatten())
        container = mount_body.add_body(name=MOUNT_PREFIX+item.id, pos=attachment[:3, 3], quat=mount_quat)
        frame = container.add_frame()
        scene.attach(spec, prefix=f"{item.id}/", frame=frame)
        interfaces[item.id] = info[item.model]
        mounts[item.id] = (parent_key, _attached_key(item.id, item.child_frame, child_body, child_site))
        if item.tcp:
            _frame(model, item.tcp)
            kind, _, name = item.tcp.partition(":")
            if not name or group is None:
                raise ValueError(f"{item.id} 的 TCP 需要刚体或站点且必须属于一只臂")
            tcp_keys.setdefault(group, []).append(f"{kind}:{item.id}/{name}")
        for joint, angle in item.home.items():
            home[f"{item.id}/{joint}"] = angle
    groups = tuple(i.id for i in instances if i.role == "arm")
    for group in groups:
        _marker(scene, f"{group}_target")
    allowed = config.get("allowed_contacts", [])
    if not isinstance(allowed, list) or any(not isinstance(pair, list) or len(pair) != 2
            or not all(isinstance(name, str) and "/" in name for name in pair) for pair in allowed):
        raise ValueError("allowed_contacts 必须是完整几何体名称对列表")
    return Assembly(scene, groups, member_groups, tcp_keys, home,
                    {ref: source[3] for ref, source in library.items()}, interfaces, mounts,
                    {i.id: i.parent for i in instances}, tuple(tuple(pair) for pair in allowed))


def _attached_key(identity, key, body, site):
    if key == "origin" or (body == 0 and site is None):
        return "body:"+MOUNT_PREFIX+identity
    kind, name = key.split(":", 1)
    return f"{kind}:{identity}/{name}"


def interface_names(model):
    return ("origin", *(f"{kind}:{item.name}"
                        for kind, count in (("body", model.nbody), ("site", model.nsite))
                        for i in range(1 if kind == "body" else 0, count)
                        if (item := getattr(model, kind)(i)).name))
