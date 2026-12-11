"""MJCF + runtime.py hardware mount selection -> joints, frames and TCP.

Joint: compiled addresses, gear, limits and hardware slot. Scene: sole MjModel.
FrameSnapshot: read-only world transforms from a single state/session.
FrameHistory: current-session sample cache (512 entries, nominal 10.24 s at 50 Hz).
"""
from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .backend.arm4_models import VARIANTS, arm4_path
from .backend.dual_arm_control import HOME_BY_SIDE
from .backend.dual_arm_model import (BALL_RADIUS, FINGERTIP, SIDES, SCENE, build_dual_arm,
                                    dual_arm_spec)
from .backend.tracker.simulation import (BALL_BODY, CAMERA_HOUSING_GROUP, OPTICAL,
                                         SCENE as STEREO_SCENE, add_camera_housing)

from .records import Archive, digest, identifier
from .assembly import PENETRATION_TOLERANCE, build_assembly

HINGE = mj.mjtJoint.mjJNT_HINGE
GROUP_LABELS = {"arm": "单臂", "left": "左臂", "right": "右臂"}
GEOMETRY_MARGIN = .002  # m, geometric screening of convex geoms
FRAME_HISTORY_SAMPLES = 512
FRAME_TIME_TOLERANCE_S = 1e-6
# dm-motor-h7 single-arm mount: Three.js Ry(90°), then Y-up to Z-up.
H7_MOUNT_POS = (0., 0., .62)  # m in the world frame
H7_MOUNT_QUAT = (.5, .5, .5, .5)  # wxyz, Rx(90°) @ Ry(90°)


@dataclass(frozen=True)
class Joint:
    key: str
    group: str | None
    id: int
    qpos: int
    dof: int
    actuator: int
    gear: float
    lower: float
    upper: float
    motor: int | None
    joint_type: int
    spatial: bool


class JointRegistry:
    def __init__(self, model, groups, builtin, members=None):
        self.order = None
        scalar = {}
        for actuator in range(model.nu):
            joint = int(model.actuator_trnid[actuator, 0])
            if model.actuator_trntype[actuator] in (mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT):
                scalar.setdefault(joint, []).append(actuator)
        self.joints = []
        for i in range(model.njnt):
            key = model.joint(i).name or f"joint_{i}"
            group = (members.get(key.partition("/")[0]) if members is not None
                     else next((s for s in groups if key.startswith(s + "_")), groups[0]))
            gear, actuator = 0., -1
            lower, upper = model.jnt_range[i] if model.jnt_limited[i] else (-np.inf, np.inf)
            if model.jnt_type[i] == HINGE and len(scalar.get(i, [])) == 1:
                a = scalar[i][0]
                gain = model.actuator_gainprm[a, 0]
                candidate_gear = float(model.actuator_gear[a, 0])
                if (model.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED
                        and model.actuator_biastype[a] == mj.mjtBias.mjBIAS_AFFINE
                        and model.actuator_dyntype[a] == mj.mjtDyn.mjDYN_NONE
                        and gain > 0 and np.isclose(model.actuator_biasprm[a, 1], -gain)
                        and np.isclose(model.actuator_biasprm[a, 0], 0)
                        and candidate_gear != 0):
                    if model.actuator_ctrllimited[a]:
                        ctrl_range = sorted(model.actuator_ctrlrange[a] / candidate_gear)
                        lower, upper = max(lower, ctrl_range[0]), min(upper, ctrl_range[1])
                    if np.isfinite([lower, upper]).all() and lower < upper:
                        actuator, gear = a, candidate_gear
            raw_key = key.removeprefix(group + "_")
            motor = next((m for m in range(7) if raw_key == f"joint{m+1}"), None) if builtin else None
            self.joints.append(Joint(key, group, i, int(model.jnt_qposadr[i]),
                                     int(model.jnt_dofadr[i]), actuator, gear, float(lower),
                                     float(upper), motor, int(model.jnt_type[i]), not builtin or motor is not None))

    def group(self, group):
        selected = [j for j in self.joints if j.group == group and j.actuator >= 0]
        if self.order is not None:
            return sorted(selected, key=lambda j: self.order[j.key])
        return sorted(selected, key=lambda j: (j.motor is None, j.motor or 0))

    def configure(self, layout):
        """Apply a partition of independently driven hinges to this candidate registry."""
        if not isinstance(layout, list) or not layout:
            raise ValueError("至少保留一个非空控制组")
        available = {j.key for j in self.joints if j.actuator >= 0}
        groups, mapping, ordering = [], {}, {}
        for group in layout:
            if not isinstance(group, dict) or set(group) != {"id", "joints"}:
                raise ValueError("控制组需要 id 和按顺序排列的 joints")
            name, entries = identifier(group["id"]), group["joints"]
            if name == "world" or name in groups or not isinstance(entries, list) or not entries:
                raise ValueError(f"控制组为空、重复或名称保留：{name}")
            groups.append(name)
            for entry in entries:
                if (not isinstance(entry, dict) or set(entry) != {"key", "spatial"}
                        or not isinstance(entry["key"], str) or type(entry["spatial"]) is not bool):
                    raise ValueError("关节分配需要稳定名称和布尔型定位参与标志")
                key = entry["key"]
                if key not in available or key in mapping:
                    raise ValueError(f"关节 {key} 不可控制或已分配给其他控制组")
                mapping[key] = (name, entry["spatial"])
                ordering[key] = len(ordering)
        self.order = ordering
        configured = []
        for joint in self.joints:
            group, spatial = mapping.get(joint.key, (None, False))
            configured.append(replace(joint, group=group, spatial=spatial))
        self.joints = configured
        return tuple(groups)

    def signature(self, group):
        return digest(repr([(j.key, j.motor, j.lower, j.upper, j.gear)
                            for j in self.group(group)]).encode())


def transform(position, rotation):
    a = np.eye(4)
    a[:3, :3] = np.asarray(rotation).reshape(3, 3)
    a[:3, 3] = position
    return a


@dataclass(frozen=True)
class FrameSnapshot:
    session: str
    timestamp: float
    transforms: object

    def lookup(self, target, source, *, session=None, timestamp=None):
        if ((session is not None and session != self.session)
                or (timestamp is not None and (not np.isfinite(timestamp)
                                               or abs(timestamp-self.timestamp) > FRAME_TIME_TOLERANCE_S))):
            raise ValueError("坐标快照不属于当前会话或采集时刻")
        try:
            return np.linalg.solve(self.transforms[target], self.transforms[source])
        except KeyError as error:
            raise ValueError(f"采样中没有坐标系 {error.args[0]}") from error

    def point(self, point, target, source, **stamp):
        value = self.lookup(target, source, **stamp)
        return value[:3, :3] @ point + value[:3, 3]

    def vector(self, vector, target, source, **stamp):
        return self.lookup(target, source, **stamp)[:3, :3] @ vector


class FrameHistory:
    def __init__(self, session):
        self.session = session
        self.samples = deque(maxlen=FRAME_HISTORY_SAMPLES)

    def append(self, sample):
        self.samples.append(sample)

    def at(self, session, timestamp):
        if session != self.session:
            raise ValueError("坐标采样属于旧会话")
        if not np.isfinite(timestamp):
            raise ValueError("需要有限的采样时刻（单调时钟秒）")
        for sample in reversed(self.samples):
            if abs(timestamp-sample.timestamp) <= FRAME_TIME_TOLERANCE_S:
                return sample
        raise ValueError("当前会话没有该时刻的有效坐标采样")


def capture_frames(model, data, session, timestamp):
    frames = {"world": np.eye(4)}
    for kind, count, pairs in (
            ("body", model.nbody, ("xpos", "xmat")), ("site", model.nsite, ("site_xpos", "site_xmat")),
            ("camera", model.ncam, ("cam_xpos", "cam_xmat"))):
        xyz, rot = (getattr(data, n) for n in pairs)
        for i in range(count):
            name = getattr(model, kind)(i).name
            if name:
                rotation = rot[i].reshape(3, 3)
                frames[f"{kind}:{name}"] = transform(xyz[i], rotation @ OPTICAL if kind == "camera" else rotation)
    for index in range(model.njnt):
        name = model.joint(index).name
        if name:
            body = int(model.jnt_bodyid[index])
            # The joint origin follows xanchor. Its orientation is the actual child body frame.
            frames[f"joint:{name}"] = transform(data.xanchor[index], data.xmat[body])
    for value in frames.values():
        value.setflags(write=False)
    return FrameSnapshot(session, timestamp, MappingProxyType(frames))


def _marker(spec, name):
    body = spec.worldbody.add_body(name=name, mocap=True)
    body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0],
                  rgba=[.18, .72, 1., .85], contype=0, conaffinity=0)


def package_assets(path):
    """Collect relative MJCF includes and disk assets, retaining original XML bytes."""
    base = path.parent.resolve()
    documents, resource_paths = {}, []

    def visit(file):
        key = str(file.relative_to(base)).replace("\\", "/")
        if key in documents:
            return
        payload = file.read_bytes()
        documents[key] = payload
        xml = ET.fromstring(payload)
        for element in xml.iter():
            ref = element.get("file")
            if not ref:
                continue
            if element.tag == "include":
                local = Archive.asset(base, str((file.parent / ref).resolve()))
                visit(local)
            else:
                resource_paths.append((file.parent, element.tag, ref))
    visit(path.resolve())
    compiler = {}
    for name, payload in documents.items():
        node = ET.fromstring(payload).find("compiler")
        if node is not None:
            compiler.update(node.attrib)
    for parent, kind, value in resource_paths:
        directory = compiler.get("texturedir" if kind == "texture" else "meshdir",
                                 compiler.get("assetdir", ""))
        resolved = [(origin / directory / value).resolve() for origin in (base, parent)]
        file = next((f for f in resolved if f.is_file()), resolved[0])
        file = Archive.asset(base, str(file))
        documents[file.relative_to(base).as_posix()] = file.read_bytes()
    return documents


def import_model(path, archive):
    path = Path(path).resolve()
    if path.suffix.lower() == ".urdf":
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            from .backend.arm4_models import ARM4_DIR
            root = ARM4_DIR.parents[1]
            mesh_dir = path.parent / "meshes"
            if not mesh_dir.is_dir():
                mesh_dir = path.parent.parent / "meshes"
            output = Path(temp) / "converted"
            proc = subprocess.run([sys.executable, str(root / "converter/converter.py"), "--urdf",
                                   str(path), "--meshes", str(mesh_dir), "--output", str(output)],
                                  cwd=root, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace")
            if proc.returncode:
                raise ValueError(proc.stderr or proc.stdout)
            scene_path = output / "scene.xml"
            assets = package_assets(scene_path)
            assets[f"original/{path.name}"] = path.read_bytes()
            mj.MjModel.from_xml_path(str(scene_path))
            return archive.save("models", path.stem, {"entry": scene_path.name}, assets)
    if path.suffix.lower() != ".xml":
        raise ValueError("请选择 MJCF XML 或 URDF")
    assets = package_assets(path)
    mj.MjModel.from_xml_path(str(path))
    return archive.save("models", path.stem, {"entry": path.name}, assets)


def _assembly(config):
    if not isinstance(config, dict) or set(config) != {"torso", "arms"} or type(config["torso"]) is not bool:
        raise ValueError("装配需要 torso 布尔值和 arms 字段")
    if not isinstance(config["arms"], dict) or not set(config["arms"]) <= set(SIDES) or not config["arms"]:
        raise ValueError("装配须选择 left、right 或两侧")
    mounts, variants = {}, dict.fromkeys(SIDES)
    for side, fields in config["arms"].items():
        variant = fields["variant"]
        xyz = np.asarray(fields["xyz_m"], dtype=float)
        quat = np.asarray(fields["quaternion_wxyz"], dtype=float)
        if (variant not in VARIANTS or xyz.shape != (3,) or quat.shape != (4,)
                or not np.isfinite(xyz).all() or not np.isclose(np.linalg.norm(quat), 1.)):
            raise ValueError(f"{side} 型号、安装位置或四元数无效")
        mounts[side], variants[side] = (xyz, quat), variant
    return mounts, variants


def save_scene(identity, config, archive):
    if isinstance(config, dict) and "instances" in config:
        candidate = Scene("assembly-draft", archive, assembly_draft=config)
        return archive.save("scenes", identity, {"assembly": config,
                                                "component_versions": candidate.assembly.checksums})
    mounts, variants = _assembly(config)
    model, data = build_dual_arm(markers=True, mounts=mounts, variants=variants, torso=config["torso"])
    if model.njnt == 0:
        raise ValueError("装配没有关节")
    expected = {v: builtin_digest(v) for v in set(variants.values()) if v is not None}
    return archive.save("scenes", identity, {"assembly": config, "model_versions": expected,
                                            "torso": digest(SCENE.read_bytes())})


def builtin_digest(variant):
    hashes = {key: digest(payload) for key, payload in package_assets(arm4_path(variant)).items()}
    return digest(repr(sorted(hashes.items())).encode())


def _model_layers(name, archive):
    layers = []
    visited = set()
    while name.startswith("model:"):
        if name in visited or len(layers) >= 32:
            raise ValueError("模型配置版本引用循环或超过 32 层")
        visited.add(name)
        fields, _ = archive.load("models", name[6:])
        if "tcp_base" not in fields and "joint_base" not in fields:
            break
        if ("tcp_base" in fields) == ("joint_base" in fields):
            raise ValueError("模型配置层需要唯一的基础版本")
        layers.append(fields)
        name = fields.get("tcp_base", fields.get("joint_base"))
    return name, list(reversed(layers))


def save_tcp_model(name, version_id, entry, archive):
    candidate = Scene(name, archive, tcp_draft=entry)
    return archive.save("models", version_id, {"tcp_base": name, "base_hash": candidate.tcp_base_hash,
                                                "tcp": entry})


def save_joint_model(name, version_id, layout, archive):
    candidate = Scene(name, archive, joint_draft=layout)
    return archive.save("models", version_id, {"joint_base": name, "base_hash": candidate.tcp_base_hash,
                                                "joint_layout": layout})


class Scene:
    """model is compiled once. data owns actual state, preview/IK use separate MjData."""

    def __init__(self, name, archive=None, *, tcp_draft=None, joint_draft=None,
                 assembly_draft=None, component=False, h7_mount=False):
        archive = archive or Archive()
        self.name = name
        name, layers = _model_layers(name, archive)
        self.tcp_revision = any("tcp" in layer for layer in layers)
        self.builtin = name == "dual" or name in VARIANTS
        assembled = name.startswith("scene:")
        self.groups = SIDES if name == "dual" else ("arm",)
        self.model_ref = name
        self.assembly = None
        self.assembly_config = None
        fields = archive.load("scenes", name.removeprefix("scene:"))[0] if assembled else {}
        configuration = assembly_draft if assembly_draft is not None else fields.get("assembly")
        if isinstance(configuration, dict) and "instances" in configuration:
            self.assembly_config = configuration
            self.assembly = build_assembly(configuration, archive)
            if assembled and fields.get("component_versions") != self.assembly.checksums:
                raise ValueError("场景引用的组件模型或资源已变化")
            self.groups, spec = self.assembly.groups, self.assembly.spec
        elif assembled:
            config = fields["assembly"]
            mounts, variants = _assembly(config)
            if (fields["torso"] != digest(SCENE.read_bytes()) or any(
                    fields["model_versions"].get(v) != builtin_digest(v)
                    for v in set(variants.values()) if v is not None)):
                raise ValueError("场景引用的模型或躯干版本已变化")
            self.groups = tuple(side for side in SIDES if variants[side] is not None)
            spec = dual_arm_spec(markers=True, mounts=mounts, variants=variants, torso=config["torso"])
        elif name == "dual":
            spec = dual_arm_spec(STEREO_SCENE, markers=True)
            add_camera_housing(spec)
        else:
            if self.builtin:
                path = arm4_path(name, scene=not component)
                self.model_ref = f"{name}:{builtin_digest(name)}"
            elif name.startswith("model:"):
                fields, directory = archive.load("models", name.removeprefix("model:"))
                path = archive.asset(directory, fields["entry"])
            else:
                raise ValueError(f"场景不存在 {name}")
            spec = mj.MjSpec.from_file(str(path))
            if h7_mount and self.name == "arm4":
                base = spec.body("base_link")
                base.pos, base.quat = H7_MOUNT_POS, H7_MOUNT_QUAT
            if self.builtin and name in ("arm4_final", "arm4_final_gripper"):
                spec.body("joint7").add_site(name="gripper_tip", pos=FINGERTIP, size=[.004, 0, 0])
            if not component:
                _marker(spec, "arm_target")
        if name == "dual":
            hashes = {key: digest(payload) for key, payload in
                      package_assets(arm4_path("arm4_final_gripper", scene=False)).items()}
            hashes["torso"] = digest(SCENE.read_bytes())
            self.model_ref = f"dual:{digest(repr(sorted(hashes.items())).encode())}"
        self.tcp_base_hash = self.model_ref
        if layers and any(layer["base_hash"] != self.tcp_base_hash for layer in layers):
            raise ValueError("配置版本引用的原始模型内容已变化")
        if layers:
            self.model_ref = self.name
        model = self.model = spec.compile()
        members = self.assembly.member_groups if self.assembly else None
        native_groups = self.groups
        self.native_registry = JointRegistry(model, native_groups, self.builtin, members)
        self.registry = self.native_registry
        if joint_draft is not None:
            layers.append({"joint_layout": joint_draft})
        if tcp_draft is not None:
            layers.append({"tcp": tcp_draft})
        self.joint_layout = next((layer["joint_layout"] for layer in reversed(layers) if "joint_layout" in layer), None)
        overrides = self._apply_model_layers(spec, layers, native_groups, members)
        self.markers = {group: f"{group}_target" for group in native_groups}
        if self.joint_layout is not None and not component:
            for group in (group for group in self.groups if group not in self.markers):
                self.markers[group] = f"__workbench_group_target__/{group}"
                _marker(spec, self.markers[group])
        self.inactive_markers = {marker for group, marker in self.markers.items() if group not in self.groups}
        self.preview_tcp = (
            tcp_draft["group"], f'site:workbench_tcp_{tcp_draft["group"]}_{tcp_draft["id"]}', tcp_draft["anchor"]
        ) if tcp_draft is not None else None
        self.preview_mount = None
        if layers:
            model = self.model = spec.compile()
            self.native_registry = JointRegistry(model, native_groups, self.builtin, members)
            self.registry = self.native_registry
            if self.joint_layout is not None:
                self.registry = JointRegistry(model, native_groups, self.builtin, members)
                self.groups = self.registry.configure(self.joint_layout)
        if component:
            self.spec = spec
        self.data = mj.MjData(model)
        self.stereo_mocap = int(model.body(BALL_BODY).mocapid[0]) if name == "dual" else None
        self.axes = {g: self.registry.group(g) for g in self.groups}
        self.tcps = {}
        self.default_q = model.qpos0.copy()
        preferred_by_group = {}
        for group in native_groups:
            prefix = group + "_" if group != "arm" else ""
            preferred = (f"site:{prefix}gripper_tip", f"site:{prefix}gripper_reference",
                         f"body:{prefix}joint7") if self.builtin or assembled else ()
            if self.assembly:
                preferred = (tuple(self.assembly.tcp_keys.get(group, ())) +
                             (f"site:{group}/gripper_tip", f"site:{group}/gripper_reference", f"body:{group}/joint7"))
                if not self.native_registry.group(group):
                    raise ValueError(f"{group} 没有识别到可控制的旋转关节")
            preferred_by_group[group] = preferred
            if group in HOME_BY_SIDE:
                for j in self.native_registry.group(group):
                    if j.motor is not None:
                        self.default_q[j.qpos] = np.clip(HOME_BY_SIDE[group][j.motor], j.lower, j.upper)
        for group in self.groups:
            preferred = preferred_by_group.get(group, ())
            custom, default = overrides.get(group, ((), None))
            ordered = (*((default,) if default else ()), *preferred, *custom)
            if self.joint_layout is not None:
                ordered += tuple(key for keys in preferred_by_group.values() for key in keys)
                ordered += tuple(key for keys, _ in overrides.values() for key in keys)
                ordered = tuple(key for key in ordered if self.frame_exists(key) and any(
                    j.group == group and j.spatial for j in self.joint_dependencies(key)))
            self.tcps[group] = tuple(dict.fromkeys(key for key in ordered if self.frame_exists(key)))
        if self.assembly:
            by_name = {j.key: j for j in self.registry.joints}
            for key, angle in self.assembly.home.items():
                joint = by_name.get(key)
                if joint is None or joint.actuator < 0 or not joint.lower <= angle <= joint.upper:
                    raise ValueError(f"关节 {key} 的装配初始角超限或无法控制")
                self.default_q[joint.qpos] = angle
            for group, keys in self.assembly.tcp_keys.items():
                for key in keys:
                    if not self.frame_exists(key) or not any(
                            self.native_registry.joints[j.id].group == group and j.actuator >= 0
                            for j in self.joint_dependencies(key)):
                        raise ValueError(f"TCP {key} 需要属于 {group} 的运动链")
        self.data.qpos[:] = self.default_q
        self.set_control(self.data, self.default_q)
        mj.mj_forward(model, self.data)
        self.collision_pairs = self._collision_pairs()
        if self.assembly:
            self._check_assembly_contacts()

    def frame_body(self, key):
        kind, _, name = key.partition(":")
        if kind == "site":
            return int(self.model.site_bodyid[self.model.site(name).id])
        if kind == "body":
            return self.model.body(name).id
        raise ValueError("TCP 锚点必须是刚体或站点")

    def joint_dependencies(self, key):
        m = self.model
        body = self.frame_body(key)
        chain = set()
        while body:
            chain.add(body)
            body = int(m.body_parentid[body])
        return tuple(j for j in self.registry.joints if int(m.jnt_bodyid[j.id]) in chain)

    def tcp_candidates(self, group):
        m = self.model
        if group not in self.groups:
            return ()
        result = []
        for kind, count in (("body", m.nbody), ("site", m.nsite)):
            for index in range(count):
                name = getattr(m, kind)(index).name
                if not name or name.startswith("workbench_tcp_"):
                    continue
                key = f"{kind}:{name}"
                if any(j.group == group and j.actuator >= 0 for j in self.joint_dependencies(key)):
                    result.append(key)
        return tuple(result)

    def hardware_tcps(self, group):
        if self.tcp_revision or self.assembly or self.joint_layout is not None:
            return ()
        return tuple(key for key in self.tcps[group] if
                     all(j.group == group and j.motor is not None for j in self.joint_dependencies(key)))

    def _apply_model_layers(self, spec, layers, native_groups, members):
        m = self.model
        configured, defaults = {}, {}
        for layer in layers:
            if "joint_layout" in layer:
                self.registry = JointRegistry(m, native_groups, self.builtin, members)
                self.groups = self.registry.configure(layer["joint_layout"])
                continue
            entry = layer["tcp"]
            if not isinstance(entry, dict) or set(entry) != {"group", "id", "anchor", "xyz_m",
                                                       "quaternion_wxyz", "default"}:
                raise ValueError("TCP 定义字段不完整")
            group, name, anchor = entry["group"], identifier(entry["id"]), entry["anchor"]
            position = np.asarray(entry["xyz_m"], dtype=float)
            quat = np.asarray(entry["quaternion_wxyz"], dtype=float)
            if (position.shape != (3,) or not np.isfinite(position).all()
                    or quat.shape != (4,) or not np.isfinite(quat).all()
                    or not np.isclose(np.linalg.norm(quat), 1., atol=1e-8, rtol=0.)
                    or type(entry["default"]) is not bool):
                raise ValueError("TCP 需要有限局部 XYZ、单位四元数及默认标志")
            if anchor not in self.tcp_candidates(group):
                raise ValueError(f"TCP 锚点 {anchor} 不属于当前控制组或并非原始模型站点")
            runtime_name = f"workbench_tcp_{group}_{name}"
            configured.setdefault(group, {})[runtime_name] = (anchor, position, quat)
            site_key = f"site:{runtime_name}"
            if entry["default"]:
                defaults[group] = site_key
            elif defaults.get(group) == site_key:
                del defaults[group]
        for group, definitions in configured.items():
            for name, (anchor, position, quat) in definitions.items():
                if self.frame_exists(f"site:{name}"):
                    raise ValueError(f"TCP 站点与现有模型名称冲突 {name}")
                body = m.body(self.frame_body(anchor)).name
                if not body:
                    raise ValueError("TCP 锚点所属刚体必须有名称")
                if anchor.startswith("site:"):
                    site = m.site(anchor[5:]).id
                    rotation, combined = np.empty(9), np.empty(4)
                    mj.mju_quat2Mat(rotation, m.site_quat[site])
                    position = m.site_pos[site] + rotation.reshape(3, 3) @ position
                    mj.mju_mulQuat(combined, m.site_quat[site], quat)
                    quat = combined
                spec.body(body).add_site(name=name, pos=position, quat=quat, size=[.004, 0, 0],
                                         rgba=[.85, .32, .12, 1])
        return {group: (tuple(f"site:{name}" for name in names), defaults.get(group))
                for group, names in configured.items()}

    def frame_exists(self, key):
        kind, _, name = key.partition(":")
        types = {"site": mj.mjtObj.mjOBJ_SITE, "body": mj.mjtObj.mjOBJ_BODY,
                 "camera": mj.mjtObj.mjOBJ_CAMERA}
        return kind in types and mj.mj_name2id(self.model, types[kind], name) >= 0

    def marker(self, group):
        return int(self.model.body(self.markers[group]).mocapid[0])

    def pose(self, data, key):
        if key == "world":
            return np.eye(4)
        kind, name = key.split(":", 1)
        if kind not in ("site", "body"):
            raise ValueError("TCP 必须引用 site 或 body")
        entity = getattr(data, kind)(name)
        return transform(entity.xpos, entity.xmat)

    def set_control(self, data, qpos):
        for j in self.registry.joints:
            if j.actuator >= 0:
                data.ctrl[j.actuator] = j.gear*qpos[j.qpos]

    def compensate(self, data):
        data.qfrc_applied[:] = 0
        for j in self.registry.joints:
            if j.actuator >= 0 and self.model.body_gravcomp[self.model.jnt_bodyid[j.id]] == 0:
                data.qfrc_applied[j.dof] = data.qfrc_bias[j.dof]

    def _collision_pairs(self):
        m = self.model
        robot = {int(m.jnt_bodyid[j.id]): j.group for j in self.registry.joints if j.actuator >= 0}
        allowed = self._allowed_contacts() if self.assembly else set()
        instances = [m.geom(i).name.partition("/")[0] for i in range(m.ngeom)] if self.assembly else ()
        markers = {m.body(name).id for name in self.markers.values()} if self.assembly else set()
        pairs = []
        for a, b in combinations(range(m.ngeom), 2):
            if self.stereo_mocap is not None and CAMERA_HOUSING_GROUP in (m.geom_group[a], m.geom_group[b]):
                continue
            x, y = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if x == y or (a, b) in allowed:
                continue
            adjacent = m.body_parentid[x] == y or m.body_parentid[y] == x
            if self.assembly:
                if instances[a] == instances[b] and (adjacent or m.body_weldid[x] == m.body_weldid[y]):
                    continue
            elif adjacent or (x not in robot and y not in robot):
                continue
            if self.assembly and (x in markers or y in markers):
                continue
            if not self.assembly and any("target" in m.body(i).name or m.body_mocapid[i] >= 0 for i in (x, y)):
                continue
            if any(m.geom_type[i] in (mj.mjtGeom.mjGEOM_HFIELD, mj.mjtGeom.mjGEOM_SDF)
                   for i in (a, b)):
                continue
            pairs.append((a, b))
        return np.asarray(pairs, dtype=int).reshape(-1, 2)

    def _allowed_contacts(self):
        model, parents = self.model, self.assembly.parents
        pairs = set()
        for left, right in self.assembly.allowed_contacts:
            a = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, left)
            b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, right)
            first, second = left.partition("/")[0], right.partition("/")[0]
            if (a < 0 or b < 0 or not (parents.get(first) == second or parents.get(second) == first)
                    or model.body_weldid[model.geom_bodyid[a]] != model.body_weldid[model.geom_bodyid[b]]):
                raise ValueError(f"允许接触只适用于同一刚性支路的直接安装父子几何体 {left} / {right}")
            pairs.add(tuple(sorted((a, b))))
        return pairs

    def _check_assembly_contacts(self):
        hit = self._first_collision(self.data, -PENETRATION_TOLERANCE)
        if hit:
            a, b, distance = hit
            raise ValueError(f"初始几何穿透 {self.model.geom(a).name} / {self.model.geom(b).name} "
                             f"（{distance*1000:.1f} mm）")
        # Initial validation includes two fixed components. During motion only
        # pairs on different rigid roots can change their mutual distance.
        m, pairs = self.model, self.collision_pairs
        roots = m.body_weldid[m.geom_bodyid[pairs]]
        self.collision_pairs = pairs[roots[:, 0] != roots[:, 1]]

    def _first_collision(self, data, threshold, pairs=None):
        m = self.model
        pairs = self.collision_pairs if pairs is None else pairs
        if not len(pairs):
            return None
        a, b = pairs.T
        diff = data.geom_xpos[a] - data.geom_xpos[b]
        reach = m.geom_rbound[a] + m.geom_rbound[b] + GEOMETRY_MARGIN
        plane = ((m.geom_type[a] == mj.mjtGeom.mjGEOM_PLANE)
                 | (m.geom_type[b] == mj.mjtGeom.mjGEOM_PLANE))
        near = plane | (np.einsum("ij,ij->i", diff, diff) <= reach**2)
        for i, j in pairs[near]:
            distance = mj.mj_geomDistance(m, data, int(i), int(j), GEOMETRY_MARGIN, None)
            if distance < threshold:
                return int(i), int(j), distance
        return None

    def collision(self, data, *, pairs=None):
        """Check geometry against the default or explicitly supplied collision pairs."""
        return self._first_collision(data, GEOMETRY_MARGIN, pairs) is not None
