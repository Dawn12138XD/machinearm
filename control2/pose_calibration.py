"""calibration_app.py + h7_link.py -> CalibrationFile -> JSON / angle queries.

Axis defines the model limits in degrees. Mapping holds the paired reference,
direction and ratio. MotorLimits keeps optional raw endpoints and model margin.
CalibrationFile binds both independently versioned sections to a specific scene.
"""
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path

from control_arm.backend.dm_motor_serial import JOINT_COUNT
from control_arm.backend.dm_motor_serial.h7 import MOTOR_POSITION_MAX
from control_arm.records import atomic_write, digest

SCHEMA = 1


def number(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class Axis:
    minimum: float
    maximum: float

    def __post_init__(self):
        if not (number(self.minimum) and number(self.maximum) and self.minimum < self.maximum):
            raise ValueError("模型关节必须有有效的角度范围")


@dataclass(frozen=True)
class Mapping:
    q0: float
    m0: float
    direction: int
    ratio: float = 1.
    verified: bool = False

    def __post_init__(self):
        if (not all(map(number, (self.q0, self.m0, self.ratio)))
                or abs(self.m0) > MOTOR_POSITION_MAX or self.ratio <= 0
                or type(self.direction) is not int or self.direction not in (-1, 1)
                or type(self.verified) is not bool):
            raise ValueError("映射需要有效参考角、±1 方向及正倍率")

    def to_model(self, motor):
        return self._finite(self.q0 + (self._finite(motor) - self.m0) / (self.direction * self.ratio))

    def to_motor(self, model):
        return self._finite(self.m0 + self.direction * self.ratio * (self._finite(model) - self.q0))

    @staticmethod
    def _finite(angle):
        if not number(angle):
            raise ValueError("角度或换算结果超出数值范围")
        return angle


@dataclass(frozen=True)
class MotorLimits:
    min: float | None = None
    max: float | None = None
    margin: float | None = None

    def __post_init__(self):
        if any(x is not None and (not number(x) or abs(x) > MOTOR_POSITION_MAX)
               for x in (self.min, self.max)):
            raise ValueError(f"电机限位须在 ±{MOTOR_POSITION_MAX:.3f}° 内")
        if self.min is not None and self.max is not None and self.min >= self.max:
            raise ValueError("最小限位须小于最大限位")
        if self.margin is not None and (not number(self.margin) or self.margin < 0):
            raise ValueError("模型侧安全余量须为非负数")


class CalibrationFile:
    """Read, calculate and save without opening the viewport or the serial port."""

    def __init__(self, path, scene_id, model_version, axes):
        self.path = Path(path)
        self.scene_id, self.model_version = scene_id, model_version
        self.axes = axes
        self.arms = self._read()

    @classmethod
    def for_scene(cls, directory, scene_id, model_version, axes):
        key = digest(f"{scene_id}\n{model_version}".encode())
        return cls(Path(directory) / f"{key}.json", scene_id, model_version, axes)

    @classmethod
    def load(cls, path):
        """Load a saved file for consumers that do not own a MuJoCo scene."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        axes = {arm: {key: Axis(**values["model_limits"]) for key, values in data["joints"].items()}
                for arm, data in raw["arms"].items()}
        return cls(path, raw["scene_id"], raw["model_version"], axes)

    def _read(self):
        if not self.path.exists():
            return {arm: {"mapping": None, "limits": None} for arm in self.axes}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if ((raw["schema_version"], raw["scene_id"], raw["model_version"], raw["angle_unit"])
                != (SCHEMA, self.scene_id, self.model_version, "deg")
                or self.axes.keys() != raw["arms"].keys()):
            raise ValueError("标定档案与当前场景或模型版本不符")
        arms = {}
        owners = {}
        for arm, data in raw["arms"].items():
            if {key: Axis(**row["model_limits"]) for key, row in data["joints"].items()} != self.axes[arm]:
                raise ValueError(f"{arm} 的标定档案与模型关节不符")
            arms[arm] = {}
            for kind, cls in (("mapping", Mapping), ("limits", MotorLimits)):
                meta = data[kind]
                field = "mapping" if kind == "mapping" else "motor_limits"
                rows = {key: (row[kind + "_motor_id"], cls(**row[field]))
                        for key, row in data["joints"].items() if row[field] is not None}
                if meta is None:
                    if rows:
                        raise ValueError("标定数据缺少板卡身份")
                    arms[arm][kind] = None
                    continue
                self._validate(arm, kind, meta["device_id"], rows)
                device = meta["device_id"]
                if owners.setdefault(device, arm) != arm:
                    raise ValueError("同一板卡不能绑定到多个机械臂")
                revision = meta["revision"]
                if type(revision) is not int or revision < 1:
                    raise ValueError("标定版本号无效")
                arms[arm][kind] = (meta["device_id"], revision, rows)
        return arms

    def _validate(self, arm, kind, device, rows):
        if not isinstance(device, str) or not device.strip():
            raise ValueError("需要可识别的板卡身份")
        motors = set()
        cls = {"mapping": Mapping, "limits": MotorLimits}[kind]
        for key, (motor, value) in rows.items():
            axis = self.axes[arm].get(key)
            if axis is None or type(motor) is not int or not 1 <= motor <= JOINT_COUNT or motor in motors:
                raise ValueError(f"{key} 的电机 ID 无效或重复")
            motors.add(motor)
            if not isinstance(value, cls):
                raise ValueError(f"{key} 的标定记录类型错误")
            if kind == "mapping" and not axis.minimum <= value.q0 <= axis.maximum:
                raise ValueError(f"{key} 的仿真参考角超出模型范围")

    def save(self, arm, kind, device, rows):
        from PySide6.QtCore import QLockFile

        self._validate(arm, kind, device, rows)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.path) + ".lock")
        if not lock.tryLock(0):
            raise ValueError("另一个标定进程正在保存，请重试")
        try:
            arms = self._read()
            for other, sections in arms.items():
                if other != arm and any(s and s[0] == device for s in sections.values()):
                    raise ValueError(f"该板卡已绑定到 {other}，请连接对应机械臂的板卡")
            previous = arms[arm][kind]
            if previous != self.arms[arm][kind]:
                raise ValueError("此标定已在另一个窗口更新，请重新打开应用后编辑")
            arms[arm][kind] = (device, previous[1] + 1 if previous else 1, dict(rows))
            data = self._export(arms)
            atomic_write(self.path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
            self.arms[arm][kind] = arms[arm][kind]
        finally:
            lock.unlock()

    def _export(self, arms):
        result = {"schema_version": SCHEMA, "scene_id": self.scene_id,
                  "model_version": self.model_version, "angle_unit": "deg", "arms": {}}
        for arm, axes in self.axes.items():
            mapping, limits = arms[arm]["mapping"], arms[arm]["limits"]
            data = result["arms"][arm] = {"joints": {}}
            for kind, section in arms[arm].items():
                data[kind] = {"device_id": section[0], "revision": section[1]} if section else None
            for key, axis in axes.items():
                m_id, m = mapping[2].get(key, (None, None)) if mapping else (None, None)
                l_id, l = limits[2].get(key, (None, None)) if limits else (None, None)
                data["joints"][key] = {"model_limits": asdict(axis),
                                       "mapping_motor_id": m_id, "mapping": asdict(m) if m else None,
                                       "limits_motor_id": l_id, **self._limits(arms, arm, key)}
        return result

    def _mapping(self, arm, joint, device_id):
        section = self.arms[arm]["mapping"]
        if section and section[0] == device_id and joint in section[2]:
            return section[2][joint][1]
        raise ValueError("该设备和关节没有匹配的映射")

    def motor_to_model(self, arm, joint, motor_deg, *, device_id):
        return self._mapping(arm, joint, device_id).to_model(motor_deg)

    def model_to_motor(self, arm, joint, model_deg, *, device_id):
        return self._mapping(arm, joint, device_id).to_motor(model_deg)

    def get_joint_limits(self, arm, joint, *, device_id):
        limits = self.arms[arm]["limits"]
        if not limits or limits[0] != device_id:
            raise ValueError("该设备和关节没有匹配的限幅档案")
        return self._limits(self.arms, arm, joint)

    def _limits(self, arms, arm, joint):
        axis = self.axes[arm][joint]
        refs, raw = arms[arm]["mapping"], arms[arm]["limits"]
        motor, limits = raw[2].get(joint, (None, None)) if raw else (None, None)
        mapped = effective = None
        if limits and limits.min is not None and limits.max is not None and refs and refs[0] == raw[0]:
            ref_motor, ref = refs[2].get(joint, (None, None))
            if ref and ref_motor == motor:
                lo, hi = sorted((ref.to_model(limits.min), ref.to_model(limits.max)))
                mapped = {"min": lo, "max": hi}
                if ref.verified and limits.margin is not None:
                    lo, hi = max(axis.minimum, lo + limits.margin), min(axis.maximum, hi - limits.margin)
                    if lo < hi and lo <= ref.q0 <= hi:
                        effective = {"min": lo, "max": hi}
        return {"motor_limits": asdict(limits) if limits else None, "mapped_model_limits": mapped,
                "effective_control_limits": effective}
