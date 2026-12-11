"""Legacy JSON calibration decoder used for migration only."""
from dataclasses import dataclass, replace
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .dm_motor_serial import JOINT_COUNT
from .dual_arm_model import SIDES

IDENTITY = {"zero_deg": 0., "direction": 1., "ratio": 1.}

@dataclass(frozen=True)
class MotorCalibration:
    """port is one COM endpoint. The five arrays are J1–J7 in firmware order.
    zero_deg, direction and ratio map model angles to absolute motor angles.
    min_deg/max_deg are measured bounds in the motor coordinates.
    """

    port: str | None
    zero_deg: np.ndarray
    direction: np.ndarray
    ratio: np.ndarray
    min_deg: np.ndarray | None
    max_deg: np.ndarray | None

    @classmethod
    def load(cls, path):
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict) or not document or not document.keys() <= set(SIDES):
            raise ValueError("配置需包含 left 和/或 right")
        result = {}
        for side, row in document.items():
            try:
                port = row.get("port")
                if port is not None:
                    port = port.strip().upper()
                if port and port != "COMX" and not re.fullmatch(r"COM[1-9][0-9]*", port):
                    raise ValueError("串口应为 COM 端口")
                if port in ("", "COMX"):
                    port = None
                zero, direction, ratio = (
                    cls._angles(row.get(key, [default] * JOINT_COUNT)) for key, default in IDENTITY.items()
                )
                if not np.all(np.isin(direction, [-1, 1])) or np.any(ratio <= 0):
                    raise ValueError("direction 须为 ±1，ratio 须为正")
                lower, upper = row.get("min_deg"), row.get("max_deg")
                lower, upper = cls.parse_limits(lower, upper)
                result[side] = cls(port, zero, direction, ratio, lower, upper)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{side} 实机标定错误 ({exc})") from exc
        configured_ports = [c.port for c in result.values() if c.port]
        if len(set(configured_ports)) != len(configured_ports):
            raise ValueError("左右臂须使用不同的 COM 端口")
        return result

    @staticmethod
    def _angles(values):
        angles = np.asarray(values, dtype=float)
        if angles.shape != (JOINT_COUNT,) or not np.all(np.isfinite(angles)):
            raise ValueError("标定参数每项须包含七个有限数")
        return angles

    @staticmethod
    def parse_limits(lower, upper):
        if lower is None and upper is None:
            return None, None
        if not all(isinstance(values, list) and len(values) == JOINT_COUNT for values in (lower, upper)):
            raise ValueError("min_deg 和 max_deg 须各有七项")
        lows, highs = [], []
        for index, (lo, hi) in enumerate(zip(lower, upper), 1):
            if lo is None and hi is None:
                lows.append(np.nan)
                highs.append(np.nan)
                continue
            if lo is None or hi is None or not np.isfinite([float(lo), float(hi)]).all() or float(lo) >= float(hi):
                raise ValueError(f"J{index} 的 min_deg 和 max_deg 须成对填写，且下限小于上限")
            lows.append(float(lo))
            highs.append(float(hi))
        return np.array(lows), np.array(highs)

    def save(self, path, side):
        """Atomically update one arm, preserving the other arm's existing values."""
        path = Path(path)
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        row = doc[side]
        row.update(zero_deg=self.zero_deg.tolist(), direction=self.direction.tolist(), ratio=self.ratio.tolist())
        for key in ("min_deg", "max_deg"):
            limits = getattr(self, key)
            row[key] = None if limits is None else [float(v) if np.isfinite(v) else None for v in limits]
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temp = Path(handle.name)
                json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            self.load(temp)
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def has_limits(self, joint):
        return self.min_deg is not None and np.isfinite(self.min_deg[joint])

    def require_limits(self, joint=None):
        axes = range(JOINT_COUNT) if joint is None else (joint,)
        missing = [f"J{i + 1}" for i in axes if not self.has_limits(i)]
        if missing:
            raise ValueError(f"请在「零位与行程」填写 {'、'.join(missing)} 的 min_deg 和 max_deg")

    def to_model(self, motor_deg, joint=None):
        index = slice(None) if joint is None else joint
        return np.deg2rad((motor_deg - self.zero_deg[index]) / (self.direction[index] * self.ratio[index]))

    def to_motor(self, q, joint=None):
        index = slice(None) if joint is None else joint
        return self.zero_deg[index] + self.direction[index] * self.ratio[index] * np.rad2deg(q)

    def model_limits(self, limits):
        lower, upper = limits
        if self.min_deg is None:
            return lower, upper
        a = self.to_model(self.min_deg)
        b = self.to_model(self.max_deg)
        return np.fmax(lower, np.minimum(a, b)), np.fmin(upper, np.maximum(a, b))

    def check_motor(self, position, joint=None):
        self.require_limits(joint)
        lower, upper = self.min_deg, self.max_deg
        if joint is not None:
            lower, upper = lower[joint], upper[joint]
        invalid = ~np.isfinite(position) | (position < lower) | (position > upper)
        if np.any(invalid):
            axes = np.flatnonzero(invalid)
            labels = "、".join(f"J{i + 1}" for i in axes) if joint is None else f"J{joint + 1}"
            raise ValueError(f"{labels} 位置超过实机标定行程")

    def encode_motor(self, value, joint=None):
        index = slice(None) if joint is None else joint
        lower, upper = self.min_deg[index], self.max_deg[index]
        encoded = np.asarray(value, dtype=np.float32)
        encoded = np.where(encoded < lower, np.nextafter(encoded, np.float32(np.inf)), encoded)
        encoded = np.where(encoded > upper, np.nextafter(encoded, np.float32(-np.inf)), encoded)
        self.check_motor(encoded, joint)
        return encoded
