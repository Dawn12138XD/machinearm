"""Actual/reference state + goal + limits -> synchronized quintic -> q/v/a.

Reference: SI-unit vectors. Quintic: normalized coefficients and common duration.
plan: searches bounded durations, testing analytic extrema and optional geometry.
Parameters: MIN_TIME=.12 s, MAX_TIME=30 s, COLLISION_STEP=.025 rad (sampling).
"""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import polynomial as poly

MIN_TIME = .12
MAX_TIME = 30.
COLLISION_STEP = .025


@dataclass(frozen=True)
class Reference:
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray

    @classmethod
    def stationary(cls, q):
        q = np.asarray(q, dtype=float).copy()
        return cls(q, np.zeros_like(q), np.zeros_like(q))


@dataclass(frozen=True)
class Quintic:
    coefficients: np.ndarray
    duration: float

    def sample(self, t):
        u = np.clip(t / self.duration, 0, 1)
        c = self.coefficients
        return Reference(poly.polyval(u, c), poly.polyval(u, poly.polyder(c)) / self.duration,
                         poly.polyval(u, poly.polyder(c, 2)) / self.duration**2)


def _polynomial(start, goal, duration):
    t = duration
    c0, c1, c2 = start.q, start.v*t, start.a*t*t/2
    residual = goal - c0 - c1 - c2
    velocity = -c1 - 2*c2
    acceleration = -2*c2
    return Quintic(np.stack((c0, c1, c2, 10*residual - 4*velocity + acceleration/2,
                             -15*residual + 7*velocity - acceleration,
                             6*residual - 3*velocity + acceleration/2)), t)


def _bounds(curve, order):
    coeff = poly.polyder(curve.coefficients, order) / curve.duration**order
    extrema = []
    for axis in coeff.T:
        roots = poly.polyroots(poly.polyder(axis))
        points = [0., 1., *(r.real for r in roots if abs(r.imag) < 1e-8 and 0 < r.real < 1)]
        values = poly.polyval(points, axis)
        extrema.append((min(values), max(values)))
    return np.asarray(extrema).T


def plan(start, goal, lower, upper, velocity, acceleration, jerk, collision=None):
    goal, lower, upper, velocity, acceleration, jerk = np.broadcast_arrays(
        goal, lower, upper, velocity, acceleration, jerk)
    if (goal.ndim != 1 or any(a.shape != goal.shape for a in (start.q, start.v, start.a))
            or not all(np.isfinite(x).all() for x in
                       (goal, lower, upper, velocity, acceleration, jerk, start.q, start.v, start.a))
            or np.any(lower > upper) or np.any(goal < lower) or np.any(goal > upper)
            or np.any(start.q < lower) or np.any(start.q > upper)
            or np.any(velocity <= 0) or np.any(acceleration <= 0) or np.any(jerk <= 0)):
        raise ValueError("规划输入无效或位置超限")
    delta = abs(goal - start.q)
    if not (np.any(start.v) or np.any(start.a)):
        first = max(MIN_TIME, np.max(1.875*delta/velocity),
                    np.max(np.sqrt(10*delta/(np.sqrt(3)*acceleration))),
                    np.max(np.cbrt(60*delta/jerk)))
        durations = (first,) if first <= MAX_TIME else ()
    else:
        durations = np.geomspace(MIN_TIME, MAX_TIME, 68)
    for duration in durations:
        curve = _polynomial(start, goal, duration)
        minima, maxima = _bounds(curve, 0)
        if np.any(minima < lower-1e-8) or np.any(maxima > upper+1e-8):
            continue
        for order, limit in ((1, velocity), (2, acceleration), (3, jerk)):
            if np.any(np.abs(_bounds(curve, order)) > limit+1e-8):
                break
        else:
            if collision:
                peak_speed = np.max(np.abs(_bounds(curve, 1)))
                steps = max(1, int(np.ceil(duration*peak_speed/COLLISION_STEP)))
                if any(collision(curve.sample(t).q) for t in np.linspace(0, duration, steps+1)):
                    raise ValueError("候选轨迹存在碰撞或间距不足")
            return curve
    raise ValueError("无法在位置、速度、加速度及 jerk 约束内完成平滑规划")
