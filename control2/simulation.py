"""Pure MuJoCo tracking for the Control2 spatial page, with no device dependencies."""
import mujoco as mj
import numpy as np

from control_arm.trajectory import Reference, plan

SIM_SPEED, SIM_ACCEL, SIM_JERK = 1.5, 4., 24.  # rad/s, rad/s², rad/s³


class Simulation:
    """Own the physical state and advance bounded references using model actuators."""

    def __init__(self, scene, calibration):
        self.scene = scene
        model = scene.model
        self.data = mj.MjData(model)
        self.collision_data = mj.MjData(model)
        self.data.qpos[:] = scene.default_q
        self.reference = self.data.qpos.copy()
        self.bounds = {}
        self.curve = self.indices = None
        self.started = 0.
        if not np.isfinite(model.opt.timestep) or model.opt.timestep <= 0:
            raise ValueError("仿真步长无效")
        for group, joints in scene.axes.items():
            limits = calibration.arms[group]["limits"]
            for joint in joints:
                if joint.actuator < 0 or not np.isfinite(joint.gear) or joint.gear == 0:
                    raise ValueError(f"{joint.key} 缺少有效仿真执行器")
                actuator = joint.actuator
                if model.actuator_biasprm[actuator, 1] >= 0:
                    raise ValueError(f"{joint.key} 缺少位置伺服")
                lo, hi = model.jnt_range[joint.id]
                if model.actuator_ctrllimited[actuator]:
                    a, b = sorted(model.actuator_ctrlrange[actuator] / joint.gear)
                    lo, hi = max(lo, a), min(hi, b)
                if limits and joint.key in limits[2]:
                    details = calibration.get_joint_limits(group, joint.key, device_id=limits[0])
                    effective = details["effective_control_limits"]
                    mapping = calibration.arms[group]["mapping"]
                    row = mapping[2].get(joint.key) if mapping else None
                    if (details["mapped_model_limits"] and row and row[1].verified
                            and details["motor_limits"]["margin"] is not None and effective is None):
                        raise ValueError(f"{joint.key} 已标定限幅无有效区间")
                    if effective:
                        a, b = np.radians([effective["min"], effective["max"]])
                        lo, hi = max(lo, a), min(hi, b)
                if not model.jnt_limited[joint.id] or not np.isfinite([lo, hi]).all() or lo >= hi:
                    raise ValueError(f"{joint.key} 仿真限幅无效")
                self.bounds[joint.key] = (lo, hi)
        mj.mj_forward(model, self.data)

    def submit(self, axes, angles, collision):
        """Plan from actual radians and rad/s. Collision samples are joint radians."""
        indices = [j.qpos for j in axes]
        lower, upper = np.array([self.bounds[j.key] for j in axes]).T
        start = Reference(self.data.qpos[indices].copy(),
                          self.data.qvel[[j.dof for j in axes]].copy(), np.zeros(len(axes)))
        if self.curve is not None:
            start = self.curve.sample(min(self.curve.duration, self.data.time - self.started))
        self.curve = plan(start, angles, lower, upper, SIM_SPEED, SIM_ACCEL, SIM_JERK,
                          collision=collision)
        self.indices = indices
        self.started = self.data.time

    def hold(self):
        """Cancel the curve and hold the current measured pose within actuator limits."""
        self.curve = None
        self.reference[:] = self.data.qpos
        for joints in self.scene.axes.values():
            for joint in joints:
                self.reference[joint.qpos] = np.clip(self.reference[joint.qpos], *self.bounds[joint.key])

    def step(self, seconds):
        """Advance physics by approximately seconds, applying position servo and gravity compensation."""
        model, data = self.scene.model, self.data
        dt = model.opt.timestep
        for _ in range(max(1, round(seconds / dt))):
            if self.curve is not None:
                elapsed = min(self.curve.duration, data.time + dt - self.started)
                self.reference[self.indices] = self.curve.sample(elapsed).q
                if elapsed >= self.curve.duration:
                    self.curve = None
            self.scene.set_control(data, self.reference)
            self.scene.compensate(data)
            before = data.time
            mj.mj_step(model, data)
            if (data.time <= before or not np.isfinite(data.qpos).all()
                    or not np.isfinite(data.qvel).all()):
                raise ValueError("MuJoCo 物理状态无效")
        mj.mj_forward(model, data)

    def collides(self):
        """Check the physical pose with independent kinematic data."""
        self.collision_data.qpos[:] = self.data.qpos
        mj.mj_kinematics(self.scene.model, self.collision_data)
        return self.scene.collision(self.collision_data)
