import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from struct import pack
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from control_arm.backend.dm_motor_serial import ACK, ALL_STATE, DmMotorSerial, STATE_RECORD
from control_arm.hardware import (GUARDED_ENABLE, GUARDED_HOLD, GUARDED_POSITION, GUARDED_ZERO,
                                 QUERY_TIMED, TIMED_STATE, Calibration, SerialArm)
from control_arm.model import Scene, capture_frames, import_model, save_joint_model, save_scene, save_tcp_model
from control_arm.policy import load_policy
from control_arm.records import Archive, Telemetry
from control_arm.runtime import Runtime, Worker
from control_arm.spatial import IKJob, Target, Targets, solve
from control_arm.trajectory import Reference, plan


def wait_for(test, timeout=2.5):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(.01)
    return False


class FirmwareLoop(DmMotorSerial):
    """Deterministic 0x84 and ACK fixture. No physical serial traffic."""
    instances = []

    def __init__(self, port):
        self.pending = []
        self.sent = []
        self.age = 3
        self.raw = np.zeros(7)
        self.enabled = [0]*7
        self.closed = False
        self.instances.append(self)

    def close(self):
        self.closed = True

    def send(self, cmd, payload=b""):
        self.sent.append((cmd, payload))
        if cmd == QUERY_TIMED:
            body = b"".join(STATE_RECORD.pack(state, pos, 0., 0., 29, 30)
                            for state, pos in zip(self.enabled, self.raw))
            self.pending.append((ALL_STATE, body))
            self.pending.append((TIMED_STATE, payload+body+pack("<7HI", *([self.age]*7), 42)))
        else:
            if cmd == GUARDED_ENABLE:
                self.enabled[payload[0]] = 1
            if cmd == 0x02:
                self.enabled[payload[0]] = 0
            self.pending.append((ACK, bytes([cmd, 0])))

    def read_frame(self, *, timeout=None):
        if self.pending:
            return self.pending.pop(0)
        raise TimeoutError("no fake frame")


class TestMath(unittest.TestCase):
    def test_replan_continuity_and_analytic_limits(self):
        bounds = ([-1, -1], [1, 1], 1.2, 3., 12.)
        a = plan(Reference.stationary([0., 0.]), [.36, -.22], *bounds)
        splice = a.sample(.34)
        b = plan(splice, [-.11, .21], *bounds)
        np.testing.assert_allclose(b.sample(0).q, splice.q)
        np.testing.assert_allclose(b.sample(0).v, splice.v)
        np.testing.assert_allclose(b.sample(0).a, splice.a)
        np.testing.assert_allclose(b.sample(b.duration).q, [-.11, .21], atol=1e-10)
        self.assertLess(max(np.max(abs(b.sample(t).v)) for t in np.linspace(0, b.duration, 500)), 1.20001)
        with self.assertRaises(ValueError):
            plan(Reference.stationary([0., 0.]), [0., 1.01], *bounds)
        with self.assertRaises(ValueError):
            plan(Reference.stationary([0., 0.]), [0., .01], *bounds, collision=lambda _: True)

    def test_target_age_session_and_no_sim_truth_on_hardware(self):
        goals = Targets("s1")
        goals.publish("left", Target("s1", "stereo", "red", 1., (.2, .1, .3)))
        goals.select("left", "stereo")
        self.assertIsNotNone(goals.get("left", 1.1)[1])
        self.assertIsNone(goals.get("left", 1.5)[1])
        self.assertIsNone(goals.get("left", 1.1, real=True)[1])
        with self.assertRaises(ValueError):
            goals.publish("left", Target("s2", "stereo", "red", 1., (0., 0., 0.)))


class TestPlatform(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = Archive(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_rotation_preserves_world_position_and_rejects_old_or_readonly_edits(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        session, group = runtime.session, "arm"
        point = (.15, .05, .45)
        runtime.set_target(group, point, [1., 0., 0., 0.])
        actual = runtime.data.qpos.copy()
        quaternion = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        before = runtime.targets.get(group, time.monotonic())[0]
        runtime.edit_ball(session, group, quaternion=quaternion)
        for source in ("manual", "ball"):
            version, target = runtime.targets.get(group, time.monotonic(), source=source)
            self.assertGreater(version, before)
            self.assertEqual(target.xyz, point)
            np.testing.assert_allclose(target.quaternion, quaternion)
        np.testing.assert_array_equal(runtime.data.qpos, actual)
        self.assertEqual(runtime.arms[group].owner, "空闲")
        runtime.edit_ball(session, group, xyz=(.20, .0, .50))
        np.testing.assert_allclose(runtime.targets.get(group, time.monotonic())[1].quaternion, quaternion)
        runtime.set_source(group, "stereo")
        runtime.edit_ball(session, group, xyz=point, quaternion=[1., 0., 0., 0.])
        np.testing.assert_allclose(runtime.targets.get(group, time.monotonic(), source="manual")[1].quaternion,
                                   quaternion)
        runtime.switch("arm4", "simulation")
        runtime.edit_ball(session, group, xyz=point, quaternion=quaternion)
        self.assertIsNone(runtime.snapshot().arms[group].manual.quaternion)

    def test_frame_lookup_uses_requested_sample_and_invalidates_on_switch(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        group = runtime.arms["arm"]
        first = runtime.snapshot(1.).frames
        runtime.data.qpos[group.axes[0].qpos] += .15
        mj.mj_forward(runtime.scene.model, runtime.data)
        second = runtime.snapshot(1.02).frames
        first_pose = runtime.frames_at(first.session, 1.).lookup("world", "body:joint7")
        second_pose = runtime.frames_at(first.session, 1.02).lookup("world", "body:joint7")
        self.assertFalse(np.allclose(first_pose, second_pose))
        np.testing.assert_allclose(second_pose, second.transforms["body:joint7"])
        np.testing.assert_allclose(first_pose, first.transforms["body:joint7"])
        for missing in (float("nan"), 1.01):
            with self.assertRaises(ValueError):
                runtime.frames_at(first.session, missing)
        with self.assertRaisesRegex(ValueError, "没有坐标系"):
            first.lookup("world", "body:missing")
        runtime.switch("arm4_final", "simulation")
        with self.assertRaisesRegex(ValueError, "旧会话"):
            runtime.frames_at(first.session, 1.)

    def test_stereo_targets_keep_capture_coordinates_and_reject_old_session(self):
        runtime = Runtime("dual", self.archive)
        self.addCleanup(runtime.close)
        group, session = "left", runtime.session
        at = time.monotonic_ns()
        packet = {"capture_monotonic_ns": at, "frame_id": 8, "coordinate_frame": "camera_left_optical",
                  "position_world_m": [.35, .15, .55], "valid": True}
        runtime.publish_stereo(group, packet, "retired")
        self.assertIsNone(runtime.targets.get(group, at/1e9, source="stereo")[1])
        runtime.publish_stereo(group, packet, session)
        target = runtime.targets.get(group, at/1e9, source="stereo")[1]
        self.assertEqual((target.capture_frame, target.capture_id, target.timestamp),
                         ("camera_left_optical", 8, at/1e9))
        self.assertIsNone(runtime.targets.get(group, at/1e9+.4, source="stereo")[1])

    def test_joint_layout_versions_preserve_addresses_and_separate_control_roles(self):
        runtime = Runtime("arm4_final_gripper", self.archive)
        self.addCleanup(runtime.close)
        original = runtime.scene
        layout = [{"id": "tip", "joints": [{"key": "joint3", "spatial": True},
                                          {"key": "joint1", "spatial": True},
                                          {"key": "joint2", "spatial": False}]},
                  {"id": "grip", "joints": [{"key": "joint8", "spatial": False}]}]
        by_key = {joint.key: joint for joint in original.registry.joints}
        layout[-1]["joints"][0]["key"] = next(j.key for j in original.axes["arm"] if j.motor is None)
        invalid = deepcopy(layout)
        invalid[1]["joints"].append(invalid[0]["joints"][0])
        with self.assertRaisesRegex(ValueError, "已分配"):
            save_joint_model(original.name, "invalid", invalid, self.archive)
        preview = runtime.preview_joints(original.name, layout)
        self.assertIs(runtime.scene, original)
        self.assertEqual(preview.groups, ("tip", "grip"))
        ref = "model:"+save_joint_model(original.name, "custom", layout, self.archive)
        runtime.switch(ref, "simulation")
        arm = runtime.arms["tip"]
        self.assertEqual([j.key for j in arm.axes], ["joint3", "joint1", "joint2"])
        for joint in arm.axes:
            old = by_key[joint.key]
            self.assertEqual((joint.qpos, joint.dof, joint.actuator), (old.qpos, old.dof, old.actuator))
        self.assertEqual(runtime.spatial_indices(arm), [0, 1])
        self.assertEqual(runtime.spatial_indices(runtime.arms["grip"]), [])
        self.assertEqual(runtime.movable(arm), [0, 1, 2])
        self.assertEqual(runtime.scene.registry.joints[by_key["joint4"].id].group, None)
        with self.assertRaisesRegex(ValueError, "实体|设备映射"):
            runtime.switch(ref, "hardware")
        self.assertEqual(runtime.scene.name, ref)
        entry = {"group": "tip", "id": "extra", "anchor": arm.tcp, "xyz_m": [0., 0., .01],
                 "quaternion_wxyz": [1., 0., 0., 0.], "default": True}
        tcp_ref = save_tcp_model(ref, "custom-tcp", entry, self.archive)
        tcp_scene = Scene("model:"+tcp_ref, self.archive)
        self.assertEqual(tcp_scene.tcps["tip"][0], "site:workbench_tcp_tip_extra")
        target = self.root/"custom.zip"
        self.archive.bundle("models", tcp_ref, target)
        alternate = Archive(self.root/"alternate")
        alternate.import_bundle(target)
        self.assertEqual(Scene("model:"+tcp_ref, alternate).joint_layout, layout)

    def test_compatibility_reports_missing_and_incompatible_without_switching(self):
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        active = runtime.session
        findings = runtime.compatibility("dual")
        self.assertEqual({f.layer for f in findings}, {"文件", "模型", "设备", "算法"})
        self.assertTrue(any(f.feature == "left PSO" and f.status == "compatible" for f in findings))
        self.assertTrue(any(f.feature == "left PPO" and f.status == "incompatible" for f in findings))
        same = runtime.compatibility("arm4")
        self.assertEqual({f.feature for f in same if f.code == "SEMANTIC_MATCH"}, {"关节映射", "运动学", "动力学", "TCP"})
        self.assertTrue(any(f.code == "SEMANTIC_CHANGE" for f in findings))
        self.assertEqual(runtime.compatibility("model:absent/v1")[0].status, "missing")
        self.assertEqual(runtime.compatibility("unrecognized")[0].status, "incompatible")
        self.assertEqual(runtime.session, active)

    def test_failed_switch_revokes_motion_and_drops_commands_queued_during_prepare(self):
        runtime = Runtime("arm4", self.archive)
        original_session = runtime.session
        original_switch = runtime.switch
        entered, resume = Event(), Event()

        def switch(name, mode):
            entered.set()
            resume.wait(3.)
            original_switch(name, mode)

        runtime.switch = switch
        worker = Worker(runtime)
        self.addCleanup(worker.close)
        self.addCleanup(resume.set)
        queued, consume = Event(), Event()
        self.addCleanup(consume.set)

        def pause_before_latest():
            queued.set()
            consume.wait(3.)

        runtime.pause_before_latest = pause_before_latest
        worker.submit("pause_before_latest")
        self.assertTrue(queued.wait(3.))
        for degrees in range(-20, 10):
            worker.submit("set_joint", "arm", 0, float(degrees), latest=("joint", "arm", 0))
        with worker.lock:
            self.assertEqual(len(worker.latest), 1)
        consume.set()
        self.assertTrue(wait_for(lambda: worker.view.arms["arm"].owner == "手动"))
        worker.submit("switch", "invalid", "simulation")
        self.assertTrue(entered.wait(3.))
        worker.submit("set_joint", "arm", 0, -11., latest=("joint", "arm", 0))
        worker.submit("move_pose", "arm")
        resume.set()
        self.assertTrue(wait_for(lambda: worker.view.arms["arm"].owner == "空闲"))
        self.assertEqual(worker.view.session, original_session)
        self.assertAlmostEqual(worker.view.arms["arm"].goal[0], np.deg2rad(9.))
        worker.submit("switch", "arm4_final", "simulation")
        self.assertTrue(wait_for(lambda: worker.view.session != original_session))
        self.assertEqual(worker.view.scene.name, "arm4_final")
        self.assertEqual(worker.view.arms["arm"].owner, "空闲")

    def test_policy_uses_bounded_online_reference_and_excludes_manual_ownership(self):
        from control_arm.rl_contract import POLICY_ACCEL, POLICY_SPEED
        runtime = Runtime("arm4", self.archive)
        self.addCleanup(runtime.close)
        arm = runtime.arms["arm"]
        for algorithm in ("PPO", "SAC"):
            runtime.stop("arm")
            runtime.set_policy("arm", algorithm, None, legacy=True)
            runtime.align_target("arm")
            runtime.start_space("arm")
            self.assertEqual(arm.owner, algorithm)
            with self.assertRaisesRegex(ValueError, "请先停止"):
                runtime.set_joint("arm", 0, .2)
            runtime.tick()
            self.assertIsNotNone(arm.raw_action)
            self.assertIsNone(arm.curve)
            self.assertLessEqual(max(abs(arm.reference.v)), POLICY_SPEED + 1e-8)
            self.assertLessEqual(max(abs(arm.reference.a)), POLICY_ACCEL + 1e-8)
        runtime.switch("dual", "simulation")
        with self.assertRaises(ValueError):
            runtime.set_policy("left", "PPO", None, legacy=True)
        self.assertIsNone(runtime.arms["left"].policy)

    def test_switch_archives_telemetry_with_a_shared_sample_stamp(self):
        ref = save_joint_model("dual", "archive-source", [{"id": "left", "joints": [
            {"key": f"left_joint{i}", "spatial": True} for i in range(1, 8)]}], self.archive)
        runtime = Runtime("model:"+ref, self.archive)
        self.addCleanup(runtime.close)
        session = runtime.session
        rows = runtime.record(123.456)
        frame = runtime.snapshot(123.456).frames
        self.assertEqual({r["t_s"] for r in rows}, {frame.timestamp})
        self.assertEqual(len({r["utc_ns"] for r in rows}), 1)
        self.assertAlmostEqual(rows[0]["actual_rad"], runtime.data.qpos[runtime.arms["left"].axes[0].qpos])
        runtime.switch("arm4", "simulation")
        archived = json.loads((self.root/"recordings"/(session+".json")).read_text(encoding="utf-8"))
        self.assertEqual(len(archived), 7)
        self.assertEqual({r["session"] for r in archived}, {session})
        self.assertEqual({r["t_s"] for r in archived}, {123.456})
        with self.assertRaisesRegex(ValueError, "会话记录"):
            self.archive.retire("models", ref)

    def test_model_import_and_version_integrity(self):
        file = self.root/"rotor.xml"
        file.write_text("""<mujoco><worldbody><body name="floater" pos="0 0 .5">
        <freejoint name="loose"/><geom size=".01" mass=".05"/></body>
        <body name="rotor"><joint name="pivot" range="-90 90"/>
        <geom size=".01" mass=".05"/><site name="tcp" pos="0 .01 .015"/></body></worldbody>
        <actuator><position name="drive" joint="pivot" gear="2" kp="30" ctrlrange="-1 1"/></actuator></mujoco>""")
        ref = import_model(file, self.archive)
        scene = Scene("model:"+ref, self.archive)
        self.assertEqual(len(scene.registry.joints), 2)
        [joint] = scene.axes["arm"]
        self.assertEqual((joint.qpos, joint.dof, joint.actuator, joint.gear), (7, 6, 0, 2.))
        self.assertEqual((joint.lower, joint.upper), (-.5, .5))
        fields, directory = self.archive.load("models", ref)
        (directory/fields["entry"]).write_text("tampered")
        with self.assertRaises(ValueError):
            self.archive.load("models", ref)

    def test_arm_models_and_single_arm_assembly(self):
        for variant, count in (("arm4", 7), ("arm4_final", 7), ("arm4_final_gripper", 8), ("dual", 16)):
            self.assertEqual(len(Scene(variant).registry.joints), count)
        ref = save_scene("one", {"torso": True, "arms": {"left": {"variant": "arm4",
                        "xyz_m": [0, .16, 0], "quaternion_wxyz": [.7071067812, -.7071067812, 0, 0]}}},
                         self.archive)
        s = Scene("scene:"+ref, self.archive)
        self.assertEqual(s.groups, ("left",))
        self.assertEqual(len(s.axes["left"]), 7)

    def _component(self, name, xml):
        path = self.root/f"{name}.xml"
        path.write_text(xml, encoding="utf-8")
        return "model:"+import_model(path, self.archive)

    @staticmethod
    def _instance(name, role, model, parent="world", parent_frame="origin", child_frame="origin",
                  xyz=(0., 0., 0.), quat=(1., 0., 0., 0.), **extras):
        return dict(id=name, role=role, model=model, parent=parent, parent_frame=parent_frame,
                    child_frame=child_frame, xyz_m=xyz, quaternion_wxyz=quat, **extras)

    def test_component_tree_follows_joint_and_rewrites_repeated_references(self):
        stem = self._component("housing", """<mujoco><worldbody><body name="stand">
         <geom name="foot" type="sphere" size=".03"/><site name="left" pos="0 .45 .37"/>
         <site name="right" pos="0 -.45 .37" quat=".7071067812 0 0 .7071067812"/>
         </body></worldbody></mujoco>""")
        arm = self._component("arm", """<mujoco><worldbody><body name="base">
         <site name="plug" pos=".03 0 -.06" quat=".7071067812 0 0 .7071067812"/>
         <body name="link" pos="0 0 .15">
          <joint name="spin" range="-70 70"/><geom name="bar" pos=".1 0 0" size=".02" mass=".1"/>
          <site name="end" pos=".25 0 0" quat=".7071067812 0 .7071067812 0"/>
         </body></body></worldbody>
         <tendon><fixed name="travel"><joint joint="spin" coef="1"/></fixed></tendon>
         <actuator><position name="motor" joint="spin" kp="55" kv="4"/></actuator>
         <sensor><tendonpos name="encoder" tendon="travel"/></sensor></mujoco>""")
        probe = self._component("tool", """<mujoco><worldbody><body name="case">
          <site name="flange" pos="0 0 -.03"/><site name="point" pos="0 0 .09"/>
          <geom name="tip" size=".012"/><camera name="camera" pos="0 0 .07"/>
         </body></worldbody></mujoco>""")
        delta = .025
        config = {"instances": [
            self._instance("probe", "tool", probe, "left", "site:end", "site:flange",
                           (0., 0., delta), (2**-.5, 0., 0., 2**-.5), tcp="site:point"),
            self._instance("left", "arm", arm, "base", "site:left", "site:plug", tcp="site:end"),
            self._instance("base", "torso", stem),
            self._instance("right", "arm", arm, "base", "site:right", "site:plug", tcp="site:end"),
        ]}
        ref = save_scene("tree", config, self.archive)
        scene_name = "scene:"+ref
        r = Runtime(scene_name, self.archive)
        try:
            scene, m = r.scene, r.scene.model
            self.assertEqual(set(r.arms), {"left", "right"})
            for side in ("left", "right"):
                [joint] = scene.axes[side]
                self.assertEqual(joint.key, side+"/spin")
                self.assertEqual(m.actuator(side+"/motor").id, joint.actuator)
                self.assertEqual(m.sensor_objid[m.sensor(side+"/encoder").id], m.tendon(side+"/travel").id)
                np.testing.assert_allclose(scene.pose(r.data, "site:base/"+side),
                                           scene.pose(r.data, "site:"+side+"/plug"), atol=1e-9)
            r.set_tcp("left", "site:probe/point")
            self.assertIn("camera:probe/camera", r.snapshot().frames.transforms)
            old_tcp = r.tcp(r.arms["left"]).copy()
            old_right = r.tcp(r.arms["right"]).copy()
            relative = np.linalg.solve(scene.pose(r.data, "site:left/end"), scene.pose(r.data, "site:probe/flange"))
            np.testing.assert_allclose(relative[:3, 3], [0, 0, delta], atol=1e-9)
            np.testing.assert_allclose(relative[:3, :3], [[0,-1,0],[1,0,0],[0,0,1]], atol=1e-9)
            r.set_joint("left", 0, 12.)
            for _ in range(115):
                r.tick()
            self.assertGreater(np.linalg.norm(r.tcp(r.arms["left"])[:3, 3]-old_tcp[:3, 3]), .02)
            np.testing.assert_allclose(r.tcp(r.arms["right"]), old_right, atol=2e-4)
            np.testing.assert_allclose(np.linalg.solve(scene.pose(r.data, "site:left/end"),
                                                       scene.pose(r.data, "site:probe/flange")), relative, atol=1e-9)
            self.assertAlmostEqual(r.data.time, 115*.02, places=9)
            session = r.session
            with self.assertRaises(ValueError):
                r.switch(scene_name, "hardware")
            self.assertEqual(r.session, session)
        finally:
            r.close()
        with self.assertRaisesRegex(ValueError, "引用"):
            self.archive.retire("models", probe[6:])
        path = self.root/"assembly.zip"
        self.archive.bundle("scenes", ref, path)
        clean = Archive(self.root/"clean")
        self.assertEqual(clean.import_bundle(path), ("scenes", ref))
        recovered = Scene(scene_name, clean)
        self.assertIn("site:probe/point", recovered.tcps["left"])

    def test_component_tree_checks_invalid_edges_and_initial_penetration(self):
        arm = self._component("one-axis", """<mujoco><worldbody><body name="base">
          <geom name="base_geom" size=".05"/><site name="base_mount"/>
          <body name="link" pos=".21 0 0"><joint name="j" range="-80 80"/>
          <geom name="moving" size=".03" mass=".1"/></body></body></worldbody>
          <actuator><position name="control" joint="j" kp="40"/></actuator></mujoco>""")
        tool = self._component("bracket", """<mujoco><worldbody><body name="tool">
          <geom name="mount" size=".05"/></body></worldbody></mujoco>""")
        a = self._instance("arm", "arm", arm)
        b = self._instance("mount", "tool", tool, "arm", "site:base_mount", xyz=(.04, 0., 0.))
        config = {"instances": [a, b]}
        with self.assertRaisesRegex(ValueError, "穿透"):
            save_scene("penetrating", config, self.archive)
        allowed = {**config, "allowed_contacts": [["arm/base_geom", "mount/mount"]]}
        self.assertTrue(save_scene("rigid-contact", allowed, self.archive))
        touching = deepcopy(config)
        touching["instances"][1]["xyz_m"] = [.10, 0., 0.]
        self.assertTrue(save_scene("touch", touching, self.archive))
        with self.assertRaisesRegex(ValueError, "循环"):
            save_scene("cycle", {"instances": [{**a, "parent": "mount"}, b]}, self.archive)
        with self.assertRaisesRegex(ValueError, "重复"):
            save_scene("duplicate", {"instances": [a, a]}, self.archive)
        with self.assertRaisesRegex(ValueError, "接口"):
            save_scene("bad-interface", {"instances": [a, {**b, "parent_frame": "site:unknown"}]}, self.archive)
        with self.assertRaisesRegex(ValueError, "固定"):
            save_scene("moving-mount", {"instances": [{**a, "child_frame": "body:link"}]}, self.archive)

    def test_manual_and_pso_dynamics(self):
        r = Runtime("dual", self.archive)
        try:
            arm = r.arms["left"]
            start = r.actual(arm)[0]
            r.set_joint("left", 0, 8.)
            np.testing.assert_array_equal(r.actual(arm)[0], start)
            r.tick()
            self.assertGreater(abs(arm.active_goal[0]-r.actual(arm)[0][0]), .10)
            for _ in range(115):
                r.tick()
            self.assertLess(abs(r.actual(arm)[0][0]-np.deg2rad(8)), .006)
            r.stop("left")
            last = r.actual(arm)[0].copy()
            r.stop("right")
            pose = mj.MjData(r.scene.model)
            pose.qpos[:] = r.data.qpos
            pose.qpos[arm.axes[0].qpos] -= .10
            mj.mj_kinematics(r.scene.model, pose)
            target = r.scene.pose(pose, arm.tcp)[:3, 3]
            r.set_target("left", target)
            r.start_space("left")
            for _ in range(220):
                r.tick()
                if arm.applied_version < 0:
                    time.sleep(.002)
            self.assertIsNotNone(arm.result)
            self.assertLess(np.linalg.norm(r.tcp(arm)[:3, 3]-target), .012)
            self.assertGreater(abs(r.actual(arm)[0][0]-last[0]), .05)
            r.record(time.monotonic())
            output = self.root/"sample.json"
            r.export(output)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 16)
            self.assertEqual(len(set(d["session"] for d in data)), 1)
            for axis in r.spatial_indices(arm)[1:]:
                r.fix("left", axis, True)
            r.set_target("left", r.tcp(arm)[:3, 3] + [0., .04, 0.])
            r.start_space("left")
            for _ in range(80):
                r.tick()
                time.sleep(.002)
            self.assertIsNone(arm.active_goal)
            self.assertIsNone(arm.curve)
            self.assertEqual(arm.owner, "PSO")
            self.assertIn("本轮逆解未通过", arm.status)
        finally:
            r.close()

    def test_pso_tracks_outside_target_without_changing_target_or_tolerances_inside(self):
        r = Runtime("dual", self.archive)
        self.addCleanup(r.close)
        arm = r.arms["left"]
        goal = np.array([-.0138, .5655, .0478])
        start = r.tcp(arm)[:3, 3].copy()
        t0 = time.monotonic()
        r.set_target("left", goal)
        r.start_space("left")
        excess = arm.reach.excess(r.data, goal)
        self.assertAlmostEqual(excess, .03425, places=4)
        self.assertEqual(arm.reach.excess(r.data, start), 0.)
        for step in range(275):
            r.tick(now=t0+step*.02)
            if arm.request:
                arm.request[0].result(timeout=3)
            if "已稳定跟踪超范围目标" in arm.status:
                break
        self.assertIn("已稳定跟踪超范围目标", arm.status)
        self.assertGreater(arm.result[0], .008)
        self.assertLessEqual(arm.result[0], .008+excess)
        self.assertGreater(np.linalg.norm(r.tcp(arm)[:3, 3]-start), .15)
        self.assertLessEqual(np.linalg.norm(r.tcp(arm)[:3, 3]-goal), .010+excess)
        np.testing.assert_array_equal(r.targets.get("left", t0+step*.02)[1].xyz, goal)
        r.stop("left")
        self.assertIsNone(arm.reach)

    def test_pso_outside_target_still_rejects_a_colliding_trajectory(self):
        r = Runtime("dual", self.archive)
        self.addCleanup(r.close)
        arm = r.arms["left"]
        r.set_target("left", [-.0138, .5655, .0478])
        r.start_space("left")
        with patch.object(r.scene, "collision", return_value=True) as collision:
            now = time.monotonic()
            for step in range(100):
                r.tick(now=now+step*.02)
                if arm.request:
                    arm.request[0].result(timeout=3)
                if arm.owner == "空闲":
                    break
            collision.assert_called()
        self.assertIn("逆解通过，轨迹被拒绝", arm.status)
        self.assertIsNone(arm.active_goal)
        self.assertIsNone(arm.curve)

    def test_tcp_version_precise_fk_pso_and_source_retained(self):
        entry = {"group": "left", "id": "probe", "anchor": "site:left_gripper_tip",
                 "xyz_m": [.021, -.008, .034], "quaternion_wxyz": [2**-.5, 0., 0., 2**-.5],
                 "default": True}
        ref = save_tcp_model("dual", "probe", entry, self.archive)
        model = "model:"+ref
        key = "site:workbench_tcp_left_probe"
        r = Runtime(model, self.archive)
        try:
            before = r.data.qpos.copy()
            self.assertEqual(r.arms["left"].tcp, key)
            self.assertEqual(r.arms["right"].tcp, "site:right_gripper_tip")
            frames = capture_frames(r.scene.model, r.data, r.session, 5.)
            tcp_local = frames.lookup(entry["anchor"], key, session=r.session, timestamp=5.)
            np.testing.assert_allclose(tcp_local[:3, 3], entry["xyz_m"], atol=1e-12)
            np.testing.assert_allclose(tcp_local[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
            with self.assertRaises(ValueError):
                frames.lookup("world", key, session="old")
            with self.assertRaises(ValueError):
                frames.lookup("world", key, timestamp=4.)
            joint = r.scene.model.joint("left_joint7").id
            np.testing.assert_allclose(frames.lookup("world", "joint:left_joint7")[:3, 3], r.data.xanchor[joint])
            np.testing.assert_allclose(frames.point([0., 0., 0.], entry["anchor"], key), entry["xyz_m"], atol=1e-12)
            np.testing.assert_allclose(frames.vector([1., 0., 0.], entry["anchor"], key), [0., 1., 0.], atol=1e-12)
            with self.assertRaises(ValueError):
                r.set_tcp("right", key)
            candidate = mj.MjData(r.scene.model)
            candidate.qpos[:] = before
            axes = tuple(r.arms["left"].axes[:7])
            candidate.qpos[axes[0].qpos] += .025
            mj.mj_kinematics(r.scene.model, candidate)
            pose = r.scene.pose(candidate, key)
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, pose[:3, :3].flatten())
            target = Target(r.session, "manual", "nearby", time.monotonic(), tuple(pose[:3, 3]), tuple(quat))
            result = solve(IKJob(r.scene, axes, before.copy(), key, target,
                                 np.array([j.lower for j in axes]), np.array([j.upper for j in axes]),
                                 1., 0, Event()))
            self.assertLess(result[1], .003)
            self.assertLess(result[2], np.deg2rad(1.))
            np.testing.assert_array_equal(r.data.qpos, before)
            r.set_target("left", tuple(pose[:3, 3]), tuple(quat))
            r.set_tcp("left", entry["anchor"])
            old_target = r.targets.get("left", time.monotonic())[1]
            r.set_tcp("left", key)
            self.assertEqual(r.targets.get("left", time.monotonic())[1], old_target)
            with self.assertRaises(ValueError):
                r.switch(model, "hardware")
            self.assertEqual(r.scene.name, model)
            self.assertEqual(r.mode, "simulation")
        finally:
            r.close()

    def test_pso_retargets_a_moving_arm_and_stop_discards_in_flight_result(self):
        r = Runtime("dual", self.archive)
        self.addCleanup(r.close)
        group = "left"
        arm = r.arms[group]
        start = r.tcp(arm)[:3, 3].copy()
        t0 = time.monotonic()
        r.set_source(group, "ball")
        r.edit_ball(r.session, group, xyz=start + [.10, 0., 0.])
        r.start_space(group)

        def step(i):
            r.tick(now=t0 + i*.02)
            if arm.request:
                arm.request[0].result(timeout=3)

        for i in range(30):
            step(i)
        self.assertGreater(np.max(abs(r.actual(arm)[1])), .08)
        target = start + [.10, .025, 0.]
        old_curve = arm.curve
        r.edit_ball(r.session, group, xyz=target)
        for i in range(30, 50):
            previous = arm.reference
            step(i)
            self.assertEqual(arm.owner, "PSO")
            self.assertIsNotNone(arm.active_goal)
            if arm.curve is not old_curve:
                break
        self.assertIsNot(arm.curve, old_curve)
        self.assertGreater(np.max(abs(previous.v)), .08)
        indices = r.spatial_indices(arm)
        splice = arm.curve.sample(0.)
        np.testing.assert_allclose(splice.q[indices], previous.q[indices])
        np.testing.assert_allclose(splice.v[indices], previous.v[indices])
        np.testing.assert_allclose(splice.a[indices], previous.a[indices])
        for i in range(i+1, 175):
            step(i)
        self.assertIn("已到达", arm.status)
        self.assertLess(np.linalg.norm(r.tcp(arm)[:3, 3]-target), .010)
        r.edit_ball(r.session, group, xyz=target + [0., -.03, 0.])
        step(175)
        token = arm.cancel
        self.assertIsNotNone(token)
        r.stop(group)
        self.assertTrue(token.is_set())
        step(176)
        self.assertIsNone(arm.active_goal)
        self.assertIsNone(arm.request)

    def test_pso_keeps_tracking_while_every_tick_updates_the_ball(self):
        r = Runtime("dual", self.archive)
        self.addCleanup(r.close)
        arm = r.arms["left"]
        start = r.tcp(arm)[:3, 3].copy()
        r.set_source("left", "ball")
        r.start_space("left")
        t0 = time.monotonic()
        r.edit_ball(r.session, "left", xyz=start + [.080, 0., 0.])
        r.tick(now=t0)
        discarded = arm.cancel
        arm.request[0].result(timeout=3)
        r.edit_ball(r.session, "left", xyz=start + [.007, 0., 0.])
        r.tick(now=t0 + .02)
        self.assertTrue(discarded.is_set())
        self.assertIsNone(arm.active_goal)
        arm.request[0].result(timeout=3)
        r.edit_ball(r.session, "left", xyz=start + [.023, 0., 0.])
        r.tick(now=t0 + .04)
        self.assertIsNotNone(arm.active_goal)
        self.assertLessEqual(arm.result[0], .008)
        applied = set()
        for i in range(3, 83):
            target = start + [.023+.0012*(i-2), 0., 0.]
            r.edit_ball(r.session, "left", xyz=target)
            r.tick(now=t0 + i*.02)
            if arm.request:
                arm.request[0].result(timeout=3)
            if arm.active_goal is not None:
                applied.add(arm.applied_version)
        self.assertGreater(len(applied), 3)
        self.assertGreater(np.linalg.norm(r.tcp(arm)[:3, 3]-start), .05)
        self.assertEqual(arm.owner, "PSO")
        for i in range(83, 240):
            r.tick(now=t0 + i*.02)
            if arm.request:
                arm.request[0].result(timeout=3)
        self.assertIn("已到达", arm.status)
        self.assertLessEqual(np.linalg.norm(r.tcp(arm)[:3, 3]-target), .010)

    def test_tcp_bundle_includes_imported_model_and_blocks_retirement(self):
        source = self.root/"joint.xml"
        source.write_text("""<mujoco><worldbody><body name="link">
        <joint name="spin" range="-90 90"/><geom size=".01" mass=".05"/>
        </body></worldbody><actuator><position joint="spin" kp="30"/></actuator></mujoco>""")
        original = import_model(source, self.archive)
        base = "model:"+original
        entry = {"group": "arm", "id": "pin", "anchor": "body:link", "xyz_m": [0., 0., .025],
                 "quaternion_wxyz": [1., 0., 0., 0.], "default": False}
        initial = Scene(base, self.archive)
        self.assertEqual(initial.tcps["arm"], ())
        ref = save_tcp_model(base, "pin", entry, self.archive)
        with self.assertRaises(ValueError):
            self.archive.retire("models", original)
        package = self.root/"tcp.zip"
        self.archive.bundle("models", ref, package)
        new_home = Archive(self.root/"isolated")
        self.assertEqual(new_home.import_bundle(package), ("models", ref))
        bundle_scene = Scene("model:"+ref, new_home)
        key = bundle_scene.tcps["arm"][0]
        np.testing.assert_allclose(bundle_scene.pose(bundle_scene.data, key)[:3, 3], [0., 0., .025])

    def test_known_legacy_policy_inference(self):
        scene = Scene("arm4", self.archive)
        for algo in ("PPO", "SAC"):
            policy = load_policy(scene, "arm", algo, None, archive=self.archive, legacy=True)
            action = policy.predict(np.zeros(31, dtype=np.float32))
            self.assertEqual(action.shape, (7,))
            self.assertTrue(np.max(abs(action)) <= 1.)

    def test_h7_feedback_calibration_command_stale_and_zero(self):
        def factory(port, identity):
            return SerialArm(port, identity, transport=FirmwareLoop)
        r = Runtime("arm4", self.archive, serial_factory=factory)
        try:
            r.switch("arm4", "hardware")
            r.connect("arm", "COM999")
            arm = r.arms["arm"]
            self.assertTrue(wait_for(lambda: r._board(arm) == "0000002A"))
            wire = FirmwareLoop.instances[-1]
            r.register_device("arm", "fixture")
            r.begin_calibration("arm")
            r.capture_calibration_zero("arm", [0.]*7)
            for axis, slope in enumerate((-2., 1., 1., 1., 1., 1., 1.)):
                for angle in (3., -3., 0.):
                    wire.raw[axis] = slope*angle
                    self.assertTrue(wait_for(lambda: arm.serial.feedback.states[axis].position_deg == slope*angle))
                    if angle:
                        r.capture_calibration_direction("arm", axis, angle)
            captured = r.save_calibration("arm", [-80]*7, [80]*7, [2]*7)
            r.tick()
            self.assertEqual(r.data.time, 0)
            r.enable("arm", True, 0)
            self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].state == 1))
            r.tick()
            r.set_joint("arm", 0, 5.)
            for _ in range(12):
                r.tick()
                time.sleep(.01)
            self.assertTrue(any(cmd == GUARDED_POSITION for cmd, _ in wire.sent))
            wire.raw[0] = -440  # maps to +220 deg, deliberately outside the model range
            self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].position_deg == -440))
            r.tick()
            self.assertAlmostEqual(r.data.qpos[arm.axes[0].qpos], np.deg2rad(220))
            self.assertIsNone(arm.active_goal)
            wire.age = 600
            self.assertTrue(wait_for(lambda: arm.serial.feedback.ages[0] == .6))
            r.tick()
            self.assertTrue(np.isnan(r.actual(arm)[0][0]))
            self.assertAlmostEqual(r.data.qpos[arm.axes[0].qpos], np.deg2rad(220))
            wire.raw[0], wire.age, wire.enabled[0] = 0., 3, 0
            self.assertTrue(wait_for(lambda: arm.serial.feedback.states[0].position_deg == 0
                                     and arm.serial.feedback.ages[0] == .003))
            r.hardware_zero("arm", 0)
            self.assertTrue(wait_for(lambda: any(cmd == GUARDED_ZERO for cmd, _ in wire.sent)))
            self.assertTrue(any(cmd == GUARDED_HOLD for cmd, _ in wire.sent))
            with self.assertRaises(ValueError):
                r.load_calibration("arm", captured)
            r.disconnect("arm", wait=True)
            disconnected = r.snapshot().arms["arm"]
            self.assertEqual(disconnected.connection, "未连接")
            self.assertTrue(np.isnan(disconnected.actual).all())
            self.assertIsNone(disconnected.tcp)
        finally:
            r.close()

    def test_calibration_preview_virtual_axis_and_nonzero_user_zero(self):
        runtime = Runtime("arm4_final_gripper", self.archive,
                          serial_factory=lambda port, identity: SerialArm(port, identity, transport=FirmwareLoop))
        self.addCleanup(runtime.close)
        runtime.switch("arm4_final_gripper", "hardware")
        runtime.connect("arm", "COM998")
        arm = runtime.arms["arm"]
        self.assertTrue(wait_for(lambda: runtime._board(arm) == "0000002A"))
        wire = FirmwareLoop.instances[-1]
        runtime.register_device("arm", "eight-axis-preview")
        runtime.begin_calibration("arm")
        model_zero = np.array([10., 0., 0., 0., 0., 0., 0., 1.])
        original = runtime.data.qpos.copy()
        runtime.adjust_preview("arm", model_zero)
        np.testing.assert_array_equal(runtime.data.qpos, original)
        np.testing.assert_allclose(runtime.preview.qpos[[j.qpos for j in arm.axes]], np.deg2rad(model_zero))
        with self.assertRaisesRegex(ValueError, "先记录"):
            runtime.capture_calibration_direction("arm", 0, 3.)
        runtime.capture_calibration_zero("arm", model_zero)
        runtime.preview_calibration_direction("arm", 0, 3.)
        np.testing.assert_allclose(runtime.preview.qpos[[j.qpos for j in arm.axes]],
                                   np.deg2rad(model_zero + np.r_[3., [0.]*7]))
        np.testing.assert_array_equal(runtime.data.qpos, original)
        with self.assertRaisesRegex(ValueError, "七轴的正向和负向"):
            runtime.save_calibration("arm", [-80]*7, [80]*7, [2]*7)
        with self.assertRaisesRegex(ValueError, "角变化不足"):
            runtime.capture_calibration_direction("arm", 0, 3.)
        slopes = np.array([-2., 1.5, 1., 1., 1., 1., 1.])

        def position(positions):
            wire.raw[:] = positions
            self.assertTrue(wait_for(lambda: [s.position_deg for s in arm.serial.feedback.states] == list(positions)))

        position([-6., 1., 0., 0., 0., 0., 0.])
        with self.assertRaisesRegex(ValueError, "其他轴未回到"):
            runtime.capture_calibration_direction("arm", 0, 3.)
        for axis, slope in enumerate(slopes):
            motor = np.zeros(7)
            motor[axis] = 3.*slope
            position(motor)
            runtime.capture_calibration_direction("arm", axis, 3.)
            if axis == 0:
                draft = runtime.draft
                with self.assertRaisesRegex(ValueError, "零位同侧"):
                    runtime.capture_calibration_direction("arm", axis, -3.)
                position([12., 0., 0., 0., 0., 0., 0.])
                with self.assertRaisesRegex(ValueError, "倍率差异过大"):
                    runtime.capture_calibration_direction("arm", axis, -3.)
                self.assertIs(runtime.draft, draft)
                wire.age = 600
                self.assertTrue(wait_for(lambda: arm.serial.feedback.ages[0] == .6))
                with self.assertRaisesRegex(ValueError, "足够新鲜"):
                    runtime.capture_calibration_direction("arm", axis, -3.)
                wire.age = 3
                self.assertTrue(wait_for(lambda: arm.serial.feedback.ages[0] == .003))
            motor[axis] = -4.*slope
            position(motor)
            runtime.capture_calibration_direction("arm", axis, -4.)
        with self.assertRaisesRegex(ValueError, "保存前请将七轴恢复"):
            runtime.save_calibration("arm", [-80]*7, [80]*7, [2]*7)
        position([0.]*7)
        runtime.save_calibration("arm", [-80]*7, [80]*7, [2]*7)
        np.testing.assert_allclose(arm.calibration.multiplier, slopes)
        self.assertTrue(all(cmd == QUERY_TIMED or (cmd, payload) == (0x19, b"\x03")
                            for cmd, payload in wire.sent))
        position(slopes*3.)
        runtime.tick()
        np.testing.assert_allclose(runtime.actual(arm)[0][:7], np.deg2rad(model_zero[:7]+3.))
        limited = arm.calibration.bounds(arm.axes[0])
        self.assertLess(limited[0], np.deg2rad(10.))
        self.assertGreater(limited[1], np.deg2rad(10.))
        bad = replace(arm.calibration, m0=(100., *arm.calibration.m0[1:]))
        with self.assertRaisesRegex(ValueError, "零位超限"):
            bad.check(runtime.scene, "arm", arm.device)
        runtime.fix("arm", 1, True)
        runtime.enable("arm", True)
        self.assertTrue(wait_for(lambda: all(s.state == 1 for s in arm.serial.feedback.states)))
        runtime.tick()
        runtime.move_pose("arm")
        self.assertAlmostEqual(arm.active_goal[0], np.deg2rad(10.))
        self.assertNotIn(1, arm.moving)
        self.assertNotIn(7, arm.moving)
        runtime.tick()
        self.assertTrue(wait_for(lambda: any(cmd == GUARDED_POSITION for cmd, _ in wire.sent)))
        self.assertTrue(all(not payload[0] & (0x02 | 0x80) for cmd, payload in wire.sent if cmd == GUARDED_POSITION))

    def test_stereo_selection_uses_the_frozen_displayed_frame(self):
        from types import SimpleNamespace
        from control_arm.backend.tracker.service import LocalizationService

        rig = SimpleNamespace(width=640, height=480, baseline=.12, intrinsics=np.eye(3),
                              camera=np.eye(4), arms={key: np.eye(4) for key in ("left", "right")})
        tracker = LocalizationService(rig, {"tracking": {"selection_iou_min": .3,
                                                          "sphere": {"class_ids": [32, 49], "radius_m": .13}}})
        tracker.images = (object(), object())
        tracker.frame_id, tracker.capture_ns = 9, 900
        tracker.rows = ([], [])
        rows = tuple([{"bbox_xyxy_px": [20, 30, 40, 50], "center_px": [30, 40],
                       "track_id": key, "class_id": cls}] for key, cls in ((4, 32), (5, 49)))
        tracker.selection_frames.append((8, 800, rows))
        point = np.array([.1, .2, 1.])
        tracker.measure = lambda observations, radius: (point, 20., 0., [])
        roi = (20, 30, 20, 20)
        self.assertEqual(tracker.select_target(roi, roi, 8)["reason"], "STALE_FRAME")
        self.assertEqual(tracker.select_target(roi, roi, 7, allow_cached=True)["reason"], "STALE_FRAME")
        self.assertEqual(tracker.select_target(roi, roi, 8, allow_cached=True)["state"], "TRACKING")
        self.assertEqual(tracker.binding, ((4, 32), (5, 49)))
        self.assertEqual(tracker.sphere_radius(), .13)
        self.assertEqual(tracker.last_position[1], 800)

    def test_shared_stereo_snapshot_and_same_frame_evaluation(self):
        import csv
        from unittest.mock import Mock
        from control_arm.backend.tracker.evaluation import evaluate, write_metrics
        from control_arm.backend.tracker.simulation import Rig

        runtime = Runtime("dual", self.archive)
        self.addCleanup(runtime.close)
        initial = runtime.snapshot()
        model = initial.scene.model
        marker = initial.scene.stereo_mocap
        self.assertIsNotNone(marker)
        geom_id = model.geom("stereo_ball").id
        self.assertEqual(model.geom_contype[geom_id], 0)
        self.assertEqual(model.geom_conaffinity[geom_id], 0)
        self.assertGreater(model.geom_rgba[geom_id, 1], .8)
        for side in ("left", "right"):
            np.testing.assert_allclose(runtime.data.camera(side).xpos,
                                       runtime.data.geom(f"stereo_{side}_lens").xpos)
        goal = np.array([1.41, .025, .54])
        runtime.edit_vision_ball("old session", goal)
        np.testing.assert_array_equal(runtime.snapshot().mocap[marker], initial.mocap[marker])
        runtime.edit_vision_ball(runtime.session, goal)
        capture = runtime.snapshot()
        with patch("control_arm.backend.tracker.simulation.mj.Renderer", return_value=Mock()):
            rig = Rig(1280, 720, model=model)
        self.addCleanup(rig.close)
        self.assertIs(rig.model, model)
        self.assertIsNot(rig.data, runtime.data)
        rig.update_snapshot(capture)
        runtime.edit_vision_ball(runtime.session, [1.6, .1, .55])
        estimate = goal + [.003, -.004, 0.]
        camera_estimate = rig.camera[:3, :3].T @ (estimate-rig.camera[:3, 3])
        packet = dict(session_id="capture", frame_id=1, state="VALID", valid=True,
                      position_world_m=estimate.tolist(), position_camera_m=camera_estimate.tolist())
        result = evaluate(rig, packet)
        self.assertAlmostEqual(result["norm_world_m"], .005)
        self.assertEqual(result["truth_x_world_m"], goal[0])
        self.assertEqual(result["estimate_x_world_m"], estimate[0])
        write_metrics(self.root, [result])
        with (self.root/"errors.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        self.assertAlmostEqual(float(row["norm_world_m"]), .005)
        self.assertEqual(float(row["truth_x_world_m"]), goal[0])


if __name__ == "__main__":
    unittest.main()
