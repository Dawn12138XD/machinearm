"""Regression checks for stereo geometry, target binding and arm isolation."""
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from .service import LocalizationService
from .simulation import Rig
from .triangulation import triangulate

QUALITY = {"disparity_min_px": 2, "vertical_residual_max_px": 3,
           "depth_range_m": [.3, 5], "max_age_ms": 150}


class TrackerTests(unittest.TestCase):
    def test_geometry(self):
        k = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]])
        point, _, _, reasons = triangulate((680, 320), (632, 320), k, .12, QUALITY)
        np.testing.assert_allclose(point, [.1, -.1, 2])
        self.assertFalse(reasons)
        self.assertIsNone(triangulate((600, 320), (632, 320), k, .12, QUALITY)[0])

    def test_sphere_correction_preserves_lateral_coordinates(self):
        k = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]])
        x, y, z, radius, baseline = .23, -.12, 1.5, .13, .12
        scale = z / (z*z - radius*radius)
        v = 360 + 800*y*scale
        left, right = (640 + 800*x*scale, v), (640 + 800*(x-baseline)*scale, v)
        old, disparity, _, _ = triangulate(left, right, k, baseline, QUALITY)
        corrected, corrected_disparity, _, reasons = triangulate(
            left, right, k, baseline, QUALITY, sphere_radius_m=radius)
        np.testing.assert_allclose(old, [x, y, z-radius**2/z])
        np.testing.assert_allclose(corrected, [x, y, z])
        self.assertEqual(disparity, corrected_disparity)
        self.assertFalse(reasons)

    def test_reacquires_only_a_unique_confirmed_pair(self):
        k = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
        rig = SimpleNamespace(width=640, height=480, intrinsics=k, baseline=.12,
                              camera=np.eye(4), arms={"left": np.eye(4), "right": np.eye(4)},
                              data=SimpleNamespace(time=0.0), capture=lambda: (None, None))
        config = {
            "tracking": {"selection_iou_min": .3, "detection_confidence_min": .3,
                         "reacquire": {"confirm_frames": 2, "base_gate_m": .08,
                                       "max_speed_m_s": 1, "max_gate_m": .45},
                         "sphere": {"class_id": 0, "radius_m": .13}},
            "quality": dict(QUALITY, max_age_ms=10_000),
        }
        service = LocalizationService(rig, config)
        service.models = [0, 1]

        def frame(left, right):
            service.track = lambda side, _image: (left, right)[side]
            return service.process()

        frame([self.observation(5, 340)], [self.observation(9, 292)])
        result = service.select_target((330, 230, 20, 20), (282, 230, 20, 20), service.frame_id)
        self.assertEqual(result["state"], "TRACKING")
        old_pair = ([self.observation(5, 340)], [self.observation(9, 292)])
        packet = frame(*old_pair)
        self.assertTrue(packet["valid"])
        self.assertEqual(packet["point_definition"], "sphere_center_from_bbox")
        weak = dict(old_pair[0][0], detection_confidence=.2)
        packet = frame([weak], old_pair[1])
        self.assertEqual(packet["reason_codes"], ["LOW_CONFIDENCE"])
        self.assertIsNone(packet["position_camera_m"])
        self.assertEqual(service.binding, ((5, 0), (9, 0)))

        new_left, new_right = [self.observation(15, 341)], [self.observation(19, 293)]
        bad_class = dict(new_left[0], class_id=7)
        bad_epipolar = dict(new_left[0], center_px=[341, 247])
        far = [self.observation(15, 600)], [self.observation(19, 580)]
        for left, right in (([bad_class], new_right), ([bad_epipolar], new_right), far):
            packet = frame(left, right)
            self.assertFalse(packet["valid"])
            self.assertNotIn("REACQUIRE_PENDING", packet["reason_codes"])
        packet = frame(new_left, new_right)
        self.assertIn("REACQUIRE_PENDING", packet["reason_codes"])
        packet = frame(new_left + [self.observation(16, 340)], new_right)
        self.assertIn("PAIR_AMBIGUOUS", packet["reason_codes"])
        packet = frame(new_left, new_right)
        self.assertIn("PAIR_AMBIGUOUS", packet["reason_codes"])
        self.assertFalse(packet["valid"])
        self.assertTrue(frame(*old_pair)["valid"])
        packet = frame(new_left, new_right)
        self.assertIn("REACQUIRE_PENDING", packet["reason_codes"])
        packet = frame(new_left, new_right)
        self.assertTrue(packet["valid"])
        self.assertTrue(packet["reacquired"])
        self.assertEqual(packet["logical_target_id"], result["logical_target_id"])
        self.assertEqual(service.binding, ((15, 0), (19, 0)))
        self.assertFalse(frame(new_left, new_right)["reacquired"])

    def test_dual_arm_and_packet(self):
        rig = Rig(640, 480)
        self.addCleanup(rig.close)
        self.assertEqual(rig.model.nu, 16)
        for side, offset in (("left", .16), ("right", -.16)):
            base = rig.data.body(f"{side}_base_link")
            np.testing.assert_allclose(base.xpos, [0, offset, .65], atol=1e-12)
            rotation = base.xmat.reshape(3, 3)
            outward = -1 if side == "left" else 1
            np.testing.assert_allclose(rig.camera[:3, :3].T @ rotation[:, 2],
                                       [outward, 0, 0], atol=1e-12)
            np.testing.assert_allclose(rotation, (rig.camera @ rig.arms[side])[:3, :3], atol=1e-12)
            np.testing.assert_allclose(base.xpos, (rig.camera @ rig.arms[side])[:3, 3], atol=1e-12)
        rig.enable("left", True)
        rig.data.ctrl[:] += .1
        mj.mj_forward(rig.model, rig.data)
        self.assertGreater(np.linalg.norm(rig.data.actuator_force[rig.groups["left"]]), 0)
        np.testing.assert_array_equal(rig.data.actuator_force[rig.groups["right"]], 0)
        config = {"tracking": {"selection_iou_min": .3}, "quality": dict(QUALITY, max_age_ms=10_000)}
        service = LocalizationService(rig, config)
        self.assertEqual(service.process()["state"], "WAIT_SELECTION")
        service.rows = ([self.observation(5, 330)], [self.observation(9, 300)])
        result = service.select_target((320, 230, 20, 20), (290, 230, 20, 20), service.frame_id)
        self.assertEqual(result["state"], "TRACKING")
        service.models = [5, 9]
        service.track = lambda model, image: [self.observation(model, 330 if model == 5 else 300)]
        packet = service.process()
        self.assertTrue(packet["valid"])
        self.assertEqual(packet["left"]["track_id"], 5)
        self.assertEqual(packet["right"]["track_id"], 9)
        service.latest["capture_monotonic_ns"] -= 1_000_000_000
        self.assertIsNone(service.get_latest(150)["position_world_m"])
        service.models = [5, 10]
        packet = service.process()
        self.assertEqual(packet["reason_codes"], ["RIGHT_LOST"])
        self.assertIsNone(packet["position_world_m"])

    @staticmethod
    def observation(track_id, u):
        return {"track_id": track_id, "class_id": 0, "center_px": [u, 240],
                "bbox_xyxy_px": [u-10, 230, u+10, 250], "detection_confidence": .9,
                "state": "TRACKED"}
