"""RGB -> two independent Ultralytics trackers -> confirmed pair -> localization.

Missing ID -> class/geometry/position checks -> consecutive confirmation -> rebind.

Class catalog: LocalizationService manages frame transactions and subscriptions.
Parameter index (default.yaml):
  tracker_confidence_min 0.12 (0.10–0.20) admits weak boxes to ByteTrack.
  detection_confidence_min 0.30 (0.25–0.45) gates published coordinates.
  confirm_frames 2 (2–3) trades recovery latency for temporal confirmation.
  base_gate_m 0.08 (0.04–0.12), max_speed_m_s 1.0 (0.5–1.5),
  max_gate_m 0.45 (0.25–0.50) control the recovery neighborhood.
  sphere.radius_m 0.13 m, use the measured radius for the configured classes.
  sphere.class_ids [32, 49] allow alternate YOLO labels for the demo sphere.
"""
from collections import deque
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from queue import Empty, Full, Queue
import time
from uuid import uuid4

import numpy as np

from .triangulation import triangulate

SELECTION_CACHE_SIZE = 8  # rendered frame metadata, kept only for the active vision session


def match(roi, observations, threshold):
    x, y, w, h = roi
    if w <= 0 or h <= 0:
        return None
    candidates = []
    for row in observations:
        x1, y1, x2, y2 = row["bbox_xyxy_px"]
        overlap = max(0, min(x+w, x2)-max(x, x1)) * max(0, min(y+h, y2)-max(y, y1))
        iou = overlap / (w*h + (x2-x1)*(y2-y1) - overlap)
        distance = np.linalg.norm(np.array(row["center_px"]) - [x+w/2, y+h/2])
        if iou >= threshold:
            candidates.append((iou, -distance, row))
    candidates.sort(key=lambda candidate: candidate[:2], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[0][:2] == candidates[1][:2]):
        return None
    return candidates[0][2]


class LocalizationService:
    """rig/config: injected resources. models: independent YOLO instances.
    session/metadata: immutable session calibration. images/rows/latest: frame cache.
    binding/target: active paired IDs. queues: bounded subscription mailboxes.
    last_position: accepted optical XYZ and capture time. pending_recovery:
    candidate ID pair and count of consecutive eligible frames.
    recovery_ambiguous: automatic rebinding is held until selection or the old pair returns.
    capture_ns: capture timestamp of the ROI selection frame.
    capture_times/publish_times/inference_times: rolling monotonic windows.
    """

    def __init__(self, rig, config, weights=None):
        self.rig, self.config = rig, config
        sphere = config["tracking"].get("sphere") or {}
        self.sphere_classes = frozenset(sphere.get("class_ids", [sphere.get("class_id")])) - {None}
        self.models = []
        if weights is not None:
            from ultralytics import YOLO

            self.models = [YOLO(str(weights)), YOLO(str(weights))]
        self.session = uuid4().hex
        baseline_transform = np.eye(4)
        baseline_transform[0, 3] = rig.baseline
        self.metadata = {
            "schema_version": "1.0", "session_id": self.session,
            "image_size_px": [rig.width, rig.height], "distortion": [0]*5,
            "K_left": rig.intrinsics.tolist(), "K_right": rig.intrinsics.tolist(),
            "T_W_CL": rig.camera.tolist(), "T_CL_CR": baseline_transform.tolist(),
            "T_CL_AL": rig.arms["left"].tolist(), "T_CL_AR": rig.arms["right"].tolist(),
            "baseline_m": rig.baseline, "coordinate_convention": "optical: right/down/forward; world: Z up",
            "arms": {side: {"transform": matrix.tolist(), "position": matrix[:3, 3].tolist(),
                           "normal": matrix[:3, 2].tolist()} for side, matrix in rig.arms.items()},
            "config": deepcopy(config),
            "weights_sha256": sha256(Path(weights).read_bytes()).hexdigest() if weights else None,
        }
        self.calibration_id = sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()[:16]
        self.metadata["calibration_id"] = self.calibration_id
        self.images, self.rows, self.latest = None, ([], []), None
        self.frame_id = 0
        self.capture_ns = 0
        self.selection_frames = deque(maxlen=SELECTION_CACHE_SIZE)
        self.queues = []
        self.capture_times, self.publish_times, self.inference_times = (deque() for _ in range(3))
        self.clear_target()

    def clear_target(self):
        self.binding, self.target, self.latest = None, None, None
        self.last_position, self.pending_recovery = None, None
        self.recovery_ambiguous = False

    def get_metadata(self, calibration_id):
        if calibration_id != self.calibration_id:
            raise KeyError(calibration_id)
        return deepcopy(self.metadata)

    def select_target(self, left_roi, right_roi, frame_id, *, allow_cached=False):
        if self.images is None:
            return {"state": "SELECTION_FAILED", "reason": "STALE_FRAME"}
        if frame_id == self.frame_id:
            capture, observations = self.capture_ns, self.rows
        else:
            frames = self.selection_frames if allow_cached else ()
            cached = next((entry for entry in reversed(frames) if entry[0] == frame_id), None)
            if cached is None:
                return {"state": "SELECTION_FAILED", "reason": "STALE_FRAME"}
            _, capture, observations = cached
        left, right = [match(roi, rows, self.config["tracking"]["selection_iou_min"])
                       for roi, rows in zip((left_roi, right_roi), observations)]
        if left is None or right is None or not self.same_class(left["class_id"], right["class_id"]):
            return {"state": "SELECTION_FAILED", "reason": "NO_UNAMBIGUOUS_PAIR"}
        self.clear_target()
        self.binding = tuple((row["track_id"], row["class_id"]) for row in (left, right))
        self.target = uuid4().hex
        position, _, _, _ = self.measure((left, right), self.sphere_radius())
        if position is not None:
            self.last_position = position, capture
        return {"state": "TRACKING", "logical_target_id": self.target,
                "left_track_id": left["track_id"], "right_track_id": right["track_id"]}

    def track(self, model, image):
        config = self.config["tracking"]
        result = model.track(image[..., ::-1].copy(), persist=True, verbose=False,
                             tracker=config["tracker"], device=config["device"],
                             conf=config.get("tracker_confidence_min", config["detection_confidence_min"]))[0].boxes
        if result is None or result.id is None:
            return []
        boxes = result.cpu().numpy()
        return [{"track_id": int(track), "class_id": int(cls),
                 "bbox_xyxy_px": box.tolist(), "detection_confidence": float(score),
                 "center_px": ((box[:2]+box[2:])/2).tolist(), "state": "TRACKED"}
                for box, track, cls, score in zip(boxes.xyxy, boxes.id, boxes.cls, boxes.conf)]

    def same_class(self, first, second):
        return first == second or (first in self.sphere_classes and second in self.sphere_classes)

    def sphere_radius(self):
        sphere = self.config["tracking"].get("sphere")
        if sphere and self.binding and self.binding[0][1] in self.sphere_classes:
            return sphere["radius_m"]
        return 0.0

    def measure(self, observations, radius):
        confidence = min(row["detection_confidence"] for row in observations)
        if not np.isfinite(confidence) or confidence < self.config["tracking"].get("detection_confidence_min", 0):
            return None, None, None, ["LOW_CONFIDENCE"]
        return triangulate(*(row["center_px"] for row in observations), self.rig.intrinsics,
                           self.rig.baseline, self.config["quality"], sphere_radius_m=radius)

    def recovery_candidate(self, observations, capture, radius):
        config = self.config["tracking"].get("reacquire")
        if not config or self.last_position is None:
            return None, False
        previous, previous_capture = self.last_position
        elapsed = max(0, (capture - previous_capture) / 1e9)
        gate = min(config["max_gate_m"], config["base_gate_m"] + config["max_speed_m_s"] * elapsed)
        options = [
            [bound] if bound is not None else [row for row in rows if self.same_class(row["class_id"], identity[1])]
            for bound, rows, identity in zip(observations, self.rows, self.binding)
        ]
        candidate = None
        for pair in product(*options):
            measurement = self.measure(pair, radius)
            position = measurement[0]
            if position is not None and np.linalg.norm(position - previous) <= gate:
                if candidate is not None:
                    return None, True
                candidate = pair, measurement
        return candidate, False

    def get_latest(self, max_age_ms):
        packet = deepcopy(self.latest)
        return self.expire(packet, max_age_ms, time.monotonic_ns())

    @staticmethod
    def expire(packet, max_age_ms, now_ns):
        if packet and (now_ns - packet["capture_monotonic_ns"]) / 1e6 > max_age_ms:
            packet.update(valid=False, state="STALE_FRAME", reason_codes=["STALE_FRAME"],
                          position_camera_m=None, position_world_m=None, depth_m=None, distance_m=None)
        return packet

    def subscribe(self):
        mailbox = Queue(maxsize=1)
        self.queues.append(mailbox)
        return mailbox

    def unsubscribe(self, mailbox):
        self.queues.remove(mailbox)

    @staticmethod
    def fps(window, now):
        window.append(now)
        while len(window) > 1 and now-window[0] > 2_000_000_000:
            window.popleft()
        span = now-window[0]
        return (len(window)-1)*1e9/span if span else None

    def process(self):
        self.frame_id += 1
        capture = self.capture_ns = time.monotonic_ns()
        self.images = self.rig.capture()
        capture_fps = self.fps(self.capture_times, time.monotonic_ns())
        self.rows = tuple(self.track(model, image) for model, image in zip(self.models, self.images)) or ([], [])
        self.selection_frames.append((self.frame_id, capture, self.rows))
        inference_fps = self.fps(self.inference_times, time.monotonic_ns()) if self.models else None
        observations = [None, None]
        position = world = disparity = residual = confidence = None
        reasons, state = [], "WAIT_SELECTION"
        radius = self.sphere_radius()
        pending, new_binding = None, None
        recovery_ambiguous = self.recovery_ambiguous
        if self.binding:
            for index, (side, identity, rows) in enumerate(zip(("LEFT", "RIGHT"), self.binding, self.rows)):
                candidates = [row for row in rows if row["track_id"] == identity[0]
                              and self.same_class(row["class_id"], identity[1])]
                if len(candidates) == 1:
                    observations[index] = candidates[0]
                else:
                    reasons.append(f"{side}_LOST" if not candidates else "PAIR_AMBIGUOUS")
            state = "LOST"
            measurement = None
            if not reasons:
                measurement = self.measure(observations, radius)
            elif recovery_ambiguous or "PAIR_AMBIGUOUS" in reasons:
                recovery_ambiguous = True
                if "PAIR_AMBIGUOUS" not in reasons:
                    reasons.append("PAIR_AMBIGUOUS")
            else:
                candidate, ambiguous = self.recovery_candidate(observations, capture, radius)
                if ambiguous:
                    recovery_ambiguous = True
                    reasons.append("PAIR_AMBIGUOUS")
                elif candidate is not None:
                    pair, candidate_measurement = candidate
                    identities = tuple((row["track_id"], row["class_id"]) for row in pair)
                    previous_ids, previous_hits = self.pending_recovery or (None, 0)
                    hits = previous_hits + 1 if identities == previous_ids else 1
                    if hits >= self.config["tracking"]["reacquire"]["confirm_frames"]:
                        new_binding, observations, measurement = identities, pair, candidate_measurement
                    else:
                        pending = identities, hits
                        reasons.append("REACQUIRE_PENDING")
            if measurement is not None:
                confidence = min(row["detection_confidence"] for row in observations)
                position, disparity, residual, reasons = measurement
                if position is not None:
                    state = "VALID"
                    world = self.rig.camera[:3, :3] @ position + self.rig.camera[:3, 3]
                elif reasons != ["LOW_CONFIDENCE"]:
                    state = "INVALID_GEOMETRY"
        published = time.monotonic_ns()
        packet = {
            "schema_version": "1.0", "session_id": self.session, "frame_id": self.frame_id,
            "sim_time_s": self.rig.data.time, "capture_monotonic_ns": capture,
            "publish_monotonic_ns": published, "calibration_id": self.calibration_id,
            "logical_target_id": self.target,
            "point_definition": "sphere_center_from_bbox" if radius else "bbox_center_triangulated",
            "coordinate_frame": "camera_left_optical", "units": {"position": "m", "pixel": "px"},
            "disparity_px": disparity, "vertical_residual_px": residual,
            "position_camera_m": position.tolist() if position is not None else None,
            "position_world_m": world.tolist() if world is not None else None,
            "depth_m": float(position[2]) if position is not None else None,
            "distance_m": float(np.linalg.norm(position)) if position is not None else None,
            "confidence": {"detection_pair_min": confidence, "localization_probability": None},
            "state": state, "valid": state == "VALID", "reason_codes": reasons, "reacquired": False,
            "performance": {"capture_pair_fps": capture_fps, "inference_pair_fps": inference_fps,
                            "pipeline_fps": self.fps(self.publish_times, published),
                            "latency_ms": (published-capture)/1e6},
        }
        for side, row in zip(("left", "right"), observations):
            packet[side] = row or dict(track_id=None, class_id=None, bbox_xyxy_px=None,
                                       center_px=None, detection_confidence=None, state=state)
        max_age_ms = self.config["quality"]["max_age_ms"]
        if packet["valid"]:
            self.expire(packet, max_age_ms, published)
        if packet["valid"]:
            self.last_position = position, capture
            recovery_ambiguous = False
            if new_binding is not None:
                self.binding = new_binding
                packet["reacquired"] = True
        fresh = (published - capture) / 1e6 <= max_age_ms
        self.pending_recovery = pending if fresh else None
        if fresh:
            self.recovery_ambiguous = recovery_ambiguous
        self.latest = deepcopy(packet)
        for mailbox in self.queues:
            try:
                mailbox.put_nowait(deepcopy(packet))
            except Full:
                try:
                    mailbox.get_nowait()
                except Empty:
                    pass
                mailbox.put_nowait(deepcopy(packet))
        return packet
