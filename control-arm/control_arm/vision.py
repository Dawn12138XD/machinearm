"""runtime.py snapshots -> shared-scene RGB -> YOLO/ByteTrack -> stereo estimate.

Stereo owns the render workspace and frame pair. VisionView carries the estimate
and same-frame yellow ball truth. Truth is evaluated after triangulation.
"""
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

import yaml

from .backend.arm4_models import ARM4_DIR
from .backend.tracker.evaluation import evaluate, write_metrics
from .backend.tracker.service import LocalizationService
from .backend.tracker.simulation import HERE, Rig

CONFIG = HERE / "default.yaml"
WEIGHTS = ARM4_DIR.parent / "vision" / "yolo11n.pt"


@dataclass(frozen=True)
class VisionView:
    frame: int
    images: tuple
    rows: tuple
    packet: dict | None
    status: str
    error_m: float | None = None
    truth_world_m: tuple | None = None


class Stereo:
    def __init__(self, snapshot, *, config=CONFIG, weights=WEIGHTS):
        self.config, self.weights = config, weights
        self.snapshot = snapshot
        self.session, self.model = snapshot.session, snapshot.scene.model
        self.view = VisionView(0, (), ([], []), None, "正在启动双目")
        self.selection = self.clear = None
        self.paused = False
        self.end = Event()
        self.results = deque(maxlen=1800)
        self.thread = Thread(target=self._run, name="Stereo", daemon=True)
        self.thread.start()

    def _run(self):
        rig = None
        try:
            with open(self.config, encoding="utf-8") as file:
                config = yaml.safe_load(file)
            size = config.get("camera", {})
            rig = Rig(size.get("width", 640), size.get("height", 480), model=self.model)
            tracker = LocalizationService(rig, config, self.weights)
            next_frame = monotonic()
            while not self.end.is_set():
                if self.selection:
                    left, right, frame = self.selection
                    self.selection = None
                    selected = tracker.select_target(left, right, frame, allow_cached=True)
                    self.view = VisionView(tracker.frame_id, tracker.images, tracker.rows, None,
                                           selected.get("reason", selected["state"]),
                                           truth_world_m=self.view.truth_world_m)
                    if selected["state"] == "TRACKING":
                        self.paused = False
                if self.clear:
                    self.clear = False
                    tracker.clear_target()
                if (self.paused or monotonic() < next_frame) and tracker.images is not None:
                    self.end.wait(.01)
                    continue
                rig.update_snapshot(self.snapshot)
                packet = tracker.process()
                row = evaluate(rig, packet)
                if tracker.binding:
                    self.results.append(row)
                truth = tuple(row[f"truth_{axis}_world_m"] for axis in "xyz")
                self.view = VisionView(tracker.frame_id, tracker.images, tracker.rows, packet,
                                       packet["state"], row.get("norm_world_m"), truth)
                next_frame = monotonic() + 1/float(size.get("target_pair_fps", 30))
        except Exception as error:
            self.view = VisionView(0, (), ([], []), None, f"双目失败：{error}")
        finally:
            if rig:
                rig.close()

    def close(self):
        self.end.set()
        self.thread.join(2.)

    def export(self, directory):
        rows = self.results.copy()
        if not rows:
            raise ValueError("选择目标后再导出评估")
        path = Path(directory) / f"vision-{uuid4().hex[:12]}"
        path.mkdir(parents=True)
        write_metrics(path, list(rows))
        return path
