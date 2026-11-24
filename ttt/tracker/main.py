"""MuJoCo viewer input -> physics -> stereo RGB -> inference -> error and logs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .service import LocalizationService
from .simulation import HERE, Rig

# Terminal output is independent of the per-frame recording rate.
ERROR_REPORT_PERIOD_S = 0.2


def check_camera(rig):
    for side, rgb in zip(("left", "right"), rig.capture()):
        camera = rig.data.camera(side)
        point = rig.camera[:3, :3].T @ (rig.data.site("target_center").xpos - camera.xpos)
        projected = rig.intrinsics @ (point / point[2])
        red, green, blue = rgb.astype(int).transpose(2, 0, 1)
        ys, xs = np.where((red > 2*green) & (red > 2*blue) & (red > 60))
        if not len(xs):
            raise RuntimeError(f"{side}: projection target missing")
        rendered_center = np.array([(xs.min()+xs.max())/2, (ys.min()+ys.max())/2])
        if np.linalg.norm(rendered_center-projected[:2]) > 3:
            raise RuntimeError(f"{side}: projection mismatch: {projected[:2]} vs {rendered_center}")
        print(f"{side}: {rig.width}x{rig.height} expected {projected[:2]}, RGB {rendered_center}")


def run(rig, service, args, output):
    import cv2
    import mujoco
    import mujoco.viewer
    from . import evaluation, ui

    root = ui.joint_panel(rig) if rig.groups else None
    frames = []
    paused, packet, status = False, None, ""
    captured = False
    last_report, last_state = float("-inf"), None
    period = 1 / service.config["camera"]["target_pair_fps"]
    try:
        with ExitStack() as stack:
            viewer = stack.enter_context(mujoco.viewer.launch_passive(rig.model, rig.data, show_right_ui=False))
            with viewer.lock():
                viewer.cam.lookat[:] = [0.7, 0.0, 1.15]
                viewer.cam.azimuth = 120
                viewer.cam.elevation = -22
                viewer.cam.distance = 3.6
            drag_hint = "Double-click the ball, then Ctrl + right-drag. Add Shift for horizontal-plane motion."
            viewer.set_texts((None, None, "Move target", drag_hint))
            print(f"MuJoCo: {drag_hint}", flush=True)
            estimates = stack.enter_context((output / "estimates.jsonl").open("w", encoding="utf-8"))
            truth = stack.enter_context((output / "truth.jsonl").open("w", encoding="utf-8")) if args.evaluate else None
            while viewer.is_running():
                started = time.monotonic()
                if not paused or packet is None:
                    if not paused:
                        # MuJoCo sync applies native mouse perturbations to the mocap body.
                        viewer.sync()
                    if captured and not paused:
                        rig.step(1 / period)
                    else:
                        mujoco.mj_forward(rig.model, rig.data)
                    packet = service.process()
                    captured = True
                    estimates.write(json.dumps(packet, allow_nan=False) + "\n")
                    now = time.monotonic()
                    state = packet["state"], tuple(packet["reason_codes"])
                    report = packet["reacquired"] or state != last_state or now - last_report >= ERROR_REPORT_PERIOD_S
                    truth_stream = truth if packet["logical_target_id"] else None
                    if report or truth_stream is not None:
                        row = evaluation.evaluate(rig, packet, truth_stream, report=report)
                        if truth_stream is not None:
                            frames.append(row)
                    if report:
                        last_report, last_state = now, state
                    ui.show(service, packet, status)
                if root:
                    root.update()
                    if root.closed:
                        break
                key = cv2.waitKeyEx(max(1, round(1000*(period-time.monotonic()+started)))) & 255
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty("left", cv2.WND_PROP_VISIBLE) < 1 or cv2.getWindowProperty("right", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("p"):
                    paused = not paused
                    status = "PAUSED" if paused else ""
                if key == ord("c"):
                    service.clear_target()
                    status = ""
                    packet = None
                if key == ord("s") and service.models:
                    status = ui.select(service)
                    paused = bool(status)
                if paused and packet:
                    display = service.get_latest(service.config["quality"]["max_age_ms"]) or packet
                    ui.show(service, display, status)
    finally:
        cv2.destroyAllWindows()
        if root:
            root.destroy()
        if args.evaluate:
            evaluation.write_metrics(output, frames)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from ttt.arm4_models import VARIANTS

    parser.add_argument("--arm4-variant", choices=VARIANTS, default="arm4")
    parser.add_argument("--config", type=Path, default=HERE / "default.yaml")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--stereo-only", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--check-camera", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--fallback", action="store_true", help="render at 640x480")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["schema_version"] != "1.0":
        parser.error("Unsupported configuration schema version")
    weights = None
    if not (args.controls_only or args.check_camera):
        weights = (args.weights or args.config.parent / config["tracking"]["weights"]).resolve()
        if not weights.is_file():
            parser.error(f"Missing detector weights: {weights}. Supply --weights or use --controls-only.")
    camera = config["camera"]
    width, height = (640, 480) if args.fallback else (camera["width"], camera["height"])
    if not (0 < width <= 1280 and 0 < height <= 720 and camera["target_pair_fps"] > 0):
        parser.error("Image dimensions must fit the 1280x720 buffer and pair FPS must be positive")
    rig = Rig(width, height, dual=not args.stereo_only, model_name=args.arm4_variant)
    try:
        if args.check_camera:
            check_camera(rig)
        else:
            service = LocalizationService(rig, config, weights)
            output = HERE / "runs" / service.session
            output.mkdir(parents=True)
            (output / "metadata.json").write_text(json.dumps(service.metadata, indent=2), encoding="utf-8")
            print(f"Session output: {output}")
            run(rig, service, args, output)
    finally:
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
