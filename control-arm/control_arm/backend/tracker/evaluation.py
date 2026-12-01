"""Independent evaluation: truth site -> same-frame error -> aggregate metrics."""
import csv
import json

import numpy as np

from .simulation import BALL_SITE


def evaluate(rig, packet, truth_log=None, *, report=False):
    truth = rig.data.site(BALL_SITE).xpos.copy()
    camera_truth = rig.camera[:3, :3].T @ (truth - rig.camera[:3, 3])
    record = dict(session_id=packet["session_id"], frame_id=packet["frame_id"],
                  center_world_m=truth.tolist(), center_camera_m=camera_truth.tolist())
    if truth_log is not None:
        truth_log.write(json.dumps(record) + "\n")
    row = dict(frame_id=packet["frame_id"], state=packet["state"], valid=packet["valid"])
    row.update({f"truth_{axis}_world_m": float(value) for axis, value in zip("xyz", truth)})
    if packet["valid"]:
        row.update({f"estimate_{axis}_world_m": value
                    for axis, value in zip("xyz", packet["position_world_m"])})
        for suffix, center in (("world", truth), ("camera", camera_truth)):
            error = np.asarray(packet[f"position_{suffix}_m"]) - center
            row.update({f"{axis}_{suffix}_m": float(value) for axis, value in zip("xyz", error)})
            row[f"norm_{suffix}_m"] = float(np.linalg.norm(error))
    if report:
        print_error(packet, camera_truth, row)
    return row


def print_error(packet, camera_truth, row):
    truth = ", ".join(f"{value:+.3f}" for value in camera_truth)
    prefix = f'[frame {packet["frame_id"]} | left optical] truth_m=({truth})'
    if not row["valid"]:
        status = ", ".join(packet["reason_codes"]) or row["state"]
        print(f"{prefix}  estimate_m=--  delta_mm=--  [{status}]", flush=True)
        return
    estimate = ", ".join(f"{value:+.3f}" for value in packet["position_camera_m"])
    delta = ", ".join(f'{1000 * row[f"{axis}_camera_m"]:+.1f}' for axis in "xyz")
    reacquired = "  [REACQUIRED]" if packet.get("reacquired") else ""
    print(f'{prefix}  estimate_m=({estimate})  delta_mm=({delta})'
          f'  norm_mm={1000 * row["norm_camera_m"]:.1f}{reacquired}', flush=True)


def write_metrics(directory, rows):
    errors = [
        f"{axis}_{frame}_m" for frame in ("world", "camera") for axis in ("x", "y", "z", "norm")]
    coordinates = [f"{source}_{axis}_world_m" for source in ("truth", "estimate") for axis in "xyz"]
    with (directory / "errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_id", "state", "valid", *errors, *coordinates])
        writer.writeheader()
        writer.writerows(rows)
    valid = [row for row in rows if row["valid"]]
    lost = [row["state"] == "LOST" for row in rows]
    report = dict(frames=len(rows), matched_frames=len(valid),
                  valid_rate=len(valid)/len(rows) if rows else None,
                  lost_frames=sum(lost), loss_episodes=sum(
                      value and (i == 0 or not lost[i-1]) for i, value in enumerate(lost)))
    for field in errors:
        values = np.array([row[field] for row in valid])
        report[field] = dict(count=len(values), bias=float(values.mean()) if valid else None,
                             mae=float(np.abs(values).mean()) if valid else None,
                             rmse=float(np.sqrt(np.mean(values**2))) if valid else None,
                             max_abs=float(np.abs(values).max()) if valid else None,
                             p50_abs=float(np.median(np.abs(values))) if valid else None,
                             p95_abs=float(np.percentile(np.abs(values), 95)) if valid else None)
    (directory / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
