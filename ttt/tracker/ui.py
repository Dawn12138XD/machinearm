"""Keyboard/ROI -> service transaction; joint sliders -> native arm4 actuators."""
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from ttt.interaction_panel import JOINT_NAMES


def joint_panel(rig):
    root = tk.Tk()
    root.title("arm4 dual-arm joint control")
    root.protocol("WM_DELETE_WINDOW", lambda: setattr(root, "closed", True))
    root.closed = False

    def build(side, ids, column):
        frame = ttk.LabelFrame(root, text=side.title(), padding=8)
        frame.grid(row=0, column=column, sticky="nsew")
        enabled = tk.BooleanVar(root, False)
        controls = []

        def toggle():
            rig.enable(side, enabled.get())
            for index, scale in controls:
                if enabled.get():
                    scale.configure(state="normal")
                    scale.set(np.rad2deg(rig.data.ctrl[index]))
                else:
                    scale.configure(state="disabled")

        ttk.Checkbutton(frame, text="Enable servos", variable=enabled, command=toggle).pack()
        for offset, index in enumerate(ids):
            name = JOINT_NAMES[offset] if offset < len(JOINT_NAMES) else ("J8", "Gripper")
            lower, upper = np.rad2deg(rig.model.actuator_ctrlrange[index])

            def command(value, actuator=index):
                if enabled.get():
                    rig.data.ctrl[actuator] = np.deg2rad(float(value))

            slider = tk.Scale(frame, label=f"{name[0]} ({name[1]}) [deg]",
                              from_=lower, to=upper, resolution=.1, orient="horizontal",
                              length=245, command=command, state="disabled")
            slider.pack(fill="x")
            controls.append((index, slider))

    for column, (side, ids) in enumerate(rig.groups.items()):
        build(side, ids, column)
    return root


def annotate(image, rows, selected=None):
    view = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for row in rows:
        x1, y1, x2, y2 = map(round, row["bbox_xyxy_px"])
        color = (0, 255, 0) if selected and row["track_id"] == selected["track_id"] else (0, 190, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        cv2.circle(view, tuple(map(round, row["center_px"])), 3, color, -1)
        cv2.putText(view, f'{row["track_id"]} {row["detection_confidence"]:.2f}',
                    (x1, max(15, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    return view


def show(service, packet, status):
    for side, image, rows in zip(("left", "right"), service.images, service.rows):
        view = annotate(image, rows, packet[side])
        xyz = packet["position_world_m"]
        label = f'{status or packet["state"]} | S: select  P: pause  C: clear  Q: quit'
        cv2.putText(view, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        detail = f'W {np.round(xyz, 3)} m | d={packet["disparity_px"]:.1f} px' if xyz else " ".join(packet["reason_codes"])
        cv2.putText(view, detail, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        cv2.imshow(side, view)


def select(service):
    rois = []
    try:
        for side, image, rows in zip(("left", "right"), service.images, service.rows):
            roi = cv2.selectROI("Select " + side, annotate(image, rows), showCrosshair=True)
            if not roi[2] or not roi[3]:
                return "SELECTION_CANCELLED"
            rois.append(roi)
        result = service.select_target(*rois, service.frame_id)
        return result.get("reason", "")
    finally:
        for side in ("left", "right")[:len(rois)+1]:
            try:
                cv2.destroyWindow("Select " + side)
            except cv2.error:
                pass
