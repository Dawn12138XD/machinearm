"""双臂任意点位抓取 Studio 视口侧边栏 Dear ImGui 插件。"""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """提供课程阶段、支撑台高度调节、策略开关与双臂抓取遥测面板。"""

    stage: int = 2
    seed: int = 0
    left_z: float = 0.42
    right_z: float = 0.46
    grip_close: bool = False
    run_policy: bool = False
    telemetry: user_messages.GraspTelemetry = user_messages.GraspTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.GraspTelemetry) -> None:
        self.telemetry = snapshot

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.GraspSceneConfig(
                stage=self.stage,
                seed=self.seed,
                left_z=self.left_z,
                right_z=self.right_z,
                grip_close=self.grip_close,
                run_policy=self.run_policy,
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "Dual-Arm Grasp###DualArmGraspWindow", self.window_open
        )
        try:
            if not expanded:
                return
            changed = False

            st_ch, stage_val = imgui.SliderInt("Stage (0-2)", self.stage, 0, 2)
            if st_ch:
                self.stage = stage_val
                changed = True

            sd_ch, seed_val = imgui.InputInt("Seed", self.seed)
            if sd_ch:
                self.seed = max(0, seed_val)
                changed = True

            lz_ch, self.left_z = imgui.SliderFloat("Left Z (m)", self.left_z, 0.34, 0.52)
            rz_ch, self.right_z = imgui.SliderFloat("Right Z (m)", self.right_z, 0.34, 0.52)
            gc_ch, self.grip_close = imgui.Checkbox("Close Grippers", self.grip_close)
            rp_ch, self.run_policy = imgui.Checkbox("Run Trained Policy", self.run_policy)
            if changed or lz_ch or rz_ch or gc_ch or rp_ch:
                self._send_config()

            if imgui.Button("Randomize & Reset"):
                self.seed += 1
                self._send_config()
            imgui.SameLine()
            if imgui.Button("Reload Weights"):
                self.viewer.send_to_sim(user_messages.ReloadPolicyEvent())

            imgui.Separator()
            t = self.telemetry
            imgui.TextUnformatted(f"Policy: {t.policy_loaded}")
            imgui.TextUnformatted(f"Sim time: {t.sim_time:.2f} s")
            imgui.TextUnformatted(f"Left  dist: {t.left_dist:.3f} m | lift: {t.left_lift:.3f} m")
            imgui.TextUnformatted(f"Right dist: {t.right_dist:.3f} m | lift: {t.right_lift:.3f} m")
        finally:
            imgui.End()
