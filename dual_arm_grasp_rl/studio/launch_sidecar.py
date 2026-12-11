"""启动 MuJoCo Studio Sidecar 守护进程（兼容 mujoco_studio 4.1.0 的 WebViewer.port 探测）。"""

from __future__ import annotations

import pathlib
import runpy
import sys

STUDIOD_SCRIPTS = (
    pathlib.Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "robotics"
    / "skills"
    / "mujoco-studio-sidecar"
    / "scripts"
)
if str(STUDIOD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STUDIOD_SCRIPTS))

from mujoco.studio import messages, plugin  # noqa: E402
from studiod import plugins as studiod_plugins  # noqa: E402

_orig_on_viewer_init = studiod_plugins.DaemonViewerPlugin.on_viewer_init
_orig_on_build_gui = studiod_plugins.DaemonViewerPlugin.on_build_gui


@messages.handler(priority=messages.Priority.CRITICAL)
def _patched_on_viewer_init(self, event: plugin.ViewerInitEvent) -> None:
    _orig_on_viewer_init(self, event)
    port = getattr(event.viewer, "port", 0) or getattr(event.viewer, "http_port", 0)
    if port:
        self._daemon_state.set_viewer_http_port(int(port))


@messages.handler(priority=messages.Priority.LIBRARY)
def _patched_on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    if self._daemon_state.wait_for_viewer_http_port(timeout=0.0) <= 0:
        viewer = getattr(self, "viewer", None)
        port = getattr(viewer, "port", 0) if viewer is not None else 0
        if port:
            self._daemon_state.set_viewer_http_port(int(port))
    _orig_on_build_gui(self, event)


studiod_plugins.DaemonViewerPlugin.on_viewer_init = _patched_on_viewer_init
studiod_plugins.DaemonViewerPlugin.on_build_gui = _patched_on_build_gui

if __name__ == "__main__":
    workspace_dir = str(pathlib.Path(__file__).resolve().parent)
    sys.argv = [
        str(STUDIOD_SCRIPTS / "studiod.py"),
        f"--workspace_dir={workspace_dir}",
        "--compact_ui",
        *sys.argv[1:],
    ]
    runpy.run_path(str(STUDIOD_SCRIPTS / "studiod.py"), run_name="__main__")
