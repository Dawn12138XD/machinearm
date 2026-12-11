"""Standalone main-platform entry point."""
import argparse
import os
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Control Arm 机械臂工作台")
    parser.add_argument("--scene", default=None, help="内置场景、model:<版本> 或 scene:<版本>")
    parser.add_argument("--mode", choices=("simulation", "hardware"), default="simulation")
    parser.add_argument("--page", choices=("overview", "joint", "spatial", "calibration",
                                          "monitor", "vision", "models", "algorithms", "hardware"),
                        default="overview")
    parser.add_argument("--legacy", choices=("ppo", "sac"))
    parser.add_argument("--start-vision", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="打开并验证各页面后自动退出，不连接设备")
    args = parser.parse_args(argv)
    if args.smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets as W, QtCore as C
    from .app import PAGES, TITLE, Window
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName(TITLE)
    app.setStyle("Fusion")
    pages = dict(zip(("overview", "joint", "spatial", "calibration", "monitor", "vision",
                      "models", "algorithms", "hardware"), PAGES))
    window = Window(args.scene or ("arm4" if args.legacy else "dual"), args.mode,
                    pages[args.page], legacy=args.legacy, start_vision=args.start_vision,
                    restore_workspace=args.scene is None and not args.legacy and
                    not args.smoke and args.mode == "simulation" and not args.start_vision)
    window.show()
    if args.smoke:
        from time import monotonic
        transitions = iter(PAGES)
        deadline = monotonic()+30

        def advance():
            page = next(transitions, None)
            if page is not None:
                window.open_page(page)
                C.QTimer.singleShot(110, advance)
                return
            policy_ready = not args.legacy or "策略已加载" in window.worker.view.status
            stereo = window.pages["视觉"].stereo
            vision_ready = not args.start_vision or stereo and bool(stereo.view.images)
            if (not policy_ready or not vision_ready) and monotonic() < deadline:
                C.QTimer.singleShot(250, advance)
                return
            if (window.render_error or not policy_ready or not vision_ready
                    or not window.viewport.renderer or window.viewport.pixmap().isNull()):
                print(f"UI smoke failed: {window.render_error}", file=sys.stderr)
                window.close()
                app.exit(1)
            else:
                print(f"UI smoke passed: {len(PAGES)} pages; fixed MuJoCo viewport rendered")
                window.close()
                app.exit(0)

        C.QTimer.singleShot(150, advance)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
