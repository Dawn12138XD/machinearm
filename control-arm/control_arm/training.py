"""Independent training GUI/CLI using the migrated PPO and SAC backends."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from .backend.arm4_models import VARIANTS
from .records import ROOT, Archive, atomic_write


def command(algo, scene, steps, output, device, pose=False, resume=False, quick=False, stop_file=None):
    if algo == "sac" and (scene != "arm4" or pose):
        raise ValueError("SAC 使用原版 arm4 和位置目标")
    args = [sys.executable, "-u", "-m", f"control_arm.backend.{algo}.train", "--total_steps",
            str(steps), "--output", str(Path(output).resolve()), "--device", device]
    if algo == "ppo":
        args.extend(("--arm4-variant", scene))
        if pose:
            args.append("--pose_mode")
    if not resume:
        args.append("--no_resume")
    if stop_file:
        args.extend(("--stop-file", str(stop_file)))
    if quick:
        args.extend(("--batch_size", "4", "--buffer_size", "8", "--max_episode_steps", "8"))
        args.extend(("--update_epochs", "1") if algo == "ppo" else ("--start_steps", "1"))
    return args


def evaluate(algorithm, scene, path, episodes):
    if episodes < 1:
        raise ValueError("评估回合数须为正数")
    import numpy as np
    import torch
    from .policy import _actor, contract, read_checkpoint
    from .backend.ppo.arm_env import ArmEnv as PpoEnv
    from .backend.sac.arm_env import ArmEnv as SacEnv
    torch.set_num_threads(1)
    state = read_checkpoint(path)
    fields = state.get("extra_info", {}).get("deployment_contract")
    if not fields or fields != contract(scene, "arm", algorithm, fields["pose_mode"], fields["residual_rad"]):
        raise ValueError("检查点与评估模型或动作契约不匹配")
    predictor = _actor(algorithm, fields["inputs"], state)
    environment = (PpoEnv if algorithm == "PPO" else SacEnv)(
        model_name=scene.name, pose_mode=fields["pose_mode"], delta_q_max=fields["residual_rad"],
        unified_constraints=True)
    errors, successes = [], 0
    try:
        with torch.inference_mode():
            for seed in range(10000, 10000+episodes):
                obs, _ = environment.reset(seed=seed)
                terminated = truncated = False
                while not (terminated or truncated):
                    action = predictor(torch.from_numpy(obs)).numpy()
                    obs, _, terminated, truncated, info = environment.step(action)
                errors.append(float(info["dist_mm"]))
                successes += bool(terminated)
    finally:
        environment.close()
    return dict(episodes=episodes, seed_start=10000, mean_error_mm=float(np.mean(errors)),
                rmse_mm=float(np.sqrt(np.mean(np.square(errors)))),
                max_error_mm=max(errors), successes=successes)


def gui(smoke=False):
    if smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore as C, QtWidgets as W, QtGui as G
    from .app import STYLE
    from .pages import choose_file
    from .widgets import button, label, row, spin

    class Trainer(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Control Arm · 强化学习训练")
            self.resize(920, 680)
            self.setStyleSheet(STYLE)
            host = W.QWidget()
            self.setCentralWidget(host)
            layout = W.QVBoxLayout(host)
            layout.addWidget(label("强化学习训练", "pageTitle"))
            self.algo, self.scene, self.device = (W.QComboBox() for _ in range(3))
            self.algo.addItems(("PPO", "SAC"))
            self.scene.addItems(VARIANTS)
            self.device.addItems(("auto", "cpu", "cuda"))
            self.steps = spin(1, 100_000_000, 200000, 0, 1000)
            self.pose = W.QCheckBox("位姿任务")
            layout.addLayout(row(label("算法"), self.algo, label("训练模型"), self.scene,
                                 label("设备"), self.device))
            layout.addLayout(row(label("采样步数"), self.steps, self.pose))
            self.run_path = W.QLineEdit()
            self.run_path.setPlaceholderText("留空创建新运行。续训时填写已有运行目录。")
            layout.addWidget(self.run_path)
            self.resume = W.QCheckBox("从该运行目录的检查点续训")
            layout.addWidget(self.resume)
            self.output = W.QPlainTextEdit()
            self.output.setReadOnly(True)
            self.output.setMaximumBlockCount(3500)
            self.log = label("待机")
            self.begin = button("开始训练", self.train, True)
            self.stop = button("停止并保存", self.stop_training)
            self.stop.setEnabled(False)
            self.eval_button = button("评估检查点", lambda: self.checkpoint("evaluate", "评估"))
            self.pack = button("导出部署策略", lambda: self.checkpoint("export", "导出"))
            layout.addLayout(row(self.begin, self.stop, self.eval_button, self.pack))
            layout.addWidget(self.log)
            layout.addWidget(self.output, 1)
            self.process = C.QProcess(self)
            self.process.setProcessChannelMode(C.QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read)
            self.process.finished.connect(self.finished)
            self.process.errorOccurred.connect(self.process_error)
            self.process.setWorkingDirectory(str(ROOT.parent))
            self.stop_file = None
            self.job = None

        def start(self, args, action):
            self.job = action
            self.output.clear()
            for widget in (self.begin, self.eval_button, self.pack):
                widget.setEnabled(False)
            self.stop.setEnabled(action == "训练")
            self.log.setText(action+"中")
            self.process.start(args[0], args[1:])

        def train(self):
            try:
                path = Path(self.run_path.text()).resolve() if self.run_path.text() else ROOT/"training"/uuid4().hex
                if self.resume.isChecked() != (path/"latest_model.pt").is_file():
                    raise ValueError("请给续训选择有检查点的目录，或用空目录开始新训练")
                self.stop_file = path / (".stop-"+uuid4().hex)
                args = command(self.algo.currentText().lower(), self.scene.currentText(),
                               int(self.steps.value()), path, self.device.currentText(),
                               self.pose.isChecked(), self.resume.isChecked(), stop_file=self.stop_file)
                self.run_path.setText(str(path))
                self.start(args, "训练")
            except (OSError, ValueError) as error:
                self.log.setText(str(error))

        def stop_training(self):
            if self.job == "训练" and self.stop_file is not None:
                atomic_write(self.stop_file, b"stop")
                self.log.setText("已请求保存并停止")
                self.stop.setEnabled(False)

        def checkpoint(self, action, label_text):
            suggested = Path(self.run_path.text()) / "latest_model.pt" if self.run_path.text() else ROOT
            check = choose_file(self, label_text+"检查点", "Checkpoint (*.pt)", suggested)
            if check:
                args = [sys.executable, "-u", "-m", "control_arm.training", action, "--algo",
                        self.algo.currentText().lower(), "--scene", self.scene.currentText(),
                        "--checkpoint", check, "--episodes", "5"]
                self.start(args, label_text)

        def read(self):
            output = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
            self.output.moveCursor(G.QTextCursor.MoveOperation.End)
            self.output.insertPlainText(output)
            self.output.ensureCursorVisible()

        def finished(self, code, _):
            self.read()
            self.log.setText(f"{self.job}结束 · 退出码 {code}")
            for widget in (self.begin, self.eval_button, self.pack):
                widget.setEnabled(True)
            self.stop.setEnabled(False)
            if self.stop_file is not None:
                self.stop_file.unlink(missing_ok=True)
                self.stop_file = None
            self.job = None

        def process_error(self, error):
            if error == C.QProcess.ProcessError.FailedToStart:
                self.finished(1, None)
            self.log.setText(self.process.errorString())

        def closeEvent(self, event):
            if self.process.state() != C.QProcess.ProcessState.NotRunning:
                if self.job == "训练":
                    self.stop_training()
                event.ignore()
                return
            super().closeEvent(event)

    app = W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = Trainer()
    window.show()
    if smoke:
        C.QTimer.singleShot(250, window.close)
        print("Training GUI smoke passed")
    return app.exec()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    sub = parser.add_subparsers(dest="action")
    for action in ("train", "evaluate", "export"):
        part = sub.add_parser(action)
        part.add_argument("--algo", choices=("ppo", "sac"), required=True)
        part.add_argument("--scene", choices=VARIANTS, default="arm4")
        if action == "train":
            part.add_argument("--steps", type=int, required=True)
            part.add_argument("--output", type=Path, required=True)
            part.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            part.add_argument("--pose", action="store_true")
            part.add_argument("--resume", action="store_true")
            part.add_argument("--quick", action="store_true", help="小批量训练检查")
        else:
            part.add_argument("--checkpoint", type=Path, required=True)
            part.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        if args.action == "train":
            if args.steps < 1:
                parser.error("--steps 必须为正数")
            exists = (args.output / "latest_model.pt").is_file()
            if exists != args.resume:
                parser.error("续训需对应现有检查点，新训练需选择空目录")
            return subprocess.call(command(args.algo, args.scene, args.steps, args.output.resolve(),
                                           args.device, args.pose, args.resume, args.quick), cwd=ROOT.parent)
        if args.action:
            from .model import Scene
            scene = Scene(args.scene)
            results = evaluate(args.algo.upper(), scene, args.checkpoint, args.episodes)
            if args.action == "evaluate":
                print(json.dumps(results))
            else:
                from .policy import create_package
                print(create_package(scene, args.algo.upper(), args.checkpoint, Archive(),
                                     evaluation=results))
            return 0
        return gui(args.smoke)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
