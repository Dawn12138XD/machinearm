import argparse
import importlib.metadata as metadata
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_versions():
    return {normalize(dist.metadata["Name"]): dist.version for dist in metadata.distributions()}


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description="检查现有 Mac MuJoCo 环境，只安装缺失的软件包。")
    parser.add_argument("--apply", action="store_true", help="应用通过检查的安装计划")
    args = parser.parse_args()

    if sys.platform != "darwin":
        raise SystemExit("请用 Mac 上现有 MuJoCo 环境的 Python 运行。")
    print(f"Python {sys.version.split()[0]} | {sys.executable}", flush=True)
    packages = installed_versions()
    for name in ("mujoco", "torch", "numpy", "gymnasium", "gymnasium-robotics", "stable-baselines3"):
        print(f"{name}: {packages.get(name, 'missing')}", flush=True)
    if "mujoco" not in packages:
        raise SystemExit("当前 Python 环境缺少 MuJoCo。请核对解释器路径和原有安装。")
    import mujoco

    print(f"MuJoCo import: {mujoco.__version__}", flush=True)
    pip("check")
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        constraints = Path(directory) / "existing.txt"
        report = Path(directory) / "plan.json"
        constraints.write_text("\n".join(f"{name}==={version}" for name, version in sorted(packages.items())),
                               encoding="utf-8")
        pip("install", "--dry-run", "--no-cache-dir", "--only-binary=:all:", "--report", report,
            "--constraint", constraints, "--requirement", ROOT / "requirements.txt")
        plan = json.loads(report.read_text(encoding="utf-8"))["install"]
        names = [normalize(item["metadata"]["name"]) for item in plan]
        if any(name in packages or name == "mujoco" for name in names):
            raise SystemExit("解析结果尝试修改已有依赖或安装 MuJoCo，请检查上方计划。")
        if not plan:
            print("所需依赖已齐全。")
            return
        for item in plan:
            print(f"缺失：{item['metadata']['name']}=={item['metadata']['version']}", flush=True)
        if args.apply:
            # Install exactly the resolved wheel URLs, without resolving dependencies again.
            if installed_versions() != packages:
                raise SystemExit("检查期间依赖发生变化，请重新运行。")
            pip("install", "--no-cache-dir", "--no-deps", "--only-binary=:all:",
                *(item["download_info"]["url"] for item in plan))
            if any(installed_versions().get(name) != version for name, version in packages.items()):
                raise SystemExit("检测到原有依赖版本发生变化。")
            pip("check")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"pip 检查或安装失败，退出码 {exc.returncode}。请查看上方输出。") from None
