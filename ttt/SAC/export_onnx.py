# -*- coding: utf-8 -*-
"""
SAC Actor 策略网络 ONNX 格式轻量化导出工具
==========================================
"""

import os
import sys
if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import numpy as np
import torch
import onnx
import onnxruntime as ort

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from sac_agent import Actor


class ActorExportWrapper(torch.nn.Module):
    """提取纯 Actor 确定性均值推断部分用于 ONNX 部署"""
    def __init__(self, actor: Actor):
        super().__init__()
        self.actor = actor

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        mu, _ = self.actor(state)
        return torch.tanh(mu)


def export_onnx(model_path: str, output_path: str, state_dim: int = 31, action_dim: int = 7):
    print("=" * 65)
    print("       SAC Actor 策略网络标准 ONNX 轻量化导出工具       ")
    print("=" * 65)
    print(f" [输入 PyTorch 权重]: {model_path}")
    print(f" [输出 ONNX 模型]  : {output_path}")

    actor = Actor(state_dim, action_dim).to("cpu")

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        actor_weights = checkpoint.get("actor", checkpoint)
        actor.load_state_dict(actor_weights)
        print("成功载入 PyTorch 权重。")
    else:
        print(f"[警告] 未找到指定权重 {model_path}，将导出随机初始化网络。")

    actor.eval()
    export_module = ActorExportWrapper(actor)
    export_module.eval()

    dummy_input = torch.randn(1, state_dim, dtype=torch.float32)

    torch.onnx.export(
        export_module,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["state"],
        output_names=["action"],
        dynamic_axes={"state": {0: "batch_size"}, "action": {0: "batch_size"}},
    )
    print(f"ONNX 模型导出成功: {output_path}")

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX 静态计算图校验通过！")

    ort_session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {"state": dummy_input.numpy()}
    ort_outs = ort_session.run(None, ort_inputs)

    with torch.no_grad():
        torch_out = export_module(dummy_input).numpy()

    max_diff = float(np.max(np.abs(torch_out - ort_outs[0])))
    print(f"PyTorch 与 ONNX Runtime 输出最大绝对误差: {max_diff:.8e}")
    assert max_diff < 1e-5, "数值对齐校验失败，误差超标！"
    print("数值对齐校验完全通过 (一致性 < 1e-5)！可安全在生产端部署。")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Export SAC Actor to ONNX")
    parser.add_argument("--model", type=str, default="", help="待导出模型路径")
    parser.add_argument("--output", type=str, default="", help="ONNX 输出路径")

    args = parser.parse_args()

    model_path = args.model
    if not model_path:
        best_p = os.path.join(CURRENT_DIR, "checkpoints", "best_model.pt")
        latest_p = os.path.join(CURRENT_DIR, "checkpoints", "latest_model.pt")
        model_path = best_p if os.path.exists(best_p) else latest_p

    output_path = args.output
    if not output_path:
        output_path = os.path.join(CURRENT_DIR, "checkpoints", "actor.onnx")

    export_onnx(model_path, output_path, state_dim=31, action_dim=7)


if __name__ == "__main__":
    main()
