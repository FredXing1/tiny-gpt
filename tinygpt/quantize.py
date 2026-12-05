"""INT8 逐行量化：absmax 缩放 + 四舍五入，量化误差评估。

逐行（per-output-channel）而不是逐个张量，是为了给每一行独立分配动态
范围：某一行权重幅度特别大时不会把其他行的分辨率挤没。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(int8 权重, 每行缩放系数)。仅处理 2D 权重。"""
    w = weight.detach().cpu().float()
    absmax = w.abs().max(dim=1, keepdim=True).values.clamp_min(1e-8)
    scale = absmax / 127.0
    q = torch.round(w / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.squeeze(1)


def quantize_state_dict(state_dict: dict) -> dict:
    """量化所有 2D 权重；LayerNorm 的一维参数与 buffer 原样保留。"""
    out: dict = {}
    for name, tensor in state_dict.items():
        t = tensor.detach().cpu()
        if t.dim() == 2 and name.endswith("weight"):
            q, scale = quantize_weight(t)
            out[name] = {"q": q.numpy(), "scale": scale.numpy()}
        else:
            out[name] = {"raw": t.float().numpy()}
    return out


def dequantize_state_dict(quantized: dict) -> dict:
    restored: dict = {}
    for name, entry in quantized.items():
        if "q" in entry:
            restored[name] = torch.from_numpy(entry["q"]).float() * torch.from_numpy(entry["scale"]).unsqueeze(1)
        else:
            restored[name] = torch.from_numpy(entry["raw"])
    return restored


def export_npz(quantized: dict, config: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for name, entry in quantized.items():
        if "q" in entry:
            arrays[f"{name}::q"] = entry["q"]
            arrays[f"{name}::scale"] = entry["scale"]
        else:
            arrays[f"{name}::raw"] = entry["raw"]
    arrays["::config"] = np.frombuffer(
        __import__("json").dumps(config, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
    )
    np.savez_compressed(path, **arrays)


def load_npz(path: str | Path) -> tuple[dict, dict]:
    import json

    data = np.load(path)
    config = json.loads(bytes(data["::config"]).decode("utf-8"))
    quantized: dict = {}
    for key in data.files:
        if key == "::config":
            continue
        name, kind = key.rsplit("::", 1)
        quantized.setdefault(name, {})[kind] = data[key]
    return quantized, config


def quantization_error(original: torch.Tensor) -> dict:
    """量化再反量化后与原始权重的误差统计。"""
    q, scale = quantize_weight(original)
    restored = q.float() * scale.unsqueeze(1)
    diff = (original.float() - restored).abs()
    rel_l2 = diff.norm() / original.float().norm().clamp_min(1e-8)
    return {
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "relative_l2": float(rel_l2),
    }
