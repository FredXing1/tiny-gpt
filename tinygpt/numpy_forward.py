"""NumPy 复现前向计算：与 PyTorch 实现交叉验证，并导出注意力矩阵用于可视化。

权重直接来自 PyTorch state_dict（torch Linear 的权重形状是 (out, in)，
所以这里全部写 x @ W.T）。这条路径逼着你把每一步矩阵运算写明白：
嵌入、位置、注意力、掩码、softmax、GELU、层归一化，一个都不能糊。
"""

from __future__ import annotations

import math

import numpy as np


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


class NumpyGPT:
    def __init__(self, params: dict[str, np.ndarray], config: dict) -> None:
        self.p = params
        self.config = config
        self.n_layer = config["n_layer"]
        self.n_head = config["n_head"]
        self.d_model = config["d_model"]
        self.head_dim = config["d_model"] // config["n_head"]

    @classmethod
    def from_torch(cls, model, config: dict | None = None) -> NumpyGPT:
        state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
        state.pop("lm_head.weight", None)  # 与 wte 共享，取一份即可
        cfg = config or model.config.to_dict()
        return cls(state, cfg)

    def _attention(self, x: np.ndarray, layer: int) -> tuple[np.ndarray, np.ndarray]:
        p, H, hd = self.p, self.n_head, self.head_dim
        T, C = x.shape

        qkv = x @ p[f"blocks.{layer}.attn.qkv.weight"].T
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(T, H, hd).transpose(1, 0, 2)  # (H, T, hd)
        k = k.reshape(T, H, hd).transpose(1, 0, 2)
        v = v.reshape(T, H, hd).transpose(1, 0, 2)

        att = (q @ k.transpose(0, 2, 1)) / math.sqrt(hd)  # (H, T, T)
        causal = np.tril(np.ones((T, T), dtype=bool))
        att = np.where(causal, att, -np.inf)
        att = softmax(att, axis=-1)

        y = att @ v  # (H, T, hd)
        y = y.transpose(1, 0, 2).reshape(T, C)
        return y @ p[f"blocks.{layer}.attn.proj.weight"].T, att

    def forward(self, ids: list[int]):
        """返回 (logits (T, V), 注意力矩阵列表，每层一个 (H, T, T))。"""
        p = self.p
        T = len(ids)
        x = p["wte.weight"][ids] + p["wpe.weight"][:T]

        attentions: list[np.ndarray] = []
        for layer in range(self.n_layer):
            h = layer_norm(x, p[f"blocks.{layer}.ln_1.weight"], p[f"blocks.{layer}.ln_1.bias"])
            attn_out, att = self._attention(h, layer)
            attentions.append(att)
            x = x + attn_out

            h = layer_norm(x, p[f"blocks.{layer}.ln_2.weight"], p[f"blocks.{layer}.ln_2.bias"])
            h = gelu_tanh(h @ p[f"blocks.{layer}.mlp.c_fc.weight"].T)
            x = x + h @ p[f"blocks.{layer}.mlp.c_proj.weight"].T

        x = layer_norm(x, p["ln_f.weight"], p["ln_f.bias"])
        return x @ p["wte.weight"].T, attentions
