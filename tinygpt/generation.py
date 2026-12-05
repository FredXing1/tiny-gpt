"""采样循环：缓存与无缓存两条生成路径。

temperature <= 0 时退化为贪心（argmax），便于做确定性测试：
带 KV Cache 与全量重算两条路径必须产生完全相同的 token 序列。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _sample_next(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    logits = logits[:, -1, :]
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        top_values, _ = torch.topk(logits, k, dim=-1)
        logits = logits.masked_fill(logits < top_values[:, [-1]], float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model,
    idx: torch.Tensor,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 0,
    use_cache: bool = True,
):
    """idx: (B, T) 起始序列，返回追加了 max_new_tokens 个 token 的序列。"""
    model.eval()
    idx = idx.clone()
    past_kv = None
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        if use_cache and past_kv is not None:
            inp, offset = idx[:, -1:], idx.shape[1] - 1
        else:
            if idx.shape[1] > block_size:
                # 超出上下文窗口：滑窗截断，位置按窗口内编号（固定 wpe 无法外推）
                inp, offset = idx[:, -block_size:], 0
            else:
                inp, offset = idx, 0
        logits, past_kv = model(inp, past_kv=past_kv if use_cache else None, pos_offset=offset)
        if idx.shape[1] >= block_size:  # 窗口将满，缓存失效，退回滑窗全量重算
            past_kv = None
        idx = torch.cat([idx, _sample_next(logits, temperature, top_k)], dim=1)
    return idx


@torch.no_grad()
def generate_no_cache(model, idx: torch.Tensor, **kwargs) -> torch.Tensor:
    return generate(model, idx, use_cache=False, **kwargs)
