"""KV Cache 加速基准：同一模型、同一序列，对比缓存与全量重算的生成耗时。

    python scripts/benchmark_kv.py --checkpoint checkpoints/model.pt
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tinygpt.generation import generate  # noqa: E402
from tinygpt.model import GPT, GPTConfig  # noqa: E402


def load_model(path: Path):
    if path.suffix == ".npz":
        from tinygpt.quantize import dequantize_state_dict, load_npz

        quantized, config = load_npz(path)
        model = GPT(GPTConfig.from_dict(config))
        model.load_state_dict(dequantize_state_dict(quantized))
        return model
    payload = torch.load(path, map_location="cpu")
    model = GPT(GPTConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return model


def get_model(checkpoint: Path):
    for candidate in (checkpoint, checkpoint.parent / "model_int8.npz"):
        if candidate.exists():
            print(f"已加载权重：{candidate}")
            return load_model(candidate)
    print("未找到权重，使用随机初始化模型（只测速度不测质量）")
    return GPT(GPTConfig(vocab_size=2000))


def time_generate(model, start: torch.Tensor, new_tokens: int, use_cache: bool) -> float:
    # 预热一次，排除首次调用的初始化开销
    generate(model, start, max_new_tokens=2, temperature=0, use_cache=use_cache)
    t0 = time.perf_counter()
    generate(model, start, max_new_tokens=new_tokens, temperature=0, use_cache=use_cache)
    return time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "model.pt"))
    parser.add_argument("--new-tokens", type=int, default=64)
    args = parser.parse_args()

    path = Path(args.checkpoint)
    model = get_model(path)
    model.eval()

    print(f"\n每次生成 {args.new_tokens} 个 token，temperature=0（贪心，两条路径结果一致）\n")
    print("| 起始长度 | 无缓存 | KV Cache | 加速比 |")
    print("| --- | --- | --- | --- |")
    block = model.config.block_size
    for start_len in (16, 32, 64):
        if start_len + args.new_tokens > block:
            args.new_tokens = max(block - start_len - 8, 8)
        start = torch.randint(0, model.config.vocab_size, (1, start_len))
        t_full = time_generate(model, start, args.new_tokens, use_cache=False)
        t_cache = time_generate(model, start, args.new_tokens, use_cache=True)
        print(f"| {start_len} | {t_full:.3f}s | {t_cache:.3f}s | {t_full / t_cache:.2f}x |")


if __name__ == "__main__":
    main()
