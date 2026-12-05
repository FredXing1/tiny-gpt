"""训练入口：在 data/corpus_zh.txt 上从头训练一个小 GPT。

    python scripts/train.py                    # 默认 2000 步，CPU/MPS 自动选择
    python scripts/train.py --steps 4000 --d-model 384

训练结束会保存：
    checkpoints/model.pt          fp32 权重与配置
    checkpoints/model_int8.npz    INT8 量化权重（可直接提交/分发）
    checkpoints/tokenizer.json    字符词表
    runs/loss.csv                 loss 曲线
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt.generation import generate  # noqa: E402
from tinygpt.model import GPT, GPTConfig  # noqa: E402
from tinygpt.quantize import export_npz, quantize_state_dict  # noqa: E402
from tinygpt.tokenizer import CharTokenizer  # noqa: E402


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "corpus_zh.txt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--out", default=str(ROOT / "checkpoints"))
    args = parser.parse_args()

    device = get_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)

    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.build(text)
    tokenizer.save(out_dir / "tokenizer.json")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"语料 {len(data)} 字符，词表 {tokenizer.vocab_size}，设备 {device}")

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        block_size=args.block_size,
        dropout=0.1,
    )
    model = GPT(config).to(device)
    print(f"参数量：{model.num_params() / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step: int) -> float:
        warm = min((step + 1) / args.warmup, 1.0)
        decay = 0.5 * (1.0 + math.cos(math.pi * min(step / args.steps, 1.0)))
        return warm * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def get_batch():
        ix = torch.randint(len(data) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([data[i : i + args.block_size] for i in ix]).to(device)
        y = torch.stack([data[i + 1 : i + args.block_size + 1] for i in ix]).to(device)
        return x, y

    best_loss = float("inf")
    loss_log: list[tuple[int, float]] = []
    t_start = time.time()
    for step in range(args.steps):
        x, y = get_batch()
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        value = loss.item()
        if value < best_loss:
            best_loss = value
        if (step + 1) % args.log_every == 0:
            speed = (step + 1) * args.batch_size * args.block_size / (time.time() - t_start)
            print(f"step {step + 1:5d}/{args.steps}  loss {value:.4f}  best {best_loss:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  {speed:,.0f} tok/s")
            loss_log.append((step + 1, value))

    torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, out_dir / "model.pt")
    quantized = quantize_state_dict(model.state_dict())
    export_npz(quantized, config.to_dict(), out_dir / "model_int8.npz")
    with (runs_dir / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows(loss_log)

    sample = generate(model, torch.tensor([tokenizer.encode("大语言模型")], device=device), max_new_tokens=60, temperature=0.8, top_k=20)
    print(f"\n训练完成，best loss {best_loss:.4f}，样例生成：")
    print(tokenizer.decode(sample[0].tolist()))
    print(f"\n权重已保存到 {out_dir}")


if __name__ == "__main__":
    main()
