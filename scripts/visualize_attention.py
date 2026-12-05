"""注意力可视化：加载权重，导出每层注意力矩阵，输出热力图。

    python scripts/visualize_attention.py --checkpoint checkpoints/model.pt

生成 docs/assets/attention_map.png：每层一行、每个注意力头一列。
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt.model import GPT, GPTConfig  # noqa: E402
from tinygpt.numpy_forward import NumpyGPT  # noqa: E402
from tinygpt.tokenizer import CharTokenizer  # noqa: E402


def main() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("需要 matplotlib：pip install matplotlib")

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "model.pt"))
    parser.add_argument("--text", default="注意力机制让模型学会关注重要的信息，而不是平均对待每个字")
    parser.add_argument("--out", default=str(ROOT / "docs" / "assets" / "attention_map.png"))
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    model = GPT(GPTConfig.from_dict(payload["config"]))
    model.load_state_dict(payload["state_dict"])
    tokenizer = CharTokenizer.load(Path(args.checkpoint).parent / "tokenizer.json")

    ids = tokenizer.encode(args.text)[:32]
    np_model = NumpyGPT.from_torch(model)
    _, attentions = np_model.forward(ids)
    tokens = tokenizer.decode(ids)

    n_layer, n_head = len(attentions), attentions[0].shape[0]
    fig, axes = plt.subplots(n_layer, n_head, figsize=(3.2 * n_head, 3.0 * n_layer))
    axes = axes.reshape(n_layer, n_head)
    for layer in range(n_layer):
        for head in range(n_head):
            ax = axes[layer][head]
            ax.imshow(attentions[layer][head], cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"L{layer + 1}-H{head + 1}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"「{tokens[:16]}…」的注意力分布", fontsize=12)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"已保存 {out}（{n_layer} 层 × {n_head} 头）")


if __name__ == "__main__":
    main()
