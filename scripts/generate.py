"""加载训练好的权重生成文本。

    python scripts/generate.py --prompt "注意力机制的本质是" --tokens 120
    python scripts/generate.py --checkpoint checkpoints/model_int8.npz --prompt "KV 缓存"
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinygpt.generation import generate  # noqa: E402
from tinygpt.model import GPT, GPTConfig  # noqa: E402
from tinygpt.quantize import dequantize_state_dict, load_npz  # noqa: E402
from tinygpt.tokenizer import CharTokenizer  # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "model.pt"


def load_model(checkpoint: Path) -> tuple[GPT, CharTokenizer]:
    if checkpoint.suffix == ".npz":
        quantized, config = load_npz(checkpoint)
        model = GPT(GPTConfig.from_dict(config))
        model.load_state_dict(dequantize_state_dict(quantized))
    else:
        payload = torch.load(checkpoint, map_location="cpu")
        model = GPT(GPTConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["state_dict"])
    model.eval()
    tokenizer = CharTokenizer.load(checkpoint.parent / "tokenizer.json")
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--prompt", default="注意力机制的本质是")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    model, tokenizer = load_model(Path(args.checkpoint))
    start = tokenizer.encode(args.prompt)
    if not start:
        raise SystemExit("提示词全部是词表外字符，换一句试试")

    idx = generate(
        model,
        torch.tensor([start], dtype=torch.long),
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(idx[0].tolist()))


if __name__ == "__main__":
    main()
