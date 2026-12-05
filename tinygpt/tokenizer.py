"""字符级分词器：语料里出现过的每个字符一个编号。

中文没有天然词边界，字符级是最无歧义的切分方式：词表小、编解码零损
耗，代价是序列更长。作为教学实现足够了，生产上会换成 BPE。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CharTokenizer:
    id_to_char: list[str]
    char_to_id: dict[str, int]

    @classmethod
    def build(cls, text: str) -> CharTokenizer:
        chars = sorted(set(text))
        id_to_char = list(chars)
        return cls(id_to_char=id_to_char, char_to_id={c: i for i, c in enumerate(id_to_char)})

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_char)

    def encode(self, text: str, drop_unknown: bool = True) -> list[int]:
        ids: list[int] = []
        for ch in text:
            idx = self.char_to_id.get(ch)
            if idx is None:
                if drop_unknown:
                    continue
                raise ValueError(f"词表外的字符：{ch!r}")
            ids.append(idx)
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_char[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.id_to_char, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        id_to_char = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(id_to_char=id_to_char, char_to_id={c: i for i, c in enumerate(id_to_char)})
