"""tiny-gpt —— 从零实现并训练一个中文 GPT。

分层设计：
- tokenizer.py   字符级词表，无外部依赖
- model.py       PyTorch 实现（训练用），支持 KV Cache
- generation.py  采样循环：缓存 / 无缓存两条路径
- numpy_forward.py  NumPy 复现前向计算，与 PyTorch 交叉验证，可导出注意力矩阵
- quantize.py    INT8 逐行量化与误差评估

训练、生成、基准与可视化脚本见 scripts/，原理笔记见 docs/。
"""

__version__ = "0.1.0"

from tinygpt.tokenizer import CharTokenizer

__all__ = ["CharTokenizer"]
