# tiny-gpt

从零实现并训练一个中文 GPT：字符级分词、PyTorch 训练、NumPy 前向复现、
KV Cache 推理加速、INT8 量化、注意力可视化。配套一份 [Transformer 原理笔记](docs/transformer_notes.md)。

[![CI](https://github.com/FredXing1/tiny-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/FredXing1/tiny-gpt/actions/workflows/ci.yml)

## 为什么写这个

调 API 不等于理解模型。这份代码把 GPT 拆到不能再拆：注意力里的每一步
矩阵运算、KV Cache 为什么能省计算、量化误差从哪来，全部手写、全部有
测试。`numpy_forward.py` 用纯 NumPy 把前向重写一遍，和 PyTorch 的
logits 对账到 1e-4 以内——能对上账，才算真的懂了。

## 仓库里有什么

| 模块 | 内容 |
| --- | --- |
| `tinygpt/tokenizer.py` | 字符级分词器（无依赖，编解码零损耗） |
| `tinygpt/model.py` | 前置 LN 的 GPT（PyTorch），注意力支持 KV Cache |
| `tinygpt/generation.py` | 采样循环：缓存 / 无缓存双路径，top-k + 温度 |
| `tinygpt/numpy_forward.py` | NumPy 前向复现 + 注意力矩阵导出 |
| `tinygpt/quantize.py` | INT8 逐行量化、误差评估、npz 导出 |
| `scripts/` | 训练 / 生成 / KV 加速基准 / 注意力可视化 |
| `docs/transformer_notes.md` | 原理笔记：每一步的"为什么" |
| `data/corpus_zh.txt` | 约 1.2 万字中文科普语料（自撰） |
| `checkpoints/model_int8.npz` | 训练好的 INT8 权重，克隆即可推理 |

模型配置：`d_model=256, n_layer=4, n_head=4, block_size=128`，
约 3.4M 参数，笔记本 CPU 半小时内可复现训练。

## 测试在验证什么

13 个用例，全部离线：

- **因果性**：前缀位置的 logits 不受后文影响（掩码正确性）
- **KV Cache 一致性**：增量计算与整段重算 logits 一致；贪心采样下
  两条生成路径输出逐 token 相同
- **NumPy / PyTorch 交叉验证**：同权重下 logits 误差 < 1e-4；注意力
  矩阵行和为 1 且上三角为 0
- **量化**：INT8 逐行量化相对误差 < 2%；npz 存取无损

## 上手

```bash
pip install -e ".[dev,torch]"    # torch 建议按官网指引装对应加速后端

# 从头训练（默认 2000 步，MPS/CPU 自动选择，输出 loss 曲线与样例生成）
python scripts/train.py

# 用仓库自带的 INT8 权重生成
python scripts/generate.py --checkpoint checkpoints/model_int8.npz --prompt "注意力机制的本质是"

# KV Cache 加速基准
python scripts/benchmark_kv.py --checkpoint checkpoints/model.pt

# 注意力热力图（需 matplotlib）
python scripts/visualize_attention.py
```

## 训练结果

在 1.2 万字自撰中文语料上训练 2000 步（`d_model=256, n_layer=4, block_size=128`，3.4M 参数），Apple Silicon GPU 上约 70 秒（约 5.6 万 token/s），best loss **0.0168**（小语料上模型基本记住了全文，属预期现象；换大语料重跑 `scripts/train.py` 即可）。loss 曲线在 `runs/loss.csv`。

贪心生成（提示词「大语言模型」）能够逐字复现语料开头；带温度采样输出连贯：

> 注意力机制的本质是未来的影响几乎察觉不到。
> 推理服务的另一个优化是批处理。单个请求大多时间花在访存上，把多个请求拼成一批，权重只需要加载……

### KV Cache 加速实测（贪心采样，INT8 权重，M 系芯片）

| 起始长度 | 无缓存 | KV Cache | 加速比 |
| --- | --- | --- | --- |
| 16 | 0.119s | 0.039s | 3.06x |
| 32 | 0.156s | 0.040s | 3.88x |
| 64 | 0.170s | 0.041s | 4.16x |

加速比随起始长度增长，与理论一致（无缓存每步成本随序列线性增长、缓存后为常数）。复现：`python scripts/benchmark_kv.py`（克隆后即可跑，权重走 `checkpoints/model_int8.npz`）。

### 注意力可视化

`python scripts/visualize_attention.py` 导出 4 层 × 4 头的注意力热力图，
可以直观看到不同头的分工（对角线附近的高权重 = 关注邻近字符）：

![注意力热力图](docs/assets/attention_map.png)

### 量化

fp32 权重 13.4MB → INT8 压缩后 **3.3MB**（约 4 倍），量化前后 logits
偏移远小于自身幅度（见 `tests/test_quantize.py`）。

## Roadmap

- [ ] 旋转位置编码（RoPE）与长度外推
- [ ] GPTQ 式误差补偿量化
- [ ] Flash Attention 风格的分块注意力（消除 T×T 矩阵）
- [ ] BPE 分词器

## License

MIT
