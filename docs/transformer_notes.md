# Transformer 原理笔记

这份笔记对应 `tinygpt/` 里的每一行代码，可以对照着读。约定：`d` 为
`d_model`（本仓库默认 256），`H` 为头数，`hd = d / H` 为每头维度。

## 1. 从字符到向量

字符级分词器把语料里出现过的每个字符映射成编号，嵌入矩阵 `wte` 的
形状是 `(V, d)`（V 为词表大小），查表得到每个字符的向量。位置信息由
`wpe`（`(block_size, d)`）提供，两者相加作为第 0 层的输入：

```
x = wte[token_ids] + wpe[0:T]
```

注意力本身对顺序不敏感（打乱输入顺序输出不变），所以位置必须显式注入。

## 2. 因果多头注意力

每个头内部三步：

**投影**：一个 `(3d, d)` 矩阵一次算出 Q/K/V（省两次矩阵乘），按 head
维度切成 `(B, H, T, hd)`。

**打分与掩码**：

```
att = softmax(Q K^T / sqrt(hd) + mask)
```

除以 `sqrt(hd)` 是因为点积的方差随维度线性增长，不缩放会让 softmax
提前饱和、梯度消失。掩码是下三角布尔阵：生成式模型不允许看未来，
上三角位置填 `-inf`，softmax 后变成 0。`tests/test_model.py` 里
`test_causal_mask_blocks_future` 验证了"前缀输出与后文无关"。

**聚合**：加权求和 `att @ V`，拼接各头后过输出投影。

多头 = 把 d 维空间切成 H 个子空间并行做注意力。不同的头会自发分工：
有的盯紧邻字、有的抓长距离依赖（见 `docs/assets/attention_map.png`）。

## 3. KV Cache：推理加速的关键

生成第 t 个 token 时，前 t-1 个 token 的 K、V 完全不会变。缓存它们，
每步只算新 token 的 Q/K/V 和一次 `(1, t)` 的注意力：

| | 每步计算 | 总计算（生成 n 步） | 缓存显存 |
| --- | --- | --- | --- |
| 无缓存 | O(t²) | O(n³) | 无 |
| 有缓存 | O(t) | O(n²) | O(L·n·d) |

`tests/test_model.py::test_generate_cache_parity` 用贪心采样验证了
两条路径输出逐 token 一致——缓存只是少算，不改变数学结果。
`scripts/benchmark_kv.py` 实测加速比随起始长度增长。

代价是显存：`每层每个 token 存 2·d` 个数（K 和 V），fp16 下长上下文
服务常常是缓存先爆而不是参数。

## 4. 前馈网络与残差流

```
x = x + attn(ln_1(x))
x = x + mlp(ln_2(x))
```

MLP 是 `d → 4d → d`，中间过 tanh 近似的 GELU。经验上事实性知识主要
存在 MLP 权重里；残差连接提供一条"高速公路"，梯度可以无损地直达
底层，这是深层网络能训得动的前提。

层归一化放在子层**之前**（pre-LN）：归一化分支的输入，残差主干保持
原始量纲，训练稳定性显著好于 post-LN，是现代 GPT 的标准配置。

## 5. 训练：交叉熵 + 余弦退火

目标是对下一个字符的交叉熵。`scripts/train.py` 的调度：100 步线性
预热（初期大步长容易冲飞初始化），然后按余弦曲线衰减到 0。梯度裁剪
1.0 防止偶发的尖峰梯度。

## 6. INT8 量化

逐行（per-output-channel）absmax 方案：

```
scale_i = max|w_i| / 127
q_i = round(w_i / scale_i)      # 存储 int8
w_i ≈ q_i × scale_i             # 反量化
```

每行独立定标，避免某一行幅度特别大挤占其他行的分辨率。对 N(0, 0.02)
量级的权重，相对误差约 1%（`tests/test_quantize.py` 断言 < 2%）。
更进一步会做 GPTQ 式的误差补偿或按 Hessian 加权，那是下一个里程碑。

## 7. NumPy 复现的意义

`numpy_forward.py` 用纯 NumPy 把前向重写了一遍，测试要求两条实现的
logits 在 1e-4 内一致。写它的收获：state_dict 里 Linear 权重是
`(out, in)` 所以要 `x @ W.T`；softmax 要先减最大值防溢出；tanh 近似
GELU 必须两边完全一致。能对上账，才算真的懂了每一步。
