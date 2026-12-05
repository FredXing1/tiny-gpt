import pytest

torch = pytest.importorskip("torch")

from tinygpt.generation import generate  # noqa: E402
from tinygpt.model import GPT, GPTConfig  # noqa: E402


def tiny_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    config = GPTConfig(vocab_size=60, d_model=32, n_layer=2, n_head=4, block_size=32, dropout=0.0)
    model = GPT(config)
    model.eval()
    return model


def test_causal_mask_blocks_future():
    """前缀位置的输出不应受后文影响。"""
    model = tiny_model()
    ids = torch.randint(0, 60, (1, 10))
    with torch.no_grad():
        full, _ = model(ids)
        partial, _ = model(ids[:, :6])
    assert torch.allclose(full[:, :6], partial, atol=1e-5)


def test_kv_cache_matches_full_recompute():
    """增量计算（带缓存）与整段重算的 logits 必须一致。"""
    model = tiny_model()
    ids = torch.randint(0, 60, (1, 8))
    with torch.no_grad():
        logits_full, _ = model(ids)
        first, kv = model(ids[:, :3])
        incremental, kv2 = model(ids[:, 3:], past_kv=kv)
    assert torch.allclose(logits_full[:, :3], first, atol=1e-5)
    assert torch.allclose(logits_full[:, 3:], incremental, atol=1e-5)
    assert kv2[0][0].shape[2] == 8  # 缓存长度随增量增长


def test_generate_cache_parity():
    """贪心采样下，缓存与不缓存两条生成路径必须输出完全相同的序列。"""
    model = tiny_model(seed=3)
    start = torch.randint(0, 60, (1, 4))
    torch.manual_seed(42)
    cached = generate(model, start, max_new_tokens=16, temperature=0.8, top_k=10, use_cache=True)
    torch.manual_seed(42)
    uncached = generate(model, start, max_new_tokens=16, temperature=0.8, top_k=10, use_cache=False)
    assert torch.equal(cached, uncached)


def test_generation_shape_and_bounds():
    model = tiny_model(seed=7)
    start = torch.full((1, 2), 5)
    out = generate(model, start, max_new_tokens=10, temperature=0)
    assert out.shape == (1, 12)
    assert (out < 60).all()
