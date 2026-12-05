import pytest

torch = pytest.importorskip("torch")

from tinygpt.model import GPT, GPTConfig  # noqa: E402
from tinygpt.quantize import (  # noqa: E402
    dequantize_state_dict,
    export_npz,
    load_npz,
    quantization_error,
    quantize_state_dict,
)


def tiny_model() -> GPT:
    torch.manual_seed(2)
    config = GPTConfig(vocab_size=80, d_model=32, n_layer=2, n_head=4, block_size=32, dropout=0.0)
    model = GPT(config)
    model.eval()
    return model


def test_weight_relative_error_small():
    """初始化量级的权重，INT8 逐行量化的相对误差应在 2% 以内。"""
    w = torch.randn(64, 32) * 0.02
    err = quantization_error(w)
    assert err["relative_l2"] < 0.02
    assert err["max_abs_error"] < 0.02 * 0.05


def test_quantized_model_logits_close():
    """量化再反量化后，logits 与 fp32 基本的偏移要远小于 logits 自身幅度。"""
    model = tiny_model()
    ids = torch.randint(0, 80, (1, 8))
    with torch.no_grad():
        baseline, _ = model(ids)

    restored = dequantize_state_dict(quantize_state_dict(model.state_dict()))
    model_q = tiny_model()
    model_q.load_state_dict(restored)
    with torch.no_grad():
        quantized_out, _ = model_q(ids)

    diff = (baseline - quantized_out).abs().max().item()
    scale = baseline.abs().max().item()
    assert diff < max(0.02 * scale, 1e-3), f"量化偏移 {diff} 相对幅度 {scale} 过大"


def test_npz_roundtrip(tmp_path):
    model = tiny_model()
    quantized = quantize_state_dict(model.state_dict())
    config = model.config.to_dict()

    path = tmp_path / "model_int8.npz"
    export_npz(quantized, config, path)
    loaded_quantized, loaded_config = load_npz(path)

    assert loaded_config == config
    assert set(loaded_quantized) == set(quantized)

    # npz 存取应当无损：反量化两次得到完全相同的权重
    first = dequantize_state_dict(quantized)
    second = dequantize_state_dict(loaded_quantized)
    assert set(first) == set(second)
    for name in first:
        assert torch.equal(first[name], second[name]), f"{name} 在 npz 存取后发生变化"
