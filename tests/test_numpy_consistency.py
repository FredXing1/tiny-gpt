import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinygpt.model import GPT, GPTConfig  # noqa: E402
from tinygpt.numpy_forward import NumpyGPT  # noqa: E402


def tiny_model() -> GPT:
    torch.manual_seed(1)
    config = GPTConfig(vocab_size=80, d_model=32, n_layer=2, n_head=4, block_size=32, dropout=0.0)
    model = GPT(config)
    model.eval()
    return model


def test_numpy_logits_match_torch():
    model = tiny_model()
    ids = torch.randint(0, 80, (1, 12))

    with torch.no_grad():
        logits_torch, _ = model(ids)

    np_model = NumpyGPT.from_torch(model)
    logits_np, attentions = np_model.forward(ids[0].tolist())

    assert np.allclose(logits_np, logits_torch[0].numpy(), atol=1e-4)


def test_attention_maps_are_valid():
    model = tiny_model()
    ids = list(range(10))
    np_model = NumpyGPT.from_torch(model)
    _, attentions = np_model.forward(ids)

    assert len(attentions) == model.config.n_layer
    for att in attentions:
        assert att.shape == (model.config.n_head, len(ids), len(ids))
        assert np.allclose(att.sum(axis=-1), 1.0, atol=1e-5), "softmax 后每行权重和应为 1"
        # 因果掩码：上三角必须为 0
        rows, cols = np.triu_indices(len(ids), k=1)
        assert np.allclose(att[:, rows, cols], 0.0, atol=1e-6)
