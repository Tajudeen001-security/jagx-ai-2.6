"""Model tests: shapes, causality, gradient flow, generation."""

import torch

from jagx.config import ModelConfig
from jagx.model import JagXModel, build_rope_cache


def tiny_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=128, d_model=32, n_layers=2, n_heads=4,
                       d_ff=64, max_seq_len=32)


def test_forward_shapes():
    cfg = tiny_cfg()
    model = JagXModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_causality():
    """Changing a future token must not change earlier logits."""
    cfg = tiny_cfg()
    model = JagXModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        a, _ = model(x)
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 1) % cfg.vocab_size
        b, _ = model(x2)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-5)


def test_gradients_flow():
    cfg = tiny_cfg()
    model = JagXModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    _, loss = model(x, x)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_rope_cache():
    cos, sin = build_rope_cache(16, 8, torch.device("cpu"))
    assert cos.shape == (16, 8) and sin.shape == (16, 8)


def test_generate_length():
    cfg = tiny_cfg()
    model = JagXModel(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(idx, max_new_tokens=5, temperature=0.0)
    assert out.shape == (1, 9)


def test_param_count_matches_analytic():
    cfg = tiny_cfg()
    model = JagXModel(cfg)
    # Analytic count ignores the tied head duplication, which is correct here.
    assert model.num_params() == cfg.num_params()


def test_seq_len_guard():
    cfg = tiny_cfg()
    model = JagXModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1))
    try:
        model(x)
    except ValueError:
        return
    raise AssertionError("expected ValueError for over-long sequence")
