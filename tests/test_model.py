"""Model tests: shapes, causality, gradient flow, generation."""

import torch

from jagx.config import ModelConfig
from jagx.model import JagXModel, RMSNorm, apply_rope, build_rope_cache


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


def test_generate_does_not_stop_before_minimum_tokens(monkeypatch):
    cfg = tiny_cfg()
    model = JagXModel(cfg).eval()
    eos_id = 3

    def prefer_eos(self, idx, targets=None, cos=None, sin=None):
        logits = torch.zeros(idx.size(0), idx.size(1), cfg.vocab_size)
        logits[:, :, eos_id] = 10.0
        logits[:, :, 7] = 9.0
        return logits, None

    monkeypatch.setattr(model, "forward", prefer_eos.__get__(model, JagXModel))
    prompt = torch.tensor([[1, 2]], dtype=torch.long)
    output = model.generate(
        prompt, max_new_tokens=3, temperature=0.0, top_k=None,
        eos_id=eos_id, min_new_tokens=2,
    )
    generated = output[0, prompt.size(1):].tolist()
    assert generated[:2] == [7, 7]
    assert generated[2] == eos_id


def test_rope_and_rmsnorm_preserve_bfloat16_activations():
    x = torch.randn(1, 4, 8, 16, dtype=torch.bfloat16)
    cos, sin = build_rope_cache(8, 16, torch.device("cpu"))
    rotated = apply_rope(x, cos, sin)
    normalised = RMSNorm(16)(rotated)
    assert rotated.dtype == torch.bfloat16
    assert normalised.dtype == torch.bfloat16
