import torch

from hardware_whisperer.model import GPT, GPTConfig


def _tiny_config(vocab_size=50) -> GPTConfig:
    return GPTConfig(block_size=16, vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=8, dropout=0.0)


def test_forward_logits_and_loss_shapes():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (3, 10))
    y = torch.randint(0, config.vocab_size, (3, 10))
    logits, loss = model(x, y)
    assert logits.shape == (3, 10, config.vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_without_targets_returns_none_loss():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (2, 5))
    logits, loss = model(x)
    assert loss is None
    assert logits.shape == (2, 5, config.vocab_size)


def test_loss_ignores_masked_targets():
    config = _tiny_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (1, 4))
    y_all_masked = torch.full((1, 4), -1, dtype=torch.long)
    _, loss = model(x, y_all_masked)
    assert isinstance(loss, torch.Tensor)  # ignore_index=-1 path, no crash


def test_generate_stops_at_eos_token():
    config = _tiny_config(vocab_size=5)
    model = GPT(config)
    eos = 2
    idx = torch.zeros((1, 1), dtype=torch.long)
    with torch.no_grad():
        # bias head so eos always wins
        model.lm_head.weight.data.zero_()
        model.lm_head.weight.data[eos] += 50.0
    out = model.generate(idx, max_new_tokens=20, temperature=1.0, top_k=None, eos_token=eos)
    assert out.shape[1] < 1 + 20
    assert out[0, -1].item() == eos


def test_num_params_positive():
    model = GPT(_tiny_config())
    assert model.num_params() > 0


def test_configure_optimizer_splits_decay_groups():
    model = GPT(_tiny_config())
    optimizer = model.configure_optimizer(weight_decay=0.1, lr=1e-3, betas=(0.9, 0.95))
    assert len(optimizer.param_groups) == 2
    weight_decays = {group["weight_decay"] for group in optimizer.param_groups}
    assert weight_decays == {0.1, 0.0}
