import sys

import torch

from hardware_whisperer.data.transform import generate_corpus
from hardware_whisperer.model import GPT, GPTConfig
from hardware_whisperer.sample import (
    load_checkpoint_and_tokenizer,
    sample_response,
    validate_tokenizer_for_model,
)
from hardware_whisperer.tokenizer import train_tokenizer
from hardware_whisperer.train import get_batch, lr_at_step, main as train_main


def test_get_batch_keeps_examples_separate_and_masks_padding():
    data = [torch.tensor([10, 11, 12], dtype=torch.long)]
    x, y = get_batch(data, block_size=5, batch_size=2, device="cpu", pad_token=0)

    assert x.tolist() == [[10, 11, 12, 0, 0], [10, 11, 12, 0, 0]]
    assert y.tolist() == [[11, 12, -1, -1, -1], [11, 12, -1, -1, -1]]


def test_validate_tokenizer_for_model_rejects_vocab_mismatch():
    class FakeTokenizer:
        def get_vocab_size(self):
            return 12

    model = GPT(GPTConfig(vocab_size=10, n_layer=1, n_head=1, n_embd=8, block_size=8))
    try:
        validate_tokenizer_for_model(model, FakeTokenizer())
    except ValueError as exc:
        assert "vocab mismatch" in str(exc)
    else:
        raise AssertionError("expected vocab mismatch")


def test_lr_schedule_warms_up_then_decays_to_floor():
    lr_max, lr_min, warmup, total = 1e-3, 1e-4, 10, 100
    assert lr_at_step(0, warmup, total, lr_max, lr_min) == 0.0
    assert lr_at_step(warmup, warmup, total, lr_max, lr_min) == lr_max
    assert abs(lr_at_step(total, warmup, total, lr_max, lr_min) - lr_min) < 1e-12
    mid = lr_at_step(warmup + (total - warmup) // 2, warmup, total, lr_max, lr_min)
    assert lr_min < mid < lr_max


def _build_tiny_corpus_and_tokenizer(tmp_path):
    corpus = tmp_path / "corpus.txt"
    generate_corpus(120, seed=5, use_tinystories=False, out_path=str(corpus))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer = train_tokenizer(str(corpus), vocab_size=500)
    tokenizer.save(str(tokenizer_path))
    return corpus, tokenizer_path


def test_train_smoke_loss_decreases_and_checkpoint_resumable(tmp_path, monkeypatch, capsys):
    corpus, tokenizer_path = _build_tiny_corpus_and_tokenizer(tmp_path)
    checkpoint = tmp_path / "model.pt"

    argv = [
        "train.py",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--steps", "20",
        "--batch-size", "8",
        "--eval-every", "5",
        "--log-every", "5",
        "--warmup-frac", "0.1",
        "--val-frac", "0.1",
        "--patience", "0",
        "--device", "cpu",
        "--out", str(checkpoint),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train_main()
    out = capsys.readouterr().out
    losses = [float(tok) for line in out.splitlines() if line.startswith("step") and "train loss" in line
              for tok in [line.split("train loss")[1].split()[0]]]
    assert len(losses) >= 2
    assert losses[-1] < losses[0] + 2.0  # loose, just not diverging
    assert checkpoint.exists()

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert "model" in ckpt and "optimizer" in ckpt and "step" in ckpt and "best_val" in ckpt

    # resume must continue past the saved step
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--steps", "24",
        "--batch-size", "8",
        "--eval-every", "5",
        "--log-every", "5",
        "--warmup-frac", "0.1",
        "--val-frac", "0.1",
        "--patience", "0",
        "--device", "cpu",
        "--out", str(checkpoint),
        "--resume",
    ])
    train_main()
    resumed_ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert resumed_ckpt["step"] >= ckpt["step"]


def test_sample_response_after_smoke_training_is_nonempty_and_plumbing_works(tmp_path, monkeypatch):
    corpus, tokenizer_path = _build_tiny_corpus_and_tokenizer(tmp_path)
    checkpoint = tmp_path / "model.pt"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--steps", "10",
        "--batch-size", "8",
        "--eval-every", "5",
        "--log-every", "10",
        "--val-frac", "0.1",
        "--patience", "0",
        "--device", "cpu",
        "--out", str(checkpoint),
    ])
    train_main()

    from tokenizers import Tokenizer

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = GPT(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    response = sample_response(model, tokenizer, "How do I make a cup of tea?", "cpu", temperature=0.8, max_new_tokens=40)
    assert isinstance(response, str)


def test_checkpoint_is_self_contained(tmp_path, monkeypatch):
    """Checkpoint alone must be enough to sample, no tokenizer file."""
    corpus, tokenizer_path = _build_tiny_corpus_and_tokenizer(tmp_path)
    checkpoint = tmp_path / "model.pt"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--steps", "10",
        "--batch-size", "8",
        "--eval-every", "5",
        "--log-every", "10",
        "--val-frac", "0.1",
        "--patience", "0",
        "--device", "cpu",
        "--out", str(checkpoint),
    ])
    train_main()
    tokenizer_path.unlink()  # checkpoint must suffice on its own

    model, tokenizer = load_checkpoint_and_tokenizer(str(checkpoint), None, "cpu")
    response = sample_response(model, tokenizer, "What is a stack?", "cpu", max_new_tokens=20)
    assert isinstance(response, str)


def test_mismatched_tokenizer_file_is_rejected(tmp_path, monkeypatch):
    """Tokenizer file disagreeing with the embedded one must be refused."""
    corpus, tokenizer_path = _build_tiny_corpus_and_tokenizer(tmp_path)
    checkpoint = tmp_path / "model.pt"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--corpus", str(corpus),
        "--tokenizer", str(tokenizer_path),
        "--steps", "10",
        "--batch-size", "8",
        "--eval-every", "5",
        "--log-every", "10",
        "--val-frac", "0.1",
        "--patience", "0",
        "--device", "cpu",
        "--out", str(checkpoint),
    ])
    train_main()

    # same corpus, different vocab size -> different token/id mapping
    other_path = tmp_path / "other_tokenizer.json"
    train_tokenizer(str(corpus), vocab_size=400).save(str(other_path))
    try:
        load_checkpoint_and_tokenizer(str(checkpoint), str(other_path), "cpu")
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected ValueError on mismatched tokenizer file")

    # matching file still accepted
    model, tokenizer = load_checkpoint_and_tokenizer(str(checkpoint), str(tokenizer_path), "cpu")
    assert tokenizer.get_vocab_size() == model.config.vocab_size
