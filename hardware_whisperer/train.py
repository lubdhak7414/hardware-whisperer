"""Training loop, built to survive capped Kaggle/Colab GPU sessions.

Prompt-level train/val split (repeated prompts stay on one side), per-example windows with padding targets masked to -1, best-val
checkpointing, early stop. fp16 autocast + GradScaler on cuda (T4/P100 lack
bf16), warmup + cosine lr, grad clip 1.0, opt-in --compile with eager fallback,
--resume across sessions.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import random
import time

import torch
from tokenizers import Tokenizer

from hardware_whisperer.model import GPT, GPTConfig


def load_split_corpus(
    corpus_path: str, tokenizer: Tokenizer, val_frac: float, seed: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Tokenize the corpus into per-example tensors, split by prompt."""
    with open(corpus_path) as f:
        lines = [line for line in f if line.strip()]
    # the corpus repeats prompts, so hold out whole prompts, not single lines
    groups: dict[str, list[str]] = {}
    for line in lines:
        groups.setdefault(line.split("<|response|>", 1)[0], []).append(line)
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(lines) * val_frac)) if val_frac > 0 else 0
    val_lines: list[str] = []
    train_lines: list[str] = []
    for i, group in enumerate(shuffled):
        # the last group always trains, so a single-prompt corpus still works
        hold_out = len(val_lines) < n_val and i < len(shuffled) - 1
        (val_lines if hold_out else train_lines).extend(group)

    def encode_lines(chunk: list[str]) -> list[torch.Tensor]:
        return [torch.tensor(tokenizer.encode(line).ids, dtype=torch.long) for line in chunk]

    return encode_lines(train_lines), encode_lines(val_lines)


def get_batch(
    data: list[torch.Tensor], block_size: int, batch_size: int, device: str, pad_token: int
) -> tuple[torch.Tensor, torch.Tensor]:
    examples = []
    targets = []
    for _ in range(batch_size):
        example = data[torch.randint(len(data), ()).item()]
        if len(example) > block_size + 1:
            start = torch.randint(len(example) - block_size - 1, ()).item()
            window = example[start : start + block_size + 1]
        else:
            pad_len = block_size + 1 - len(example)
            window = torch.cat(
                [example, torch.full((pad_len,), pad_token, dtype=torch.long)]
            )
        x = window[:-1]
        y = window[1:].clone()
        y[x == pad_token] = -1
        y[y == pad_token] = -1
        examples.append(x)
        targets.append(y)
    x = torch.stack(examples)
    y = torch.stack(targets)
    return x.to(device), y.to(device)


def autocast_context(device: str):
    """fp16 on cuda only; T4/P100 lack bf16. No-op elsewhere."""
    if device == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def estimate_val_loss(
    model: GPT,
    data: list[torch.Tensor],
    batch_size: int,
    device: str,
    pad_token: int,
    batches: int = 32,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, model.config.block_size, batch_size, device, pad_token)
        with autocast_context(device):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def lr_at_step(step: int, warmup_steps: int, total_steps: int, lr_max: float, lr_min: float) -> float:
    if step < warmup_steps:
        return lr_max * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(progress, 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def build_model_and_optimizer(
    tokenizer: Tokenizer, args: argparse.Namespace, device: str
) -> tuple[GPT, torch.optim.AdamW]:
    config = GPTConfig(vocab_size=tokenizer.get_vocab_size())
    model = GPT(config).to(device)
    optimizer = model.configure_optimizer(args.weight_decay, args.lr, (0.9, 0.95))
    return model, optimizer


def maybe_compile(model: GPT, use_compile: bool) -> GPT:
    """Optional torch.compile wrapper; checkpoints always save the uncompiled state_dict."""
    if not use_compile:
        return model
    try:
        return torch.compile(model)
    except Exception as exc:  # noqa: BLE001  any compile failure degrades to eager
        print(f"torch.compile failed ({exc}); continuing in eager mode")
        return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--tokenizer", default="data/tokenizer.json")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1, help="micro-batches accumulated per optimizer step")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=None, help="defaults to lr / 20")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-frac", type=float, default=0.02, help="fraction of --steps spent warming up")
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--patience", type=int, default=8,
        help="stop after this many evals without val improvement (0 = never)",
    )
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps (auto-detected if omitted)")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model (falls back to eager on failure)")
    parser.add_argument("--resume", action="store_true", help="resume model/optimizer/step from --out if it exists")
    args = parser.parse_args()

    device = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    min_lr = args.min_lr if args.min_lr is not None else args.lr / 20
    warmup_steps = max(1, int(args.steps * args.warmup_frac))

    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    pad_token = tokenizer.token_to_id("<|pad|>")
    if pad_token is None:
        raise ValueError(
            "tokenizer is missing the required <|pad|> special token; retrain it with "
            "hardware_whisperer.tokenizer, which always includes it"
        )

    model, optimizer = build_model_and_optimizer(tokenizer, args, device)
    scaler = torch.amp.GradScaler(device="cuda", enabled=(device == "cuda"))
    print(f"device={device}  params={model.num_params() / 1e6:.1f}M  vocab={tokenizer.get_vocab_size()}")

    start_step = 0
    best_val = float("inf")
    if args.resume and os.path.exists(args.out):
        ckpt = torch.load(args.out, map_location=device, weights_only=False)
        saved = ckpt.get("tokenizer")
        if saved and Tokenizer.from_str(saved).get_vocab() != tokenizer.get_vocab():
            raise SystemExit(
                f"tokenizer {args.tokenizer} differs from the one saved in {args.out}; "
                "pass the original tokenizer, or start a new run without --resume"
            )
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt.get("step", 0)
        best_val = ckpt.get("best_val", float("inf"))
        print(f"resumed from {args.out} at step {start_step}  best_val={best_val:.4f}")

    train_model = maybe_compile(model, args.compile)

    train_data, val_data = load_split_corpus(args.corpus, tokenizer, args.val_frac, args.seed)
    train_tokens = sum(len(example) for example in train_data)
    val_tokens = sum(len(example) for example in val_data)
    print(
        f"train examples={len(train_data)} tokens={train_tokens}  "
        f"val examples={len(val_data)} tokens={val_tokens}"
    )

    def save_checkpoint(step: int, best_val: float) -> None:
        # tokenizer rides in the checkpoint: a rebuilt tokenizer.json can reorder
        # ids and garble every decode, so the file alone is not trustworthy
        torch.save(
            {
                "config": model.config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if device == "cuda" else None,
                "step": step,
                "best_val": best_val,
                "tokenizer": tokenizer.to_str(),
                "tokenizer_path": os.path.abspath(args.tokenizer),
            },
            args.out,
        )

    evals_since_best = 0
    model.train()
    t0 = time.time()
    step = start_step
    for step in range(start_step + 1, args.steps + 1):
        lr = lr_at_step(step, warmup_steps, args.steps, args.lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, model.config.block_size, args.batch_size, device, pad_token)
            with autocast_context(device):
                _, loss = train_model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            loss_value += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0:
            print(
                f"step {step:5d}  train loss {loss_value:.4f}  ppl {math.exp(min(loss_value, 20)):.2f}  "
                f"grad_norm {grad_norm:.3f}  lr {lr:.2e}  {time.time() - t0:.0f}s"
            )

        if len(val_data) and (step % args.eval_every == 0 or step == args.steps):
            val_loss = estimate_val_loss(model, val_data, args.batch_size, device, pad_token)
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                evals_since_best = 0
                save_checkpoint(step, best_val)
                marker = "  (best, saved)"
            else:
                evals_since_best += 1
            gap = val_loss - loss_value
            print(
                f"step {step:5d}  val loss {val_loss:.4f}  ppl {math.exp(min(val_loss, 20)):.2f}  "
                f"gap {gap:+.4f}{marker}"
            )
            if args.patience and evals_since_best >= args.patience:
                print(f"early stop: no val improvement in {args.patience} evals")
                break

    if not len(val_data):
        save_checkpoint(step, best_val)
    print(f"best val loss {best_val:.4f}  checkpoint: {args.out}")


if __name__ == "__main__":
    main()
