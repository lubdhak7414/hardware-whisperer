"""Generate a fake-8086-assembly response from a trained checkpoint given a prompt."""

from __future__ import annotations

import argparse
import os
import re

import torch
from tokenizers import Tokenizer

from hardware_whisperer.data.transform import END_TOKEN, LINE_SEP, PROMPT_TOKEN, RESPONSE_TOKEN
from hardware_whisperer.model import GPT


def load_checkpoint_and_tokenizer(
    checkpoint_path: str, tokenizer_path: str | None, device: str
) -> tuple[GPT, Tokenizer]:
    """Load a model plus its tokenizer, preferring the copy embedded in the checkpoint.

    A tokenizer file, if given, must match the embedded vocab exactly: a rebuilt
    same-size BPE tokenizer can order ids differently and garble every decode.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"no checkpoint at {checkpoint_path!r}. Train one first: "
            "python -m hardware_whisperer.train --out " + checkpoint_path
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    embedded = ckpt.get("tokenizer")
    tokenizer = Tokenizer.from_str(embedded) if embedded is not None else None
    if tokenizer_path is not None:
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"no tokenizer at {tokenizer_path!r}. Train one first: "
                "python -m hardware_whisperer.tokenizer --out " + tokenizer_path
            )
        file_tokenizer = Tokenizer.from_file(tokenizer_path)
        if tokenizer is not None and file_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError(
                f"tokenizer file {tokenizer_path} does not match the tokenizer embedded "
                f"in {checkpoint_path} (same-size vocabs can still disagree on id "
                "ordering). Drop --tokenizer to use the checkpoint's embedded tokenizer, "
                "or pass the tokenizer.json saved with this checkpoint."
            )
        tokenizer = tokenizer or file_tokenizer
    if tokenizer is None:
        raise ValueError(
            f"checkpoint {checkpoint_path} predates embedded tokenizers and no "
            "--tokenizer was given; pass the tokenizer.json it was trained with."
        )
    validate_tokenizer_for_model(model, tokenizer)
    return model, tokenizer


def validate_tokenizer_for_model(model: GPT, tokenizer: Tokenizer) -> None:
    """Fail early when a checkpoint and tokenizer were not trained together."""
    tokenizer_vocab = tokenizer.get_vocab_size()
    model_vocab = model.config.vocab_size
    if tokenizer_vocab != model_vocab:
        raise ValueError(
            "checkpoint/tokenizer vocab mismatch: "
            f"checkpoint expects {model_vocab} tokens, tokenizer has {tokenizer_vocab}. "
            "Regenerate the tokenizer and retrain, or pass the tokenizer saved with this checkpoint."
        )


def sample_response(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: str,
    temperature: float = 0.8,
    top_k: int = 50,
    max_new_tokens: int = 200,
) -> str:
    """Generate a response, swapping the literal \\n line marker back to real newlines."""
    validate_tokenizer_for_model(model, tokenizer)
    text = f"{PROMPT_TOKEN} {prompt.strip()} {RESPONSE_TOKEN}"
    idx = torch.tensor([tokenizer.encode(text).ids], device=device)
    eos = tokenizer.token_to_id(END_TOKEN)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, eos_token=eos)
    # specials must survive decode so the response can be sliced out
    decoded = tokenizer.decode(out[0].tolist(), skip_special_tokens=False)
    response = decoded.split(RESPONSE_TOKEN)[-1].split(END_TOKEN)[0].strip()
    lines = [line.strip() for line in re.split(re.escape(LINE_SEP), response) if line.strip()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="e.g. 'How do I make a cup of tea?'")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument(
        "--tokenizer", default=None,
        help="tokenizer.json path (optional: checkpoints embed their tokenizer)",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_checkpoint_and_tokenizer(args.checkpoint, args.tokenizer, device)
    response = sample_response(
        model, tokenizer, args.prompt, device, args.temperature, args.top_k, args.max_new_tokens
    )
    print(response)


if __name__ == "__main__":
    main()
