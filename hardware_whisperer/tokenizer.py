"""Byte-level BPE tokenizer.

Byte-level pre-tokenization keeps hex literals, `[BX+SI]` operands, labels and the
literal \\n separator lossless through encode/decode.
"""

from __future__ import annotations

import argparse
import os

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from hardware_whisperer.data.transform import SPECIAL_TOKENS


def train_tokenizer(corpus_path: str, vocab_size: int = 8000) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    # seed full 256-byte alphabet: with unk_token=None a byte unseen in the
    # corpus gets no token and silently vanishes on encode
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train([corpus_path], trainer)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--out", default="data/tokenizer.json")
    args = parser.parse_args()

    tokenizer = train_tokenizer(args.corpus, args.vocab_size)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tokenizer.save(args.out)
    print(f"saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.out}")


if __name__ == "__main__":
    main()
