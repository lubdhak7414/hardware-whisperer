# Hardware Whisperer

A tiny GPT, trained from scratch, that answers everything as 8086 assembly. Ask it a question and you get registers, interrupts, and a running commentary in the comment glosses.

```
User:  How do I make a cup of tea?
Model: MOV AX, WATER_TEMP
       CMP AX, 100          ; wait for boil
       JNE HEAT_LOOP
       PUSH LEAVES
       INT 21H              ; steep syscall
```

Assembly turns out to be a great target for a very small model. The opcode vocabulary is tiny, line structure is rigid, and operand patterns repeat constantly, so a 6-layer model picks up the syntax fast. The comedy lives in the mapping from everyday concepts to hardware, and that mapping is baked into the dataset by a rule-based rewriter rather than left for the model to invent.

## How the pipeline works

1. `data/transform.py` rewrites plain English into pseudo-assembly. Verbs map to opcodes (`go` becomes `JMP`, `check` becomes `CMP`, `stop` becomes `HLT`), nouns get registers assigned in order of appearance, and every line keeps its source clause as a `;` gloss. Runs fully offline from a built-in prompt bank, or pulls real story openings from TinyStories with `--tinystories`.
2. `data/validate.py` checks every corpus line against an 8086 opcode and register whitelist. Unknown opcode, bad operand, or a missing gloss all fail hard before any GPU time is spent.
3. A byte-level BPE tokenizer (8k vocab) keeps hex literals, `[BX+SI]` operands, and labels intact through encode/decode.
4. A decoder-only transformer (6 layers, 6 heads, 384 wide, about 14M params) trains on `<|prompt|> ... <|response|> ... <|end|>` strings with a line-level train/val split, best-val checkpointing, and early stopping.

Checkpoints embed their own tokenizer, so `checkpoints/model.pt` is the only file you need to sample from a trained model.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate

# build and check a corpus, no network needed
python -m hardware_whisperer.data.transform --n 20000 --out data/corpus.txt
python -m hardware_whisperer.data.validate data/corpus.txt

# tokenizer, then train
python -m hardware_whisperer.tokenizer --corpus data/corpus.txt --out data/tokenizer.json
python -m hardware_whisperer.train --steps 6000 --batch-size 32

# ask it something
python -m hardware_whisperer.sample "How do I make a cup of tea?"
```

## Training on a free GPU

`notebooks/train_kaggle.ipynb` runs the whole pipeline on a Kaggle or Colab T4. Two things make that practical:

- fp16 autocast plus a GradScaler kick in automatically on CUDA (T4 and P100 have no usable bf16)
- `--resume` restores model, optimizer, scaler, and step from the checkpoint, so a long run can span several capped sessions

`--compile` is opt-in and falls back to eager mode if `torch.compile` fails on the platform image.

## Demo

```bash
pip install -e ".[demo]"
python -m hardware_whisperer
```

A green-on-black CRT terminal opens at `localhost:7860`. Type a prompt, press RUN.

![Hardware Whisperer demo](docs/demo.png)

## Layout

```
hardware_whisperer/
  data/transform.py   english -> pseudo-assembly rewriter
  data/validate.py    opcode/register whitelist validator
  tokenizer.py        byte-level BPE
  model.py            decoder-only transformer
  train.py            resumable fp16 training loop
  sample.py           prompt -> assembly response
  app.py              gradio CRT demo
notebooks/train_kaggle.ipynb
tests/
```

`pytest` covers the transform, validator, tokenizer round-trips, model, and a full CPU training smoke run.

## License

MIT
