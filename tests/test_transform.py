import random

from hardware_whisperer.data.transform import (
    NounAssigner,
    generate_corpus,
    make_example,
    transform_text,
)
from hardware_whisperer.data.validate import validate_corpus, validate_line


def test_transform_text_is_deterministic_per_seed():
    text = "Lily and her mom went to the park to play with a red kite."
    a = transform_text(text, random.Random(42))
    b = transform_text(text, random.Random(42))
    assert a == b


def test_transform_text_yields_two_to_six_lines():
    for text in [
        "Hi.",
        "How do I make a cup of tea?",
        "Once upon a time, a small dog named Max wanted to find his ball, "
        "and he ran, and he jumped, and he barked, and he slept, and he woke up.",
    ]:
        lines = transform_text(text, random.Random(0))
        assert 2 <= len(lines) <= 6


def test_noun_assigner_is_stable_and_falls_back_to_memory():
    assigner = NounAssigner()
    first = assigner.assign("dog")
    assert assigner.assign("dog") == first  # stable on repeat
    seen = {assigner.assign(f"noun{i}") for i in range(10)}
    assert any(op.startswith("[") and op.endswith("_PTR]") for op in seen)


def test_generate_corpus_offline_is_deterministic(tmp_path):
    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    generate_corpus(200, seed=7, use_tinystories=False, out_path=str(out_a))
    generate_corpus(200, seed=7, use_tinystories=False, out_path=str(out_b))
    assert out_a.read_text() == out_b.read_text()


def test_generate_corpus_passes_validator(tmp_path):
    out = tmp_path / "corpus.txt"
    kept = generate_corpus(500, seed=1, use_tinystories=False, out_path=str(out))
    assert kept == 500
    errors = validate_corpus(str(out))
    assert errors == [], errors[:10]


def test_make_example_has_no_raw_newline():
    rng = random.Random(0)
    example = make_example("A story with, several, clauses, to split, into lines.", rng)
    assert "\n" not in example
    assert validate_line(example, 1) == []
