from hardware_whisperer.data.transform import SPECIAL_TOKENS, generate_corpus
from hardware_whisperer.tokenizer import train_tokenizer


def _train(tmp_path, vocab_size=600):
    corpus = tmp_path / "corpus.txt"
    generate_corpus(300, seed=3, use_tinystories=False, out_path=str(corpus))
    return train_tokenizer(str(corpus), vocab_size=vocab_size)


def test_special_tokens_survive_round_trip(tmp_path):
    tokenizer = _train(tmp_path)
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        assert token_id is not None, f"missing special token {token}"
        # specials must stay atomic
        assert tokenizer.encode(token, add_special_tokens=False).ids == [token_id]

    text = f"{SPECIAL_TOKENS[0]} hello {SPECIAL_TOKENS[1]} MOV AX, BX ; hi {SPECIAL_TOKENS[2]}"
    ids = tokenizer.encode(text).ids
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert SPECIAL_TOKENS[0] in decoded
    assert SPECIAL_TOKENS[1] in decoded
    assert SPECIAL_TOKENS[2] in decoded


def test_hex_and_bracket_operands_round_trip(tmp_path):
    tokenizer = _train(tmp_path)
    sample = "MOV [BX+SI], 0x1F ; store the value"
    ids = tokenizer.encode(sample).ids
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert decoded == sample


def test_label_syntax_round_trips(tmp_path):
    tokenizer = _train(tmp_path)
    sample = "HEAT_LOOP: JMP HEAT_LOOP ; keep looping"
    ids = tokenizer.encode(sample).ids
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert decoded == sample
