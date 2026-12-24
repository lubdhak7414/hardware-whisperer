import random

import pytest

from hardware_whisperer.data.transform import (
    END_TOKEN,
    PROMPT_BANK,
    PROMPT_TOKEN,
    RESPONSE_TOKEN,
    make_example,
)
from hardware_whisperer.data.validate import validate_line


def _wrap(response: str, prompt: str = "a test prompt") -> str:
    return f"{PROMPT_TOKEN} {prompt} {RESPONSE_TOKEN} {response} {END_TOKEN}"


def test_validate_line_accepts_good_line():
    line = _wrap("MOV AX, BX ; move the dog into place \\n HLT ; end of story")
    assert validate_line(line, 1) == []


def test_validate_line_rejects_bad_opcode():
    line = _wrap("FROB AX, BX ; not a real opcode")
    errors = validate_line(line, 2)
    assert any("unknown opcode" in e for e in errors)


def test_validate_line_rejects_missing_gloss():
    line = _wrap("MOV AX, BX")
    errors = validate_line(line, 3)
    assert any(
        "does not match" in e or "missing comment" in e
        for e in errors
    )


def test_validate_line_rejects_plain_english_leak():
    line = _wrap("the dog ran home quickly")
    errors = validate_line(line, 4)
    assert any("leaked plain English" in e for e in errors)


def test_validate_line_rejects_bad_register_operand():
    line = _wrap("MOV ZZ, BX ; bad register")
    errors = validate_line(line, 5)
    assert any("invalid operand" in e for e in errors)


def test_validate_line_rejects_raw_newline():
    line = _wrap("MOV AX, BX ; fine") + "\n" + "extra"
    errors = validate_line(line, 6)
    assert any("raw newline" in e for e in errors)


def test_validate_line_accepts_memory_and_label_operands():
    line = _wrap(
        "MOV [GARDEN_PTR], AX ; store the garden \\n "
        "JMP STORY_LOOP ; keep going \\n "
        "INT 0x21 ; ask the system \\n HLT ; done"
    )
    assert validate_line(line, 7) == []


def test_validate_line_rejects_missing_format_tokens():
    errors = validate_line("just some text with no tokens at all", 8)
    assert any("does not match" in e for e in errors)


@pytest.mark.parametrize(
    "instruction",
    ["MOV ; x", "MOV AX ; x", "HLT AX, BX, CX ; x", "MOV 0x1, AX ; x", "POP 0x5 ; x",
     "JMP FOO, BAR ; x"],
)
def test_validate_line_rejects_wrong_operands(instruction):
    assert validate_line(_wrap(instruction), 9)


def test_generated_corpus_passes_validator():
    rng = random.Random(0)
    for index, prompt in enumerate(PROMPT_BANK * 20):
        assert validate_line(make_example(prompt, rng), index) == []
