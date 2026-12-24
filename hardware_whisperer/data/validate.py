"""Corpus validator: format tokens, opcode/register whitelist, comment glosses.

Each corpus line: `<|prompt|> {text} <|response|> {asm} <|end|>`, asm lines joined
by the literal \\n marker, each matching `LABEL:? OPCODE operands ; comment` with
whitelisted opcodes/registers. A missing gloss is a hard failure.
"""

from __future__ import annotations

import argparse
import re
import sys

from hardware_whisperer.data.transform import (
    END_TOKEN,
    JUMP_OPCODES,
    LINE_SEP,
    LOOP_OPCODES,
    ONE_OPERAND_OPCODES,
    OPCODES,
    PROMPT_TOKEN,
    REGISTERS,
    RESPONSE_TOKEN,
    TWO_OPERAND_OPCODES,
    ZERO_OPERAND_OPCODES,
)

FORMAT_RE = re.compile(
    r"^" + re.escape(PROMPT_TOKEN) + r" (?P<prompt>.+?) " + re.escape(RESPONSE_TOKEN)
    + r" (?P<response>.+?) " + re.escape(END_TOKEN) + r"$"
)

INSTR_RE = re.compile(
    r"^(?:(?P<label>[A-Z][A-Z0-9_]*):\s+)?"
    r"(?P<opcode>[A-Za-z]+)"
    r"(?:\s+(?P<operands>.+?))?"
    r"\s*;\s*(?P<comment>\S.*)$"
)

HEX_RE = re.compile(r"^0x[0-9A-Fa-f]+$")
DEC_RE = re.compile(r"^\d+$")
LABEL_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

# these write to their first operand, so it cannot be an immediate
WRITES_FIRST_OPERAND = {
    "MOV", "ADD", "SUB", "AND", "OR", "XOR", "SHL", "SHR", "SAL", "SAR", "ROL",
    "ROR", "RCL", "RCR", "LEA", "LDS", "LES", "XCHG", "POP", "INC", "DEC", "NOT", "NEG",
}

# match LABEL_RE but are never valid operands
RESERVED_NON_OPERANDS = {"FLAGS"}


def _valid_mem_part(part: str) -> bool:
    part = part.strip()
    if not part:
        return False
    if part in REGISTERS:
        return True
    if HEX_RE.match(part):
        return True
    if LABEL_RE.match(part) and part not in RESERVED_NON_OPERANDS:
        return True
    return False


def _valid_operand(token: str, opcode: str) -> bool:
    """One operand, checked in the context of its opcode.

    Bare all-caps identifiers are only legal as branch targets; elsewhere a typo'd
    register like `ZZ` must be rejected, not waved through as a label.
    """
    token = token.strip()
    if not token:
        return False
    if token in REGISTERS:
        return True
    if HEX_RE.match(token) or DEC_RE.match(token):
        return True
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1]
        parts = [p for p in re.split(r"[+\-]", inner) if p]
        return bool(parts) and all(_valid_mem_part(p) for p in parts)
    is_branch_opcode = opcode in JUMP_OPCODES or opcode in LOOP_OPCODES or opcode == "CALL"
    if is_branch_opcode and LABEL_RE.match(token) and token not in RESERVED_NON_OPERANDS:
        return True
    return False


def validate_instruction_line(line: str, line_no: int, instr_no: int) -> list[str]:
    """One instruction line, already split on LINE_SEP."""
    errors = []
    line = line.strip()
    if not line:
        return [f"{line_no}: response instruction {instr_no} is empty"]

    m = INSTR_RE.match(line)
    if not m:
        first_word = line.split(" ", 1)[0].strip(":")
        if first_word and not first_word.isupper():
            errors.append(
                f"{line_no}: response instruction {instr_no} looks like leaked plain "
                f"English (no opcode found): {line!r}"
            )
        else:
            errors.append(
                f"{line_no}: response instruction {instr_no} does not match "
                f"'OPCODE operands ; comment' structure: {line!r}"
            )
        return errors

    opcode = m.group("opcode")
    if opcode.upper() != opcode or opcode not in OPCODES:
        errors.append(f"{line_no}: unknown opcode {opcode!r} in instruction {instr_no}")

    comment = m.group("comment").strip()
    if not comment:
        errors.append(f"{line_no}: missing comment gloss in instruction {instr_no}")

    operands_text = m.group("operands")
    operands = [op.strip() for op in operands_text.split(",")] if operands_text else []
    for operand in operands:
        if not _valid_operand(operand, opcode):
            errors.append(
                f"{line_no}: invalid operand {operand!r} in instruction {instr_no}"
            )

    if not operands and (opcode in JUMP_OPCODES or opcode in LOOP_OPCODES or opcode == "CALL"):
        errors.append(f"{line_no}: {opcode} in instruction {instr_no} is missing a target operand")
    elif opcode in OPCODES:
        expected = (
            0 if opcode in ZERO_OPERAND_OPCODES
            else 1 if opcode in ONE_OPERAND_OPCODES
            else 2 if opcode in TWO_OPERAND_OPCODES
            else None
        )
        if len(operands) != expected:
            errors.append(
                f"{line_no}: {opcode} takes {expected} operand(s), got {len(operands)} "
                f"in instruction {instr_no}"
            )
        elif opcode in WRITES_FIRST_OPERAND and (
            HEX_RE.match(operands[0]) or DEC_RE.match(operands[0])
        ):
            errors.append(
                f"{line_no}: {opcode} cannot write to immediate {operands[0]!r} "
                f"in instruction {instr_no}"
            )

    return errors


def validate_line(line: str, line_no: int) -> list[str]:
    """One full corpus line, one training example."""
    line = line.rstrip("\n")
    if "\n" in line:
        return [f"{line_no}: contains a raw newline (use the literal {LINE_SEP!r} separator instead)"]

    m = FORMAT_RE.match(line.strip())
    if not m:
        return [f"{line_no}: does not match '<|prompt|> ... <|response|> ... <|end|>' format"]

    errors = []
    prompt_text = m.group("prompt").strip()
    if not prompt_text:
        errors.append(f"{line_no}: empty prompt")

    response_text = m.group("response").strip()
    instructions = [s for s in re.split(r"\s*\\n\s*", response_text)]
    instructions = [s for s in instructions if s.strip()]
    if not instructions:
        errors.append(f"{line_no}: response has no assembly instructions")
    for instr_no, instr in enumerate(instructions, 1):
        errors.extend(validate_instruction_line(instr, line_no, instr_no))
    return errors


def validate_corpus(path: str) -> list[str]:
    errors = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                errors.extend(validate_line(line, line_no))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", default="data/corpus.txt")
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()

    errors = validate_corpus(args.corpus)
    for error in errors[: args.max_errors]:
        print(error)
    if len(errors) > args.max_errors:
        print(f"... {len(errors) - args.max_errors} more errors")
    if errors:
        sys.exit(f"{len(errors)} validation errors in {args.corpus}")
    print(f"{args.corpus}: valid")


if __name__ == "__main__":
    main()
