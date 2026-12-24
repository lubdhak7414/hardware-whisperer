"""Rule-based rewriter: plain English in, fake 8086 assembly out.

Prompts are clause-split; each clause becomes `OPCODE operands ; gloss` via a verb
table and a per-example stable noun -> register mapping. Training strings, one per
physical line:

    <|prompt|> {text} <|response|> {asm lines joined by literal \\n} <|end|>

Offline by default via a built-in prompt bank. --tinystories pulls real openings
from roneneldan/TinyStories and falls back to the bank on any failure.
"""

from __future__ import annotations

import argparse
import os
import random
import re

PROMPT_TOKEN = "<|prompt|>"
RESPONSE_TOKEN = "<|response|>"
END_TOKEN = "<|end|>"
PAD_TOKEN = "<|pad|>"
SPECIAL_TOKENS = [PROMPT_TOKEN, RESPONSE_TOKEN, END_TOKEN, PAD_TOKEN]

# literal 2-char marker joining instruction lines within one response
LINE_SEP = "\\n"

# handed to nouns in order; SP/BP/segment regs reserved
GP_REGISTER_POOL = ["AX", "BX", "CX", "DX", "SI", "DI"]

REGISTERS = {
    "AX", "BX", "CX", "DX", "AH", "AL", "BH", "BL", "CH", "CL", "DH", "DL",
    "SI", "DI", "BP", "SP", "CS", "DS", "ES", "SS", "IP",
}

# 8086 opcode whitelist; validate.py imports these same sets
ZERO_OPERAND_OPCODES = {
    "NOP", "HLT", "RET", "CLI", "STI", "CLC", "STC", "CLD", "STD", "PUSHF", "POPF",
    "IRET", "CBW", "CWD", "AAA", "AAS", "AAM", "AAD", "DAA", "DAS", "WAIT", "LOCK",
    "MOVSB", "MOVSW", "LODSB", "LODSW", "STOSB", "STOSW", "CMPSB", "CMPSW",
    "SCASB", "SCASW", "XLAT",
}
ONE_OPERAND_OPCODES = {
    "PUSH", "POP", "INC", "DEC", "NOT", "NEG", "CALL", "JMP", "JE", "JNE", "JZ",
    "JNZ", "JA", "JB", "JG", "JL", "JGE", "JLE", "JC", "JNC", "LOOP", "LOOPE",
    "LOOPNE", "INT", "IN", "OUT", "MUL", "DIV", "IMUL", "IDIV",
}
TWO_OPERAND_OPCODES = {
    "MOV", "ADD", "SUB", "AND", "OR", "XOR", "CMP", "TEST", "SHL", "SHR", "SAL",
    "SAR", "ROL", "ROR", "RCL", "RCR", "LEA", "LDS", "LES", "XCHG",
}
OPCODES = ZERO_OPERAND_OPCODES | ONE_OPERAND_OPCODES | TWO_OPERAND_OPCODES

# take a label operand, not register/memory
JUMP_OPCODES = {
    "JMP", "JE", "JNE", "JZ", "JNZ", "JA", "JB", "JG", "JL", "JGE", "JLE", "JC", "JNC",
}
LOOP_OPCODES = {"LOOP", "LOOPE", "LOOPNE"}
CALL_OPCODES = {"CALL"}

# verb -> opcode, hand-inflected; no stemmer keeps it deterministic
VERB_OPCODES: dict[str, str] = {}


def _add_verb(opcode: str, *words: str) -> None:
    for word in words:
        VERB_OPCODES[word] = opcode


_add_verb("JMP", "run", "runs", "ran", "running", "go", "goes", "went", "going",
           "walk", "walks", "walked", "walking", "jump", "jumps", "jumped", "jumping",
           "move", "moves", "moved", "moving", "travel", "travels", "traveled")
_add_verb("MOV", "take", "takes", "took", "taking", "get", "gets", "got", "getting",
           "want", "wants", "wanted", "wanting", "need", "needs", "needed", "needing",
           "have", "has", "had", "having", "hold", "holds", "held", "holding",
           "eat", "eats", "ate", "eating", "make", "makes", "made", "making",
           "carry", "carries", "carried", "carrying", "bring", "brings", "brought")
_add_verb("POP", "grab", "grabs", "grabbed", "grabbing", "pull", "pulls", "pulled",
           "pulling", "pick", "picks", "picked", "picking")
_add_verb("PUSH", "give", "gives", "gave", "giving", "push", "pushes", "pushed",
           "pushing", "hand", "hands", "handed", "handing", "share", "shares", "shared")
_add_verb("LOOP", "count", "counts", "counted", "counting", "repeat", "repeats",
           "repeated", "repeating", "practice", "practices", "practiced")
_add_verb("ADD", "add", "adds", "added", "adding", "love", "loves", "loved", "loving",
           "like", "likes", "liked", "liking", "win", "wins", "won", "winning",
           "help", "helps", "helped", "helping", "enjoy", "enjoys", "enjoyed")
_add_verb("SUB", "hate", "hates", "hated", "hating", "lose", "loses", "lost", "losing",
           "remove", "removes", "removed", "removing", "miss", "misses", "missed")
_add_verb("HLT", "stop", "stops", "stopped", "stopping", "sleep", "sleeps", "slept",
           "sleeping", "end", "ends", "ended", "ending", "finish", "finishes",
           "finished", "finishing", "rest", "rests", "rested", "resting")
_add_verb("INT", "ask", "asks", "asked", "asking", "cry", "cries", "cried", "crying",
           "shout", "shouts", "shouted", "shouting", "surprise", "surprised",
           "surprising", "wonder", "wonders", "wondered", "wondering")
_add_verb("CMP", "compare", "compares", "compared", "comparing", "check", "checks",
           "checked", "checking", "see", "sees", "saw", "seeing", "look", "looks",
           "looked", "looking", "find", "finds", "found", "finding", "notice",
           "notices", "noticed", "watch", "watches", "watched", "watching")
_add_verb("CALL", "call", "calls", "called", "calling", "visit", "visits", "visited",
           "visiting", "meet", "meets", "met", "meeting")
_add_verb("RET", "return", "returns", "returned", "returning", "come", "comes", "came",
           "coming")
_add_verb("SHL", "grow", "grows", "grew", "growing", "build", "builds", "built",
           "building")
_add_verb("SHR", "shrink", "shrinks", "shrank", "shrinking", "break", "breaks",
           "broke", "breaking")
_add_verb("STI", "open", "opens", "opened", "opening", "start", "starts", "started",
           "starting", "begin", "begins", "began", "beginning", "wake", "wakes",
           "woke", "waking")
_add_verb("CLI", "close", "closes", "closed", "closing")
_add_verb("XOR", "fight", "fights", "fought", "fighting", "mix", "mixes", "mixed",
           "mixing", "change", "changes", "changed", "changing")
_add_verb("AND", "fix", "fixes", "fixed", "fixing", "join", "joins", "joined",
           "joining", "keep", "keeps", "kept", "keeping")
_add_verb("OR", "choose", "chooses", "chose", "choosing", "decide", "decides",
           "decided", "deciding")
_add_verb("NOT", "refuse", "refuses", "refused", "refusing", "deny", "denies", "denied")
_add_verb("TEST", "wonder", "test", "tests", "tested", "testing", "try", "tries",
           "tried", "trying")
_add_verb("WAIT", "wait", "waits", "waited", "waiting")
_add_verb("LEA", "plan", "plans", "planned", "planning", "point", "points", "pointed")

STOPWORDS = {
    "a", "an", "the", "and", "but", "or", "so", "to", "of", "in", "on", "at", "for",
    "with", "from", "as", "is", "was", "were", "are", "be", "been", "being", "it",
    "its", "he", "she", "they", "them", "his", "her", "their", "this", "that",
    "these", "those", "i", "you", "we", "my", "your", "our", "do", "does", "did",
    "not", "no", "then", "than", "when", "where", "what", "who", "why", "how",
    "if", "because", "very", "just", "also", "up", "down", "out", "over", "under",
    "again", "once", "there", "here", "some", "more", "most", "other", "such",
    "only", "own", "same", "too", "can", "will", "should", "now", "into", "about",
    "after", "before", "through", "during", "above", "below", "both", "each",
    "few", "all", "any", "s", "t", "don", "m", "ll", "ve", "re", "d", "let",
    "one", "day", "little", "would", "could", "him", "us", "me",
}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

WORD_RE = re.compile(r"[A-Za-z']+")
CLAUSE_SPLIT_RE = re.compile(r"[.!?;,]+|\band\b|\bthen\b")

# offline prompt bank: questions + story openings, no network needed
PROMPT_BANK = [
    "How do I make a cup of tea?",
    "What should I do when I feel nervous before a test?",
    "Why is the sky blue?",
    "Tell me a story about a brave knight.",
    "How do birds know where to fly in the winter?",
    "What is the best way to fall asleep quickly?",
    "Once upon a time, a small dog named Max wanted to find his ball.",
    "Lily and her mom went to the park to play with a red kite.",
    "Tom was a curious boy who loved to explore the old forest.",
    "How can I make my little sister stop crying?",
    "What happens when you mix blue and yellow paint?",
    "A tiny mouse named Pip found a piece of cheese under the table.",
    "Why do we need to sleep every night?",
    "How do plants grow from a tiny seed into a big tree?",
    "The sun was setting and the children ran home for dinner.",
    "What should I pack for a camping trip?",
    "Ben and his dog Rex went for a long walk in the rain.",
    "How do airplanes stay up in the sky?",
    "A little girl named Ana wanted to bake a cake for her grandma.",
    "What is the fastest way to learn a new language?",
    "The old cat sat by the window and watched the birds outside.",
    "How do I take care of a new puppy?",
    "Why does the moon change shape every night?",
    "Sam and Jill built a sandcastle by the ocean before lunch.",
    "What should I do if I get lost in a big city?",
    "A brave firefighter named Joe rushed into the burning building.",
    "How do computers understand what we type?",
    "The little robot wanted to make friends with the children.",
    "What is the best way to grow a vegetable garden?",
    "Mia found a lost kitten and decided to take it home.",
    "How do I fix a bicycle tire that has gone flat?",
    "The king asked his knights to find the missing treasure.",
    "Why do leaves change color in the autumn?",
    "A young wizard practiced his first magic spell in secret.",
    "How can I be a better friend to the new kid at school?",
    "The farmer woke up early to feed all of his animals.",
    "What happens inside a volcano before it erupts?",
    "Two best friends decided to build a treehouse together.",
    "How do I remember things for a big exam?",
    "The princess wanted to explore the world outside her castle.",
    "Why do some animals hibernate during the winter?",
    "A hungry bear searched the forest for berries and honey.",
    "How do I make new friends at a new school?",
    "The old sailor told stories about his journeys across the sea.",
    "What is the best way to stay calm during a thunderstorm?",
    "A little boy named Eli lost his favorite toy at the beach.",
    "How does the internet let people talk across the world?",
    "The gardener planted seeds and waited patiently for spring.",
    "Why should I brush my teeth every morning and night?",
    "A curious cat climbed to the top of the tallest tree.",
    "What should I say to cheer up a sad friend?",
]


class NounAssigner:
    """Stable noun -> register mapping per response; overflow gets `[NOUN_PTR]` operands."""

    def __init__(self) -> None:
        self._assignments: dict[str, str] = {}

    def assign(self, noun: str) -> str:
        key = noun.lower()
        if key in self._assignments:
            return self._assignments[key]
        index = len(self._assignments)
        if index < len(GP_REGISTER_POOL):
            operand = GP_REGISTER_POOL[index]
        else:
            operand = f"[{_slug(noun)}_PTR]"
        self._assignments[key] = operand
        return operand


def _slug(word: str) -> str:
    """UPPER_SNAKE identifier, never empty, always leads with a letter."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", word).upper()
    if not cleaned:
        return "X"
    if not cleaned[0].isalpha():
        cleaned = "X" + cleaned
    return cleaned


def _lemma_opcode(word: str) -> str | None:
    """Verb opcode lookup: raw word first, then crude suffix strips."""
    word = word.lower()
    if word in VERB_OPCODES:
        return VERB_OPCODES[word]
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            stripped = word[: -len(suffix)]
            if stripped in VERB_OPCODES:
                return VERB_OPCODES[stripped]
    return None


_FALLBACK_OPCODES = ["MOV", "CMP", "AND", "OR", "TEST", "NOP"]


def _split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(text) if p.strip()]
    return parts if parts else [text.strip()]


# closers for prompts too short to yield 2 clauses, rotated so they vary
_FILLER_GLOSSES = [
    "reach a conclusion",
    "end of trace",
    "case closed",
    "story fragment ends",
    "conclusion reached",
    "await further input",
    "nothing further to report",
]


def _ensure_min_clauses(clauses: list[str], rng: random.Random) -> list[str]:
    """Top up to 2 clauses, word-split before falling back to filler."""
    if len(clauses) >= 2:
        return clauses
    words = clauses[0].split()
    if len(words) >= 4:
        mid = len(words) // 2
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    return clauses + [rng.choice(_FILLER_GLOSSES)]


def _find_verb_and_nouns(clause: str) -> tuple[str | None, list[str]]:
    """First recognized verb opcode plus ordered noun candidates."""
    words = WORD_RE.findall(clause)
    opcode = None
    verb_word = None
    for word in words:
        candidate = _lemma_opcode(word)
        if candidate is not None:
            opcode = candidate
            verb_word = word
            break
    nouns = [
        w for w in words
        if w.lower() not in STOPWORDS
        and w.lower() not in NUMBER_WORDS
        and w != verb_word
        and len(w) > 1
    ]
    return opcode, nouns


def _find_number(clause: str) -> int | None:
    for word in WORD_RE.findall(clause):
        if word.lower() in NUMBER_WORDS:
            return NUMBER_WORDS[word.lower()]
    digits = re.findall(r"\d+", clause)
    if digits:
        return int(digits[0]) % 65536  # registers are 16-bit
    return None


def _make_label(word: str, opcode: str) -> str:
    suffix = "_LOOP" if opcode in LOOP_OPCODES else "_ROUTINE" if opcode in CALL_OPCODES else "_BRANCH" if opcode in JUMP_OPCODES else "_TARGET"
    return _slug(word) + suffix


def _build_line(
    clause: str, line_index: int, assigner: NounAssigner, rng: random.Random
) -> str:
    """One `OPCODE operands ; gloss` line for a clause."""
    opcode, nouns = _find_verb_and_nouns(clause)
    if opcode is None:
        opcode = _FALLBACK_OPCODES[line_index % len(_FALLBACK_OPCODES)]
    number = _find_number(clause)
    immediate = f"0x{number:X}" if number is not None else f"0x{(line_index + 1):X}"

    if opcode in ZERO_OPERAND_OPCODES:
        operand_str = ""
    elif opcode in JUMP_OPCODES or opcode in LOOP_OPCODES or opcode in CALL_OPCODES:
        keyword = nouns[0] if nouns else clause.split()[0] if clause.split() else "STEP"
        operand_str = " " + _make_label(keyword, opcode)
    elif opcode == "INT":
        # interrupt vectors are 8-bit
        operand_str = f" 0x{number % 256:X}" if number is not None else " " + immediate
    elif opcode in ONE_OPERAND_OPCODES:
        dest = assigner.assign(nouns[0]) if nouns else rng.choice(GP_REGISTER_POOL)
        operand_str = " " + dest
    else:  # two-operand
        dest = assigner.assign(nouns[0]) if nouns else rng.choice(GP_REGISTER_POOL)
        if len(nouns) > 1:
            src = assigner.assign(nouns[1])
        else:
            src = immediate
        operand_str = f" {dest}, {src}"

    gloss = clause.strip()
    if not gloss:
        gloss = "no further detail"
    return f"{opcode}{operand_str} ; {gloss}"


def transform_text(text: str, rng: random.Random) -> list[str]:
    """One prompt in, 2-6 instruction lines out."""
    clauses = _split_clauses(text)
    clauses = _ensure_min_clauses(clauses, rng)
    clauses = clauses[:6]

    assigner = NounAssigner()
    lines = [
        _build_line(clause, index, assigner, rng) for index, clause in enumerate(clauses)
    ]
    if len(lines) < 2:
        lines.append("HLT ; end of response")
    return lines[:6]


def make_example(prompt_text: str, rng: random.Random) -> str:
    """One full `<|prompt|> ... <|response|> ... <|end|>` training string."""
    prompt_text = " ".join(prompt_text.split())  # corpus is one example per line
    lines = transform_text(prompt_text, rng)
    response = f" {LINE_SEP} ".join(lines)
    return f"{PROMPT_TOKEN} {prompt_text} {RESPONSE_TOKEN} {response} {END_TOKEN}"


def _iter_tinystories(n: int, seed: int):
    """Yield up to n TinyStories openings; yields nothing on any failure."""
    try:
        from datasets import load_dataset

        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
        count = 0
        for row in ds:
            text = row.get("text", "").strip()
            if not text:
                continue
            # opening 1-2 sentences only, keeps prompt inside block_size
            opening = re.split(r"(?<=[.!?])\s+", text)[:2]
            yield " ".join(opening)
            count += 1
            if count >= n:
                return
    except Exception as exc:  # noqa: BLE001  degrade to the offline bank
        print(f"--tinystories fetch failed ({exc}); falling back to the offline prompt bank")
        return


def generate_corpus(
    n: int, seed: int, use_tinystories: bool, out_path: str
) -> int:
    """Write n training lines; deterministic per seed in offline mode."""
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    prompts: list[str] = []
    if use_tinystories:
        prompts.extend(_iter_tinystories(n, seed))

    bank = list(PROMPT_BANK)
    rng.shuffle(bank)
    bank_index = 0
    while len(prompts) < n:
        prompts.append(bank[bank_index % len(bank)])
        bank_index += 1

    kept = 0
    with open(out_path, "w") as f:
        for prompt_text in prompts[:n]:
            f.write(make_example(prompt_text, rng) + "\n")
            kept += 1
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5000, help="number of training examples to write")
    parser.add_argument("--out", default="data/corpus.txt")
    parser.add_argument(
        "--tinystories", action="store_true",
        help="pull real openings from roneneldan/TinyStories via datasets (falls back offline on failure)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    kept = generate_corpus(args.n, args.seed, args.tinystories, args.out)
    print(f"wrote {kept} examples to {args.out}")


if __name__ == "__main__":
    main()
