"""Place each row in one of the eval's 7 task types (or "other"), and work out translation direction.

A row's own task label is used when it names a task clearly (ner, sentiment, translation, ...).
Vague labels (instruction, multitask, general) and missing labels fall back to rules on the prompt
and answer text. Every row records how it was placed: "label", "text" (rules) or "unplaced".
"""

from __future__ import annotations

import re
from collections import Counter

from . import langs as L

CATEGORIES = ("knowledge", "nli", "maths", "reading", "translation", "classification", "extraction")
OTHER = "other"

_LABELS = {
    "translation": "translation mt machine_translation translate",
    "extraction": "ner named_entity_recognition named_entity_recognition_converted slot_filling slots "
                  "information_extraction extraction entity_extraction",
    "classification": "classification text_classification sentiment sentiment_analysis topic topic_classification "
                      "news_topic_classification news_classification intent intent_detection intent_classification "
                      "hate hate_speech hate_speech_detection offensive emotion emotion_classification",
    "nli": "nli xnli natural_language_inference entailment rte",
    "maths": "math maths mathematics gsm8k mgsm arithmetic math_reasoning math_word_problems",
    "knowledge": "mcq multiple_choice multiple_choice_qa mmlu knowledge exam",
    "reading": "reading_comprehension rc extractive_qa squad belebele",
    "qa": "qa question_answering open_qa closed_qa",              # reading or knowledge: decided by the text
    "other:summarisation": "summarization summarisation summary headline_generation",
    "other:generation": "generation text_generation creative_writing story poem dialogue chat_response",
}
LABEL_MAP = {w: cat for cat, words in _LABELS.items() for w in words.split()}
VAGUE = {"instruction", "instructions", "instruct", "multitask", "general", "chat", "other", "misc", "mixed", "sft"}

_rx = lambda p: re.compile(p, re.I)
TRANSLATE = _rx(r"translat|tafsiri|fassar|humusha|tradui|traduc|ìtumọ̀")
NLI = _rx(r"premise|hypothesis|entail|contradict|\bnli\b")
MATH_WORDS = _rx(r"\bmaths?\b|calculat|\bsolve\b|how many|how much|\bsum of\b|equation|arithmetic|hesabu|lissafi")
EXTRACT = _rx(r"extract|named[- ]entit|\bner\b|\bentities\b|\bslots?\b|entity types?")
ENTITY_ANSWER = re.compile(r'"type"\s*:\s*"[A-Z_]+"|^\s*[A-Z_]{3,}\s*:\s*\S|\b[BI]-[A-Z]{2,}\b|\$\$', re.M)
CLASSIFY = _rx(r"classif|categor|sentiment|\blabel|\btopic|\bintent|hate|offensive|abusive|positive|negative|"
               r"neutral|emotion|which of the following|choose (?:one|from)")
READ = _rx(r"context|passage|article|paragraph|muktadha|read the|based on the (?:text|above)|according to the (?:text|passage)")
SUMMARISE = _rx(r"summar|tl;?dr|muhtasari|headline|title for")
OPTIONS_LINES = re.compile(r"(?m)^\s*(?:\(?[A-Da-d]\)|[A-Da-d][.:)]|\(?[1-4]\))\s+\S")
OPTIONS_INLINE = re.compile(r"(?:^|\s)\(?A[).:]\s.+?\s\(?B[).:]\s.+?\s\(?C[).:]\s", re.S)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
FINAL_NUMBER = re.compile(r"(?:####\s*)?-?\d+(?:[.,]\d+)?\s*[.)*]*\s*$")
SUBKIND = [("intent", _rx(r"\bintent")), ("topic", _rx(r"\btopic|categor|news|subject")),
           ("sentiment", _rx(r"sentiment|positive|negative|neutral")),
           ("hate", _rx(r"hate|abusive|offensive|toxic")), ("emotion", _rx(r"emotion"))]
LABEL_IN_ANSWER = re.compile(r'"type"\s*:\s*"([A-Z_]+)"|^\s*([A-Z][A-Z_]{1,})\s*:|\b[BI]-([A-Z_]{2,})\b|\$\$\s*([A-Z_]+)\s*:', re.M)


def words(s: str) -> int:
    return len(s.split())


def is_mcq(prompt: str) -> bool:
    return len(OPTIONS_LINES.findall(prompt)) >= 3 or bool(OPTIONS_INLINE.search(prompt))


def map_label(value: str) -> str | None:
    """Category for a task label, 'qa' (needs the text to decide), 'vague', or None if unknown."""
    key = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    if key in VAGUE:
        return "vague"
    for part in key.split("_"):           # e.g. "afrisenti_sentiment", "flores_translation"
        if part in LABEL_MAP and LABEL_MAP[part] != "qa":
            return LABEL_MAP[part]
    return None


def _qa(prompt: str) -> str:
    long_prompt = words(prompt) >= 80
    if long_prompt or READ.search(prompt):
        return "reading"
    return "knowledge"


def from_text(prompt: str, answer: str) -> tuple[str, str]:
    """(category, subkind) guessed from the text alone. subkind is '' when there is nothing to add."""
    short = words(answer) <= 4 and len(answer) <= 60
    if TRANSLATE.search(prompt) and (not short or words(prompt) < 60):
        return "translation", ""
    if NLI.search(prompt):
        return "nli", ""
    if is_mcq(prompt):
        return ("reading", "mcq") if words(prompt) >= 120 or READ.search(prompt) else ("knowledge", "mcq")
    if (MATH_WORDS.search(prompt) and NUMBER.search(prompt)) or \
            re.search(r"\d\s*[-+*/×÷]\s*\d+(?:[.,]\d+)?\s*=\s*-?\d", answer):     # worked arithmetic: 3 + 4 = 7
        return "maths", ""
    if EXTRACT.search(prompt) or ENTITY_ANSWER.search(answer):
        return "extraction", ""
    if CLASSIFY.search(prompt) and short:
        return "classification", ""
    if SUMMARISE.search(prompt):
        return OTHER, "summarisation"
    if READ.search(prompt) and words(prompt) >= 40:
        return "reading", ""
    if prompt.rstrip().endswith("?") and words(prompt) <= 60:
        return "knowledge", "open"
    return OTHER, "general"


def place(row) -> tuple[str, str, str, list[str]]:
    """(category, subkind, how, unknown_labels) for one row."""
    unknown = []
    cat = None
    for lab in row.task_labels:
        m = map_label(lab)
        if m is None:
            unknown.append(lab)
        elif m != "vague":
            cat = m
            break
    if cat is not None:
        how = "label"
        sub = ""
        if cat == "qa":
            cat = _qa(row.prompt)
        if cat.startswith(OTHER + ":"):
            cat, sub = OTHER, cat.split(":", 1)[1]
    else:
        cat, sub = from_text(row.prompt, row.answer)
        how = "unplaced" if (cat, sub) == (OTHER, "general") else "text"
    if cat in ("knowledge", "reading") and not sub:
        sub = "mcq" if is_mcq(row.prompt) else "open"
    if cat == "classification":
        text = row.prompt[:400]
        sub = next((k for k, rx in SUBKIND if rx.search(text)), "other")
    return cat, sub, how, unknown


def answer_labels(answer: str) -> set[str]:
    """Entity / slot type names used in an extraction answer."""
    return {next(g for g in m.groups() if g) for m in LABEL_IN_ANSWER.finditer(answer)}


def ends_in_number(answer: str) -> bool:
    return bool(FINAL_NUMBER.search(answer.strip()))


# ---------------------------------------------------------------- translation direction

def parse_direction(value: str | None) -> tuple[str, str] | None:
    if not value:
        return None
    parts = [p for p in re.split(r"\s*(?:->|→|>|\bto\b|_to_|2|-|_)\s*", value.strip()) if p]
    codes = [L.normalise(p) for p in parts]
    codes = [c for c in codes if c and c not in ("latn", "ethi", "arab")]
    return (codes[0], codes[-1]) if len(codes) >= 2 else None


def detect_direction(det_prompt: Counter, det_answer: Counter) -> tuple[str, str] | None:
    """(source, target) from language ID; None when the answer's language is unknown."""
    tgt = L.primary(det_answer)
    if tgt is None:
        return None
    others = Counter({c: w for c, w in det_prompt.items() if c not in ("und", tgt, "eng")})
    src = L.primary(others)
    if tgt == "eng":
        return (src, "eng") if src else None
    prompt_letters = det_prompt.get("eng", 0) + sum(others.values())
    if src and others[src] >= 0.15 * prompt_letters:      # a real non-English source text, not a stray word
        return src, tgt
    return "eng", tgt


def direction_kind(src: str | None, tgt: str | None) -> str:
    if not src or not tgt:
        return "unknown"
    if src == "eng" and tgt != "eng":
        return "en>X"
    if tgt == "eng" and src != "eng":
        return "X>en"
    return "X>Y"
