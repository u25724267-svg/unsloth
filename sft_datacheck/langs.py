"""Language codes, names, and language ID of row text with GlotLID.

Every language is referred to by its ISO 639-3 code as the eval uses it (swa, orm, ...).
`normalise` turns the many spellings found in datasets (sw, swh, Swahili, zul_Latn, isiZulu) into
that code. GlotLID (cis-lmu/glotlid, a fastText model, ~0.8 GB, Apache-2.0) covers all 14 target
languages; it is downloaded from the Hugging Face Hub on first use.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

NAMES = {
    "amh": "Amharic", "hau": "Hausa", "ibo": "Igbo", "kin": "Kinyarwanda", "lin": "Lingala",
    "lug": "Luganda", "orm": "Oromo", "sna": "Shona", "sot": "Sesotho", "swa": "Swahili",
    "wol": "Wolof", "xho": "isiXhosa", "yor": "Yoruba", "zul": "isiZulu", "eng": "English",
    "fra": "French", "afr": "Afrikaans", "nso": "Sepedi", "tsn": "Setswana", "ssw": "siSwati",
    "nbl": "isiNdebele (South)", "nde": "isiNdebele (North)", "ven": "Tshivenda", "tso": "Xitsonga",
    "nya": "Chichewa", "som": "Somali", "tir": "Tigrinya", "ewe": "Ewe", "twi": "Twi", "aka": "Akan",
    "run": "Kirundi", "ara": "Arabic", "por": "Portuguese", "fuv": "Fulfulde", "bam": "Bambara",
    "luo": "Dholuo", "kik": "Gikuyu", "plt": "Malagasy", "lua": "Tshiluba", "kon": "Kikongo",
    "bem": "Bemba", "loz": "Lozi", "tum": "Tumbuka", "fon": "Fon", "mos": "Moore", "kam": "Kamba",
    "deu": "German", "spa": "Spanish", "und": "undetermined",
}

_ALIASES = {
    "amh": ["am", "amharic"], "hau": ["ha", "hausa"], "ibo": ["ig", "igbo"],
    "kin": ["rw", "kinyarwanda"], "lin": ["ln", "lingala"], "lug": ["lg", "luganda", "ganda"],
    "orm": ["om", "oromo", "gaz", "hae", "orc", "afaan oromoo"], "sna": ["sn", "shona", "chishona"],
    "sot": ["st", "sesotho", "sotho", "southern sotho"],
    "swa": ["sw", "swh", "swc", "swahili", "kiswahili", "swahili (individual language)"],
    "wol": ["wo", "wolof"], "xho": ["xh", "xhosa", "isixhosa"], "yor": ["yo", "yoruba"],
    "zul": ["zu", "zulu", "isizulu"], "eng": ["en", "english"], "fra": ["fr", "french", "francais", "français"],
    "afr": ["af", "afrikaans"], "nso": ["sepedi", "northern sotho", "pedi"], "tsn": ["tn", "setswana", "tswana"],
    "ssw": ["ss", "siswati", "swati"], "nbl": ["nr"], "nde": ["nd"], "ven": ["ve", "venda", "tshivenda"],
    "tso": ["ts", "tsonga", "xitsonga"], "nya": ["ny", "chichewa", "chewa", "nyanja"],
    "som": ["so", "somali"], "tir": ["ti", "tigrinya"], "ewe": ["ee"], "twi": ["tw"], "aka": ["ak", "akan"],
    "run": ["rn", "kirundi", "rundi"], "ara": ["ar", "arb", "arabic"], "por": ["pt", "portuguese"],
    "plt": ["mg", "mlg", "malagasy"], "kon": ["kg", "kikongo", "kongo"], "deu": ["de", "german"],
    "spa": ["es", "spanish"],
}
ALIASES = {a: code for code, names in _ALIASES.items() for a in [code, *names]}

# Languages close enough that language ID on short text often swaps them. A label/text disagreement
# inside one group is reported as "close relative", not as a wrong label.
_GROUPS = [{"zul", "xho", "nde", "nbl", "ssw"}, {"sot", "nso", "tsn", "loz"}, {"kin", "run"},
           {"lug", "xog", "nyn", "cgg", "ttj"}, {"twi", "aka", "fat"}]
CLOSE = {c: g - {c} for g in _GROUPS for c in g}


def normalise(value: str | None) -> str | None:
    """Canonical ISO 639-3 code for a code or language name; unknown values come back lower-cased."""
    if value is None:
        return None
    s = re.sub(r"\s+", " ", str(value).strip().lower())
    if not s:
        return None
    if s in ALIASES:
        return ALIASES[s]
    head = re.split(r"[_\-]", s, maxsplit=1)[0]          # zul_Latn, sw-KE
    if head in ALIASES:
        return ALIASES[head]
    no_paren = re.sub(r"\s*\(.*\)$", "", s)
    if no_paren in ALIASES:
        return ALIASES[no_paren]
    return head if re.fullmatch(r"[a-z]{2,3}", head) else s


def name(code: str) -> str:
    return NAMES.get(code, code)


def close(a: str, b: str) -> bool:
    return b in CLOSE.get(a, ())


# ---------------------------------------------------------------- text -> segments for language ID

MIN_LETTERS = 12
_NOISE = re.compile(r"https?://\S+|www\.\S+|[@#]\w+|\"\w+\"\s*:")
_STRUCT = re.compile(r"[\[\]{}\"<>|_*=~`^\\]+")
_LABELS = re.compile(r"\b(?:[BI]-)?[A-Z]{2,}(?:_[A-Z]+)*\b")


def segments(text: str, max_segments: int = 12, max_chars: int = 600) -> list[str]:
    """Lines of `text` worth running language ID on: noise removed, at least MIN_LETTERS letters."""
    structured = '"type"' in text or "', '" in text or '", "' in text
    text = _NOISE.sub(" ", text)
    out = []
    for line in re.split(r"[\r\n]+", text):
        if structured:
            line = _LABELS.sub(" ", line)
        line = re.sub(r"\s+", " ", _STRUCT.sub(" ", line))
        line = re.sub(r"(?:\s*,\s*)+", ", ", line).strip(" ,;:")
        if sum(ch.isalpha() for ch in line) >= MIN_LETTERS:
            out.append(line[:max_chars])
            if len(out) >= max_segments:
                break
    return out


def letters(s: str) -> int:
    return sum(ch.isalpha() for ch in s)


class GlotLID:
    """Thin wrapper over the GlotLID fastText model: `predict(texts)` -> [(code, prob), ...]."""

    repo = "cis-lmu/glotlid"

    def __init__(self, model_path: str | None = None):
        try:
            import fasttext
        except ImportError as e:
            raise RuntimeError("language ID needs fastText: pip install fasttext-numpy2 "
                               "(or run with --no-lid to trust the dataset's own labels)") from e
        if model_path is None:
            from huggingface_hub import hf_hub_download
            model_path = hf_hub_download(self.repo, "model.bin")
        fasttext.FastText.eprint = lambda *a, **k: None       # silence the load_model warning
        self.model = fasttext.load_model(model_path)

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        labels, probs = self.model.predict(texts, k=1)
        return [(normalise(lab[0].removeprefix("__label__")) or "und", float(p[0])) for lab, p in zip(labels, probs)]


def detect(rows: Iterable, lid, min_prob: float = 0.5, batch: int = 2000) -> None:
    """Fill row.det_prompt / row.det_answer: letters of text per detected language."""
    pending: list[tuple[Counter, str]] = []

    def flush():
        preds = lid.predict([s for _, s in pending])
        for (counter, seg), (code, p) in zip(pending, preds):
            counter["und" if p < min_prob else code] += letters(seg)
        pending.clear()

    for row in rows:
        for counter, text in ((row.det_prompt, row.prompt), (row.det_answer, row.answer)):
            for seg in segments(text):
                pending.append((counter, seg))
        if len(pending) >= batch:
            flush()
    flush()


def primary(det: Counter, exclude: Iterable[str] = ("und",)) -> str | None:
    """The language with most letters in `det`, ignoring `exclude`; None if nothing is left."""
    ex = set(exclude)
    best = [(w, c) for c, w in det.items() if c not in ex and w > 0]
    return max(best)[1] if best else None
