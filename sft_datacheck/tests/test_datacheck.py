"""sft_datacheck tests. No model download: language ID is a keyword stub.

  pytest sft_datacheck/tests
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from sft_datacheck import __main__ as cli
from sft_datacheck import checks as C
from sft_datacheck import langs as L
from sft_datacheck import tasks as T
from sft_datacheck.load import DataError, load_rows, split_text, to_row

# words that mark a language for the stub language ID
MARKERS = {"ngiyabonga": "zul", "enkosi": "xho", "habari": "swa", "sannu": "hau", "bawo": "yor",
           "kedu": "ibo", "murakoze": "kin", "ndatenda": "sna"}


class StubLID:
    def predict(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            code = next((c for w, c in MARKERS.items() if w in low), "eng")
            out.append((code, 0.99))
        return out


def load_rows_from_records(records, **kw):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return load_rows([f.name], **kw)


def chat(user, answer, **meta):
    return {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}], **meta}


TARGET = cli.load_target("full-coverage-14")


# ---------------------------------------------------------------- loading

@pytest.mark.parametrize("rec,expected", [
    (chat("hi", "there"), ("hi", "there")),
    ({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]}, ("q", "a")),
    ({"instruction": "Translate", "input": "x", "output": "y"}, ("Translate\nx", "y")),
    ({"prompt": "p", "completion": "c"}, ("p", "c")),
    ({"inputs": "i", "targets": "t"}, ("i", "t")),
    ({"user": "u", "answer": "a"}, ("u", "a")),
    ({"text": "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\na<|im_end|>"}, ("q", "a")),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]},
                   {"role": "assistant", "content": "a"}]}, ("q", "a")),
])
def test_shapes(rec, expected):
    p, a = split_text(rec)
    assert (p.strip(), a.strip()) == expected


def test_unknown_shape_is_none_and_metadata_read():
    assert split_text({"input_ids": [1, 2, 3]}) is None
    row = to_row(0, chat("q", "a", lang="swh", task="ner", source="MasakhaNER2.0", direction="eng-swh"))
    assert (row.lang_label, row.task_labels, row.source, row.direction_label) == ("swh", ["ner"], "MasakhaNER2.0", "eng-swh")


def test_token_only_data_is_refused(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps({"input_ids": [1, 2]}) for _ in range(3)))
    with pytest.raises(DataError, match="decoded"):
        load_rows([str(f)])


def test_sample_is_seeded_and_sized(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps({"prompt": f"p{i}", "completion": "c"}) for i in range(100)))
    a, meta = load_rows([str(f)], sample=10, seed=1)
    b, _ = load_rows([str(f)], sample=10, seed=1)
    assert len(a) == 10 and [r.idx for r in a] == [r.idx for r in b] and meta["sampled"]


# ---------------------------------------------------------------- languages

@pytest.mark.parametrize("value,code", [("sw", "swa"), ("swh", "swa"), ("Swahili", "swa"), ("zul_Latn", "zul"),
                                        ("isiZulu", "zul"), ("gaz", "orm"), ("Swahili (individual language)", "swa"),
                                        ("sw-KE", "swa"), ("xyz", "xyz"), ("", None)])
def test_normalise(value, code):
    assert L.normalise(value) == code


def test_segments_drop_noise_and_entity_labels():
    segs = L.segments('[{"type":"PER","text":"Mike Pompeo"},{"type":"LOC","text":"Marekani"}]\nhi\nhttps://x.y/z')
    assert segs == ["Mike Pompeo, Marekani"]


# ---------------------------------------------------------------- tasks

@pytest.mark.parametrize("prompt,answer,cat", [
    ("Translate the following English text to isiZulu:\n\nGood morning", "Sawubona", "translation"),
    ("Text in Tswana: Dumela\nTranslation of the previous text to Igbo:", "Ndewo", "translation"),
    ("Premise: A man eats.\nHypothesis: Someone eats.\nentailment, neutral or contradiction?", "entailment", "nli"),
    ("Which is a mammal?\nA. shark\nB. whale\nC. trout\nD. eel", "B", "knowledge"),
    ("John has 3 apples and buys 4 more. How many apples does he have?", "3 + 4 = 7. The answer is 7", "maths"),
    ("Extract the named entities from this text:\n\nMike lives in Accra", '[{"type":"PER","text":"Mike"}]', "extraction"),
    ("Classify this text as hate, abusive, or normal:\n\nhello", "Normal", "classification"),
    ("Who was the first president of Kenya?", "Jomo Kenyatta was the first president.", "knowledge"),
    ("Write a poem about rain", "Rain falls softly on the roof of my house", "other"),
    ("Summarize this article: " + "word " * 50, "short summary here", "other"),
    ("Tanzania 0-1 Uganda: the team lost 100-200 times", "They lost 2019/20 again", "other"),
])
def test_from_text(prompt, answer, cat):
    assert T.from_text(prompt, answer)[0] == cat


@pytest.mark.parametrize("label,cat", [("ner", "extraction"), ("Named Entity Recognition (converted)", "extraction"),
                                       ("Sentiment Analysis", "classification"), ("Multitask", "vague"),
                                       ("instruction", "vague"), ("qa", "qa"), ("afrisenti_sentiment", "classification"),
                                       ("zzz", None)])
def test_map_label(label, cat):
    assert T.map_label(label) == cat


def test_vague_label_falls_back_to_text_and_qa_is_split():
    row = to_row(0, chat("Text in Swahili: habari\nTranslation of the previous text to Zulu:", "ngiyabonga sana",
                         task="instruction"))
    assert T.place(row)[:3] == ("translation", "", "text")
    ctx = to_row(1, chat("Context: " + "story " * 90 + "\nQuestion: who?", "Amina", task="qa"))
    assert T.place(ctx)[0] == "reading"
    q = to_row(2, chat("Mji mkuu wa Kenya ni upi?", "Nairobi", task="qa"))
    assert T.place(q)[:2] == ("knowledge", "open")


@pytest.mark.parametrize("value,pair", [("eng-swh", ("eng", "swa")), ("eng_Latn-zul_Latn", ("eng", "zul")),
                                        ("yo->en", ("yor", "eng")), ("en2sw", ("eng", "swa")), ("", None)])
def test_parse_direction(value, pair):
    assert T.parse_direction(value) == pair


def test_detect_direction():
    assert T.detect_direction(Counter(eng=40), Counter(zul=30)) == ("eng", "zul")
    assert T.detect_direction(Counter(eng=20, swa=40), Counter(eng=30)) == ("swa", "eng")
    assert T.detect_direction(Counter(eng=30, tsn=30), Counter(ibo=30)) == ("tsn", "ibo")
    assert T.direction_kind("tsn", "ibo") == "X>Y"


def test_answer_labels_and_final_number():
    assert T.answer_labels('[{"type":"PER","text":"a"},{"type":"LOC","text":"b"}]') == {"PER", "LOC"}
    assert T.answer_labels("TIME: 6pm $$ DATE: today") == {"TIME", "DATE"}
    assert T.ends_in_number("so she has 12 apples. The answer is 12.") and not T.ends_in_number("twelve")


# ---------------------------------------------------------------- end to end

def dataset():
    recs = []
    for i in range(600):     # zul: translation both ways, classification
        recs.append(chat("Translate the following English text to isiZulu:\n\nThank you very much my friend",
                         f"Ngiyabonga kakhulu mngane wami {i}", lang="zul", task="translation", direction="eng-zul"))
    for i in range(150):
        recs.append(chat(f"Translate to English:\n\nngiyabonga kakhulu {i} mngane", "Thank you very much friend",
                         lang="zul", task="translation"))
    for i in range(600):
        recs.append(chat(f"Classify the sentiment of this tweet:\n\nngiyabonga kakhulu {i}", "positive",
                         lang="zul", task="sentiment"))
    for i in range(700):     # swa, but 100 of them are really English
        text = "the weather is nice today and tomorrow" if i < 100 else "habari za asubuhi rafiki yangu mpendwa"
        recs.append(chat(f"Extract the named entities:\n\n{text}", '[{"type":"PER","text":"Amina"}]',
                         lang="swa", task="ner"))
    for i in range(60):      # labelled xho, text is isiZulu-ish close relative / labelled hau, text Yoruba
        recs.append(chat("Bhala okuthile: enkosi kakhulu mhlobo wam", "ngiyabonga kakhulu mngane", lang="zul",
                         task="chat"))
        recs.append(chat("Rubuta: bawo ni o se wa ore mi ololufe", "bawo ni ore mi ololufe owon", lang="hau",
                         task="chat"))
    return recs


def run(recs, use_lid=True, target=TARGET):
    rows, _ = load_rows_from_records(recs)
    if use_lid:
        L.detect(rows, StubLID())
    findings, extra = C.run_checks(rows, target, use_lid)
    return {f.key: f for f in findings}, extra


def test_end_to_end_findings():
    f, extra = run(dataset())
    lang = f["languages"]
    assert lang.status == C.FAIL and "2 of 14" in lang.headline
    assert "amh" in lang.data["missing"] and "zul" not in lang.data["missing"]
    assert f["tasks"].status == C.FAIL and "nli" in f["tasks"].data["missing"]
    tr = f["translation"]
    assert tr.data["directions"]["en>X"] == 600 and tr.data["directions"]["X>en"] == 150
    assert tr.status == C.OK                       # 150 / 750 = 20%: exactly at the threshold
    lab = f["labels"]
    assert lab.data["english"] == 100              # the English swa rows
    assert lab.data["wrong"] == 60                 # hau rows that read as Yoruba
    assert lab.status == C.WARN
    fit = f["fit"]
    assert fit.status == C.WARN and "information extraction" in fit.headline
    assert f["contamination"].status == C.SKIP
    assert C.overall(list(f.values())) == C.FAIL


def test_target_met_gives_ok():
    target = {**TARGET, "languages": ["zul"],
              "tasks": {"translation": TARGET["tasks"]["translation"]},
              "thresholds": {**TARGET["thresholds"], "language_min_rows": 10, "task_min_rows": 10}}
    recs = [chat("Translate the following English text to isiZulu:\n\nThank you very much",
                 f"Ngiyabonga kakhulu {i}", lang="zul", task="translation") for i in range(80)]
    recs += [chat(f"Translate to English:\n\nngiyabonga kakhulu {i} mngane", "Thank you very much",
                  lang="zul", task="translation") for i in range(20)]
    f, _ = run(recs, target=target)
    assert [f[k].status for k in ("languages", "tasks", "grid", "translation", "labels")] == [C.OK] * 5


def test_no_lid_trusts_labels():
    f, _ = run(dataset(), use_lid=False)
    assert f["labels"].status == C.SKIP
    assert f["languages"].data["rows"]["zul"] == 1410


def test_cli_writes_reports(tmp_path, monkeypatch):
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in dataset()), encoding="utf-8")
    monkeypatch.setattr(L, "GlotLID", lambda path=None: StubLID())
    code = cli.main([str(data), "--out", str(tmp_path / "out")])
    assert code == 1
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["overall"] == "FAIL" and len(rep["findings"]) == 7
    md = (tmp_path / "out" / "report.md").read_text()
    assert "## Languages: FAIL" in md and "| zul |" in md
    rows = [json.loads(x) for x in (tmp_path / "out" / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == len(dataset()) and {"lang", "cat", "mismatch"} <= set(rows[0])


def test_contamination_finding():
    th = TARGET["thresholds"]
    rep = {"results": {"flores200_en2x": {"zul": {"n": 1012, "flagged": 1008, "pct": 99.6}},
                       "afrimmlu": {"zul": {"n": 500, "flagged": 1, "pct": 0.2}}}}
    f = C.contamination_finding(rep, th, ["zul"])
    assert f.status == C.FAIL and "flores200_en2x zul" in f.details[0]
    assert C.contamination_finding({"error": "boom"}, th, ["zul"]).status == C.SKIP
    clean = {"results": {"afrimmlu": {"zul": {"n": 500, "flagged": 0, "pct": 0.0}}}}
    assert C.contamination_finding(clean, th, ["zul"]).status == C.OK
