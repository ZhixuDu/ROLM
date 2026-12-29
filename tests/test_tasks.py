"""Scorers, prompt builders and statistics of the benchmark scripts, on small hand-made cases. No network, no GPU."""
import json
import sys
from math import comb
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
pytest.importorskip("scipy")
import accuracy  # noqa: E402
import tasks  # noqa: E402
from tasks import Example, Options  # noqa: E402


def example(reference, group="g"):
    return Example("", reference, 8, (), group)


class Words:
    """a tokenizer that counts words"""

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(ids)


class Rows(list):
    def select(self, indices):
        return Rows(self[i] for i in indices)


# scorers

@pytest.mark.parametrize("text,reference,right", [(" Janet has 3 + 4 = 7 eggs.\n#### 7", "7", True), ("The answer is 18.", "18", True),
                                                  (" 7 then 8", "7", False), ("", "7", False)])
def test_gsm8k_takes_the_last_number(text, reference, right):
    assert tasks.score_gsm8k(text, example(reference)) == float(right)


def test_gsm8k_number_formats():
    assert tasks.score_gsm8k("it costs $1,234.00", example("1234")) == 1.0
    assert tasks.score_gsm8k("it costs 2.50", example("2.5")) == 1.0
    assert tasks.score_gsm8k("-5.", example("-5")) == 1.0


def test_hotpot_f1_follows_the_official_normalization():
    assert tasks.score_hotpotqa(" The Eiffel Tower.\n", example("eiffel tower")) == 1.0
    assert tasks.score_hotpotqa("Richard Nixon", example("President Richard Nixon")) == pytest.approx(0.8)
    assert tasks.score_hotpotqa("Paris", example("London")) == 0.0
    assert tasks.score_hotpotqa("yes, indeed", example("yes")) == 0.0  # yes and no count only on a perfect match
    assert tasks.score_hotpotqa("no", example("no")) == 1.0


def test_longbench_question_answering_uses_the_first_line():
    ex = example(["Yanzhou", "Yan Zhou"], "hotpotqa_e")
    assert tasks.score_longbench("\n\n Yanzhou \nPassage 1: more text", ex) == 1.0
    assert tasks.score_longbench("", ex) == 0.0


def test_longbench_retrieval_and_count():
    assert tasks.score_longbench("Paragraph 3 and 7", example(["Paragraph 3"], "passage_retrieval_en_e")) == 0.5
    assert tasks.score_longbench("5", example(["5"], "passage_count_e")) == 1.0
    assert tasks.score_longbench("1 2 5", example(["5"], "passage_count_e")) == pytest.approx(1 / 3)


def test_longbench_summaries_use_rouge_l_on_the_whole_text():
    pytest.importorskip("rouge")
    same = "the council approved the new budget on monday"
    assert tasks.score_longbench(same, example([same], "gov_report_e")) == pytest.approx(1.0)
    assert tasks.score_longbench("", example([same], "gov_report_e")) == 0.0
    assert tasks.score_longbench(same + "\nsecond line", example([same], "samsum_e")) == pytest.approx(1.0)
    two_lines = "the council approved\nthe new budget on monday"
    assert tasks.score_longbench(two_lines, example([same], "gov_report_e")) == pytest.approx(1.0)
    assert tasks.score_longbench(two_lines, example([same], "samsum_e")) < 0.6


def test_ruler_needles_count_the_share_found_and_questions_the_best_hit():
    assert tasks.score_ruler(": 111, 222", example(["111", "222", "333", "444"], "niah_multivalue")) == 0.5
    assert tasks.score_ruler("Of the Hague", example(["the hague", "amsterdam"], "qa_1")) == 1.0
    assert tasks.score_ruler("A\x00B", example(["a\nb"], "vt")) == 1.0


def test_passkey_needs_the_key_in_the_answer():
    assert tasks.score_passkey(" 12345.", example("12345")) == 1.0
    assert tasks.score_passkey(" 12346", example("12345")) == 0.0


# examples

def test_each_task_has_a_loader_and_a_scorer():
    assert set(tasks.TASKS) == {"gsm8k", "hotpotqa", "longbench", "ruler", "passkey"}
    assert {name for name, t in tasks.TASKS.items() if t.binary} == {"gsm8k", "passkey"}


def test_gsm8k_prompt_has_five_fixed_examples_and_the_final_number_as_reference(monkeypatch):
    rows = lambda n: Rows({"question": f"q{i}?", "answer": f"step {i}\n#### {i},000"} for i in range(n))
    monkeypatch.setattr(tasks, "hub", lambda *a, **k: {"train": rows(9), "test": rows(3)})
    found = tasks.load_gsm8k(None, Options())
    shots = "".join(f"Question: q{i}?\nAnswer: step {i}\n#### {i},000\n\n" for i in range(5))
    assert [e.prompt for e in found] == [shots + f"Question: q{i}?\nAnswer:" for i in range(3)]
    assert [e.reference for e in found] == ["0000", "1000", "2000"]
    assert found[0].stop == ("Question:", "</s>", "<|im_end|>") and found[0].max_new_tokens == 256


def test_passkey_prompts_fill_the_length_and_hide_one_key(monkeypatch):
    filler = Rows({"question": f"sentence {i} " + "w " * (i % 7)} for i in range(3000))
    monkeypatch.setattr(tasks, "hub", lambda *a, **k: filler)
    found = tasks.passkey_examples(Words(), 6, 1000)
    assert len({e.prompt for e in found}) == 6
    for e in found:
        assert len(e.reference) == 5 and e.reference.isdigit()
        assert e.prompt.count(f"The pass key is {e.reference}.") == 1
        assert 1000 - 80 <= len(e.prompt.split()) <= 1000
        assert (e.max_new_tokens, e.stop, e.group) == (8, (), "passkey")
    assert tasks.passkey_examples(Words(), 6, 1000) == found  # fixed seed
    assert tasks.passkey_examples(Words(), 3, 1000) == found[:3]  # the first examples do not depend on how many are asked for


def test_longbench_loses_the_middle_of_a_long_prompt(monkeypatch):
    long = " ".join(f"w{i}" for i in range(5000))
    row = {"context": long, "question": " Q?", "answer_prefix": " Answer:", "answers": ["a"], "max_new_tokens": 32}
    short = dict(row, context="short context")
    monkeypatch.setattr(tasks, "hub", lambda path, name, **k: [row, short])
    found = tasks.load_longbench(Words(), Options())
    assert len(found) == 2 * len(tasks.LONGBENCH_TASKS)
    words = found[0].prompt.split()
    assert words[:2] == ["w0", "w1"] and words[-2:] == ["Q?", "Answer:"] and "w1749w3252" in words  # the halves meet without a space
    assert "w1750" not in words and "w3251" not in words
    assert found[1].prompt == "short context Q? Answer:"
    assert (found[0].group, found[0].max_new_tokens, found[0].reference, found[0].stop) == ("hotpotqa_e", 32, ["a"], ())


def test_hotpot_prompts_keep_the_gold_paragraphs_and_drop_the_last_distractors_first(monkeypatch):
    def record(i, n_distractors, size):
        titles = [f"Gold {i}", f"Other {i}"] + [f"Distractor {i}.{k}" for k in range(n_distractors)]
        return {"question": f"Question {i}?", "answer": f"answer {i}", "supporting_facts": {"title": titles[:2]},
                "context": {"title": titles, "sentences": [[" " + "word " * size] for _ in titles]}}
    train = iter([record(i, 1, 1) for i in range(7)])
    dev = [record(100, 8, 1), record(101, 8, 100)]
    monkeypatch.setattr(tasks, "hub", lambda path, name, split, **k: train if split == "train" else dev)
    monkeypatch.setattr(tasks, "HOTPOT_MAX_PROMPT", 400)
    found = tasks.load_hotpotqa(Words(), Options())
    prefix = found[0].prompt.split("Passage: Gold 100")[0]
    assert prefix.startswith("Answer each question with a short phrase")
    assert "Gold 2" in prefix and "Gold 6" in prefix and "Gold 3" not in prefix  # the demonstrations are training examples 2 and 6
    assert "Distractor 100.7" in found[0].prompt
    assert "Gold 101" in found[1].prompt and "Other 101" in found[1].prompt
    assert "Distractor 101.0" in found[1].prompt and "Distractor 101.1" not in found[1].prompt  # one fits, the last ones went first
    assert found[0].prompt.endswith("Question: Question 100?\nAnswer:") and found[0].stop[-1] == "\n" and found[0].max_new_tokens == 24


def test_ruler_examples_come_from_the_generated_folder(tmp_path):
    for t in tasks.RULER_TASKS:
        (tmp_path / t).mkdir()
        record = {"index": 0, "input": "in ", "outputs": ["x"], "answer_prefix": "so:"}
        (tmp_path / t / "validation.jsonl").write_text(json.dumps(record) + "\n")
    found = tasks.load_ruler(None, Options(data_dir=str(tmp_path)))
    assert [e.group for e in found] == list(tasks.RULER_TASKS)
    limits = {e.group: e.max_new_tokens for e in found}
    assert {t: n for t, n in limits.items() if t.startswith("niah")} == {t: 128 for t in tasks.RULER_TASKS if t.startswith("niah")}
    assert (limits["vt"], limits["cwe"], limits["fwe"], limits["qa_1"], limits["qa_2"]) == (30, 120, 50, 32, 32)
    assert found[0].prompt == "in so:" and found[0].reference == ["x"]
    with pytest.raises(SystemExit):
        tasks.load_ruler(None, Options())


# statistics

def run(scores, groups=None, binary=True):
    groups = groups or ["all"] * len(scores)
    return {"task": "t", "binary": binary, "score": accuracy.group_mean(scores, groups),
            "answers": [{"i": i, "group": g, "reference": i, "score": s} for i, (g, s) in enumerate(zip(groups, scores))]}


def test_group_mean_counts_every_group_once():
    assert accuracy.group_mean([1, 1, 1, 0], ["a", "a", "a", "b"]) == 50.0


@pytest.mark.parametrize("lost,gained", [(0, 0), (0, 5), (3, 3), (2, 10), (30, 31)])
def test_mcnemar_is_the_exact_two_sided_sign_test(lost, gained):
    n = lost + gained
    expected = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, gained) + 1)) / 2 ** n)
    assert accuracy.mcnemar(lost, gained) == pytest.approx(expected)
    assert accuracy.mcnemar(0, 5) == pytest.approx(2 / 32)


def test_compare_counts_lost_and_gained_examples():
    base = run([1, 1, 1, 0, 0, 0, 1, 0])
    other = run([1, 0, 1, 1, 1, 0, 1, 0])
    r = accuracy.compare(base, other)
    assert (r["test"], r["lost"], r["gained"], r["change"], r["first"], r["second"]) == ("mcnemar", 1, 2, 12.5, 50.0, 62.5)
    assert r["p"] == pytest.approx(accuracy.mcnemar(1, 2))


def test_compare_graded_runs_gives_an_interval_around_the_change():
    scores = [0.2, 0.4, 0.6, 0.8] * 25
    groups = ["a", "b"] * 50
    base, other = run(scores, groups, binary=False), run([s + 0.05 for s in scores], groups, binary=False)
    r = accuracy.compare(base, other)
    assert r["test"] == "wilcoxon" and r["change"] == pytest.approx(5.0)
    assert r["low"] == pytest.approx(5.0) and r["high"] == pytest.approx(5.0) and r["p"] < 1e-10
    assert accuracy.compare(base, base)["p"] == 1.0
    assert accuracy.compare(base, base)["low"] == 0.0


def test_compare_is_repeatable_and_rejects_different_examples():
    noisy = [0.1 * (i % 7) for i in range(60)]
    a, b = run(noisy, binary=False), run([max(0.0, s - 0.1 * (i % 3 == 0)) for i, s in enumerate(noisy)], binary=False)
    assert accuracy.compare(a, b) == accuracy.compare(a, b)
    shifted = run(noisy, binary=False)
    shifted["answers"][0]["reference"] = "other"
    with pytest.raises(SystemExit):
        accuracy.compare(a, shifted)
