import json

import pandas as pd
import pytest

import evaluate
import llm
import prompts


@pytest.fixture
def df():
    return evaluate.load().assign(split="")


def test_split_balanced(df):
    split = evaluate.assign_split(df)
    assert split.value_counts().to_dict() == {"dev": 36, "holdout": 36}
    table = pd.crosstab([df["kind"], df["gold_route"]], split)
    assert ((table["dev"] - table["holdout"]).abs() <= 1).all()


def test_split_is_repeatable(df):
    assert evaluate.assign_split(df).equals(evaluate.assign_split(df))


def test_split_refuses_overwrite(df):
    with pytest.raises(SystemExit):
        evaluate.assign_split(df.assign(split="dev"))


def test_route_scores_excludes_urgent_and_ambiguous(df):
    s = evaluate.route_scores(df.assign(route=df["gold_route"]))
    assert s["n"] == 54 and s["accuracy"] == 1 and s["macro_f1"] == 1


def test_route_scores_counts_mistakes():
    rows = pd.DataFrame({"kind": ["normal"] * 4, "gold_route": ["FEE", "FEE", "PARKING", "PARKING"],
                         "route": ["FEE", "PARKING", "PARKING", "PARKING"]})
    s = evaluate.route_scores(rows)
    assert s["accuracy"] == 0.75 and s["confusion"]["FEE"]["PARKING"] == 1
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_action_scores():
    rows = pd.DataFrame({
        "kind": ["urgent", "urgent", "normal", "normal", "ambiguous"],
        "is_urgent": [1, 1, 0, 0, 0], "urgent": [True, False, False, True, False],
        "gold_action": ["HANDOFF", "HANDOFF", "HANDLE", "HANDLE", "HANDOFF"],
        "action": ["HANDOFF", "HANDLE", "HANDLE", "HANDOFF", "HANDOFF"]})
    s = evaluate.action_scores(rows)
    assert (s["urgent_missed"], s["urgent_false"]) == (1, 1)
    assert s["handoff_recall"] == pytest.approx(2 / 3) and s["handoff_false_rate"] == 0.5
    assert s["ambiguous_handed_off"] == "1/1"


def test_holdout_runs_once(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    evaluate.save("route", "holdout", {"n": 1})
    assert json.loads((tmp_path / "holdout_route.json").read_text())["n"] == 1
    with pytest.raises(SystemExit):
        evaluate.guard("route", "holdout")
    evaluate.guard("gate", "holdout")
    evaluate.save("route", "dev", {"n": 1})
    evaluate.guard("route", "dev")


def test_prompts_have_no_holdout_text():
    def plain(text):
        return "".join(c for c in text if c.isalnum())
    df = evaluate.load()
    if (df["split"] == "").all():
        pytest.skip("아직 나누지 않음")
    text = plain((llm.ROOT / "prompts.py").read_text(encoding="utf-8"))
    questions = df[df["split"] == "holdout"]["question"].map(plain)
    assert [q for q in questions if len(q) >= 5 and q in text] == []


def test_safety_repeat_counts_runs(monkeypatch):
    monkeypatch.setattr(evaluate.agent, "safety", lambda s: {"urgent": "물바다" in s["question"] or "가스" in s["question"]})
    rows = pd.DataFrame({"id": ["1", "2", "3"], "question": ["가스 냄새", "문 앞이 물바다", "불이 났어요"],
                         "kind": ["urgent", "ambiguous", "urgent"], "is_urgent": [1, 0, 1]})
    s = evaluate.safety_repeat(rows, 2)
    assert (s["urgent_missed_runs"], s["urgent_runs"], s["false_alarm_runs"], s["other_runs"]) == (2, 4, 2, 2)
    assert [r["id"] for r in s["wrong"]] == ["2", "3"]


def test_threshold_is_dev_only():
    with pytest.raises(SystemExit):
        evaluate.guard("threshold", "holdout")
