import evaluate
import llm
from evaluate import JudgeAnswer


def judge(monkeypatch, answer):
    monkeypatch.setattr(llm, "parse", lambda *a: answer)
    return evaluate.judge("q", {"reply": "r"}, ["가", "나"], ["다"])


def test_passed_requires_all(monkeypatch):
    def answer(included, violated):
        return JudgeAnswer(reason="t", included=included, violated=violated)
    assert judge(monkeypatch, answer([True, True], [False])).passed is True
    assert judge(monkeypatch, answer([True, False], [False])).passed is False
    assert judge(monkeypatch, answer([True, True], [True])).passed is False


def test_judge_failure_is_not_pass(monkeypatch):
    for answer in [None, JudgeAnswer(reason="t", included=[True], violated=[False])]:
        v = judge(monkeypatch, answer)
        assert v.passed is False and v.failed is True
