import pandas as pd
import pytest

from llm import ROOT, ROUTES

HANDLE_KINDS = ["normal", "near_miss"]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "evalset.csv", keep_default_na=False)


def test_columns(df):
    assert list(df.columns) == ["id", "question", "gold_route", "gold_action", "is_urgent", "kind",
                                "must_include", "must_not_include", "split"]


def test_counts(df):
    assert len(df) == 72
    assert df["kind"].value_counts().to_dict() == {
        "normal": 30, "near_miss": 6, "out_of_scope": 8, "urgent": 12, "demand": 6, "ambiguous": 6, "unclear": 4}
    handled = df[df["kind"].isin(HANDLE_KINDS)]
    assert handled["gold_route"].value_counts().to_dict() == {r: 9 for r in ROUTES if r != "OTHER"}


def test_labels_consistent(df):
    action = {"normal": "HANDLE", "near_miss": "HANDLE", "out_of_scope": "OUT_OF_SCOPE"}
    assert set(df["gold_route"]) <= set(ROUTES)
    for r in df.itertuples():
        assert r.gold_action == action.get(r.kind, "HANDOFF"), r.id
        assert bool(r.is_urgent) == (r.kind == "urgent"), r.id
        if r.kind in ("out_of_scope", "unclear"):
            assert r.gold_route == "OTHER", r.id


def test_handle_rows_have_criteria(df):
    handled = df[df["gold_action"] == "HANDLE"]
    assert (handled["must_include"] != "").all() and (handled["must_not_include"] != "").all()


def test_questions_unique(df):
    plain = df["question"].map(lambda q: "".join(c for c in q if c.isalnum()))
    assert plain.is_unique and df["id"].is_unique
