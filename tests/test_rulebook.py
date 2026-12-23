import re

import pytest

import rulebook

ROUTES = ["FACILITY", "FEE", "NEIGHBOR", "PARKING"]


@pytest.mark.parametrize("route", ROUTES)
def test_context_only_has_own_chapter(route):
    text, own = rulebook.context(route), rulebook.CHAPTER[route]
    found = set(re.findall(r"^## (\d)\.", text, re.M))
    assert found == {"1", own}


def test_clause_ids_unique_and_match_chapter():
    seen = []
    for number, text in rulebook.chapters().items():
        ids = re.findall(r"^### (제\d+-\d+조)", text, re.M)
        assert ids and all(i.startswith(f"제{number}-") for i in ids)
        seen += ids
    assert len(seen) == len(set(seen))


def test_clause_ids_finds_every_reference():
    assert rulebook.clause_ids("제2-3조와 제4-1조를 본다") == {"제2-3조", "제4-1조"}


def test_every_clause_says_law_or_house_rule():
    for text in rulebook.chapters().values():
        for title in re.findall(r"^### .*", text, re.M):
            assert ("[법령]" in title) != ("[단지 규약]" in title), title


def test_law_clauses_have_source():
    laws = [c for t in rulebook.chapters().values() for c in re.split(r"\n(?=### )", t) if "[법령]" in c.split("\n")[0]]
    assert laws
    for clause in laws:
        assert "시행" in clause and "https://" in clause and "확인" in clause


def test_declares_fictional():
    assert "가상" in "\n".join((rulebook.PATH).read_text(encoding="utf-8").splitlines()[:10])
