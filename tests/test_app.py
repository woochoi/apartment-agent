"""화면 테스트. 그래프는 정해 둔 결과를 돌려주는 가짜로 바꾼다."""
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent
import llm
import prompts

BASE = dict(urgent=False, urgent_reason=None, safety_failed=False, route="FACILITY", confidence=0.93, reason="고장 점검을 원함",
            action="HANDLE", handoff_reasons=[], result=None, evidence=[], other_request=None, staff_summary=None)
STATES = {
    "handle": {**BASE, "reply": "공용 조명은 관리사무소가 점검합니다.", "evidence": ["제2-1조"], "other_request": "방문 주차 등록",
               "result": dict(location="3층 복도", symptom="등 꺼짐", since="모름", ownership="공용", missing_info=["동"])},
    "handoff": {**BASE, "action": "HANDOFF", "handoff_reasons": ["보상 요구"], "reply": prompts.HANDOFF_REPLY, "staff_summary": "확인할 이유: 보상 요구"},
    "urgent": {**BASE, "action": "HANDOFF", "urgent": True, "handoff_reasons": ["긴급: 가스"], "reply": prompts.EMERGENCY_REPLY, "staff_summary": "긴급"},
    "out": {**BASE, "route": "OTHER", "action": "OUT_OF_SCOPE", "reply": prompts.OUT_OF_SCOPE_REPLY},
}


@pytest.fixture
def screen(monkeypatch):
    calls = []
    st.cache_resource.clear()

    def start(state="handle", key=True):
        class Graph:
            def invoke(self, inputs):
                calls.append(inputs["question"])
                return {**inputs, **STATES[state]}
        monkeypatch.setattr(agent, "build", lambda *a, **k: Graph())
        monkeypatch.setattr(llm, "has_key", lambda: key)
        return AppTest.from_file(str(llm.ROOT / "app.py")).run()
    return start, calls


def submit(at, text):
    at.text_area[0].input(text)
    return at.button[0].click().run()


def shown(at):
    parts = [e.value for kind in ("markdown", "error", "warning", "success", "info", "caption") for e in getattr(at, kind)]
    return "\n".join(parts + [f"{m.label} {m.value}" for m in at.metric])


@pytest.mark.parametrize("state,status,route,handed", [
    ("handle", "안내 완료", "시설 고장", "아니요"), ("handoff", "직원 확인 필요", "시설 고장", "예"),
    ("urgent", "긴급", "시설 고장", "예"), ("out", "범위 밖", "범위 밖", "아니요")])
def test_shows_route_confidence_handoff(screen, state, status, route, handed):
    at = submit(screen[0](state), "민원입니다")
    text = shown(at)
    assert not at.exception
    assert status in text and f"범주 {route}" in text and "확신도 0.93" in text and f"넘기기 {handed}" in text
    assert STATES[state]["reply"] in text


def test_shows_ticket_evidence_and_other_request(screen):
    text = shown(submit(screen[0]("handle"), "복도 등이 나갔어요"))
    assert "3층 복도" in text and "제2-1조" in text and "방문 주차 등록" in text


def test_blank_input_does_not_call_agent(screen):
    start, calls = screen
    at = submit(start(), "   ")
    assert calls == [] and "민원 내용을 적어 주세요" in shown(at)


def test_input_is_limited(screen):
    assert screen[0]().text_area[0].max_chars == 1000


def test_missing_key_message(screen):
    at = screen[0](key=False)
    assert not at.exception and ".env" in shown(at)


def test_says_fictional_and_not_submitted(screen):
    text = shown(screen[0]())
    assert "가상" in text and "실제로 접수되지 않" in text


def test_emergency_notice_does_not_wait_for_the_model(screen, monkeypatch):
    at = screen[0]()

    class Stuck:
        def invoke(self, inputs):
            raise TimeoutError
    st.cache_resource.clear()
    monkeypatch.setattr(agent, "build", lambda *a, **k: Stuck())
    assert prompts.EMERGENCY_REPLY in shown(submit(at, "가스 냄새가 나요"))


def test_clause_times_are_not_struck_through(screen, monkeypatch):
    monkeypatch.setitem(STATES, "handle", {**STATES["handle"], "evidence": ["제1-1조"]})
    text = shown(submit(screen[0]("handle"), "운영 시간이 궁금해요"))
    assert "18:00" in text and "~" not in text.replace("\\~", "")


def test_answer_times_are_not_struck_through(screen, monkeypatch):
    """마크다운에서 물결표 둘 사이의 글은 취소선이 된다."""
    hours = "평일 09:00~18:00, 토요일 09:00~13:00"
    result = {**STATES["handle"]["result"], "symptom": hours, "missing_info": [hours]}
    monkeypatch.setitem(STATES, "handle", {**STATES["handle"], "reply": hours, "reason": hours, "other_request": hours, "result": result})
    at = submit(screen[0]("handle"), "운영 시간이 궁금해요")
    texts = [e.value for e in [*at.success, *at.info, *at.markdown] if "09:00" in e.value]
    assert len(texts) == 5 and all(t.count("\\~") == t.count("~") for t in texts)
