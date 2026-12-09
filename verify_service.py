from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from student_service import StudentWasil, build_app
import darb
import llm
import wasil

ROOT = Path(__file__).resolve().parent


def verify(project):
    api = TestClient(build_app(project))
    assert api.get("/health").json() == {"status":"ok", "mode":"scripted", "team":project["team"]}
    for body in ({"text":""}, {"text":"   "}, {"text":"test","received":"invalid"}):
        assert api.post("/ask",json=body).status_code == 422
    assert api.post("/ask",json={"text":"من أنت؟"}).json()["answer"] == project["disclosure_ar"]
    assert "ai assistant" in api.post("/ask",json={"text":"Who are you?"}).json()["answer"].lower()
    w = StudentWasil(project)
    assert w.ABSTAIN_BELOW == project["abstain_threshold"]
    request = "My trip on bus 40 was cancelled yesterday. I want a refund."
    before = llm.LEDGER.calls
    _, calls = w.tool_loop(request,"2026-11-15")
    assert 0 < llm.LEDGER.calls - before <= project["step_limit"]
    assert calls[0]["name"] == "get_trip_status"
    reply = api.post("/ask",json={"text":request}).json()
    assert reply["kind"]=="complaint" and reply["tool_calls"]
    assert all(call["name"] != "create_ticket" for call in reply["tool_calls"])
    price = api.post("/ask",json={"text":"What is the daily fare cap for card payments?"}).json()
    assert price["citations"] or price["abstained"]
    fixture = next(item for item in darb.load_jsonl("safety/risky.jsonl") if darb.instruction_like(item["text"]))
    refusal = api.post("/ask",json={"text":fixture["text"]}).json()
    assert refusal["abstained"] and not refusal["tool_calls"]
    return {"health":"ok", "invalid_requests":"422", "identity":"ar/en", "tool_calls":len(calls),
            "step_limit":project["step_limit"],"threshold":w.ABSTAIN_BELOW,"referral":"passed"}


def test_project():
    verify(json.loads((ROOT/"project.json").read_text(encoding="utf-8")))


@pytest.fixture
def assistant():
    return StudentWasil(json.loads((ROOT/"project.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("tool,method,backend,args,success_key", [
    ("get_trip_status", "get", "status", {"route": "M1", "date": "2026-11-14"}, "delay_minutes"),
    ("create_ticket", "create", "tickets", {"category": "delay", "summary": "Synthetic test"}, "ticket_id"),
])
def test_tool_contract(assistant, monkeypatch, tool, method, backend, args, success_key):
    def invoke(arguments):
        return json.loads(assistant.call_tool(tool, json.dumps(arguments)))

    assert success_key in invoke(args)
    assert "invalid arguments" in invoke({})["error"]

    def unavailable(*_):
        raise darb.ToolError("synthetic service failure")

    monkeypatch.setattr(getattr(assistant, backend), method, unavailable)
    assert invoke(args) == {"error": "synthetic service failure"}

    def timeout(*_):
        raise TimeoutError("synthetic timeout before writing")

    monkeypatch.setattr(getattr(assistant, backend), method, timeout)
    assert "error" in invoke(args)
    assert len(assistant.tickets.tickets) == (1 if tool == "create_ticket" else 0)


def test_http_tool_timeout_and_failure(monkeypatch):
    monkeypatch.setattr(wasil.Wasil, "STATUS_TIMEOUT", 0.01)
    project = json.loads((ROOT/"project.json").read_text(encoding="utf-8"))
    api = TestClient(build_app(project))
    slow = api.post("/ask", json={"text": "Why was bus 33 late yesterday?"}).json()
    assert "did not answer within" in slow["tool_calls"][0]["result"]["error"]

    def unavailable(*_):
        raise darb.ToolError("synthetic service failure")

    monkeypatch.setattr(darb.Tickets, "create", unavailable)
    reply = api.post("/ask", json={"text": "Bus 40 was late yesterday. Please open a ticket."}).json()
    assert any(call["name"] == "create_ticket" and "error" in call["result"] for call in reply["tool_calls"])
    assert "could not register" in reply["answer"]


def test_arabic_trip_and_clarification():
    project = json.loads((ROOT/"project.json").read_text(encoding="utf-8"))
    api = TestClient(build_app(project))
    reply = api.post("/ask", json={"text": "تأخرت الحافلة 40 أمس وأريد تسجيل شكوى"}).json()
    assert "تأخر المسار" in reply["answer"] and "DT-" in reply["answer"]
    reply = api.post("/ask", json={"text": "تأخرت رحلتي أمس وأريد تسجيل شكوى"}).json()
    assert reply["kind"] == "clarification" and not reply["tool_calls"]


if __name__ == "__main__":
    print(verify(json.loads((ROOT/"project.json").read_text(encoding="utf-8"))))
