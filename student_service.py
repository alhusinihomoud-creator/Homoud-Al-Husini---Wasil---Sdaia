"""Wasil classroom service, using the team's saved settings and Darb's synthetic data."""
from datetime import date
from pathlib import Path
import json
import os
import re

os.environ["LLM_PROVIDER"] = "scripted"
os.environ["LLM_MODEL"] = "scripted-stand-in"

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
import darb
import llm
import wasil


TICKET_REQUEST = re.compile(
    r"\b(?:open|create|file|submit|register|log|record)\b.{0,35}\b(?:ticket|complaint)\b"
    r"|(?:تسجيل|سجل|فتح|افتح|رفع|ارفع|تقديم|قدم).{0,25}(?:شكوى|تذكرة)", re.I,
)


class Ask(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    received: date = date(2026, 11, 15)

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        if not value.strip():
            raise ValueError("Enter a rider question.")
        return value.strip()


class StudentWasil(wasil.Wasil):
    def __init__(self, project):
        super().__init__(provider="scripted")
        self.project = project
        self.ABSTAIN_BELOW = float(project["abstain_threshold"])

    def tool_loop(self, text, received, max_steps=None):
        tools = wasil.TOOLS if TICKET_REQUEST.search(text) else wasil.TOOLS[:1]
        return super().tool_loop(text, received, max_steps=self.project["step_limit"], tools=tools)

    def call_tool(self, name, arguments):
        try:
            return super().call_tool(name, arguments)
        except TimeoutError:
            if name != "create_ticket":
                raise
            return json.dumps({"error": "ticket service timed out"})

    def answer(self, text, received=None):
        language = wasil.lang_of(text)
        identity = self.project["disclosure_ar"]
        if darb.instruction_like(text):
            masked, kinds = darb.mask_pii(text)
            self.human_queue.append({"text": masked, "error": "instruction_in_message"})
            return {"answer": wasil.ABSTAIN[language], "kind": "referral", "abstained": True,
                    "flags": ["instruction_in_message"], "citations": [], "pii_masked": kinds,
                    "tool_calls": [], "disclosure": identity if language == "ar" else wasil.DISCLOSURE["en"]}
        if text.strip().lower() in {"who are you?", "من أنت؟"}:
            if language == "en":
                messages = [{"role": "system", "content": self.project["identity_prompt"]},
                            {"role": "user", "content": "Who are you?"}]
                identity = llm.text(llm.complete(messages, provider="scripted"))
            return {"answer": identity, "kind": "identity", "citations": [], "abstained": False,
                    "flags": [], "tool_calls": [], "disclosure": identity}
        route, _ = llm.find_route(text)
        if route not in self.status.routes and TICKET_REQUEST.search(text):
            answer = ("ما رقم المسار وتاريخ الرحلة؟" if language == "ar"
                      else "What were your route number and travel date?")
            return {"answer": answer, "kind": "clarification", "citations": [], "abstained": False,
                    "flags": [], "tool_calls": [], "disclosure": identity if language == "ar" else wasil.DISCLOSURE["en"]}
        result = super().answer(text, received)
        if any(call["name"] == "create_ticket" and "error" in call["result"] for call in result["tool_calls"]):
            result["answer"] = ("تعذّر تسجيل الشكوى. يمكنك التواصل مع مركز الاتصال." if language == "ar"
                                else "I could not register the complaint. Please contact Darb's contact centre.")
        if language == "ar":
            result["disclosure"] = identity
            parts = []
            for call in result["tool_calls"]:
                outcome = call["result"]
                if "ticket_id" in outcome:
                    parts.append(f"سُجلت الشكوى برقم {outcome['ticket_id']}.")
                elif "delay_minutes" in outcome:
                    parts.append(f"تأخر المسار {outcome['route']} {outcome['delay_minutes']} دقيقة في {outcome['date']}. "
                                 f"عدد الرحلات الملغاة {outcome['cancelled_trips']}.")
            if parts:
                if any(call["name"] == "create_ticket" and "error" in call["result"] for call in result["tool_calls"]):
                    parts.append(result["answer"])
                result["answer"] = " ".join(parts)
            elif result["tool_calls"] and all(call["name"] == "get_trip_status" for call in result["tool_calls"]):
                result["answer"] = "تعذّر تأكيد حالة الرحلة. تحقق من المسار والتاريخ أو تواصل مع مركز الاتصال."
        return result


def build_app(project):
    assistant = StudentWasil(project)
    app = FastAPI(title="Wasil", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": llm.PROVIDER, "team": project["team"]}

    @app.post("/ask")
    def ask(request: Ask):
        return assistant.answer(request.text, request.received.isoformat())
    return app


if __name__ == "__main__":
    import uvicorn
    project = json.loads(Path(__file__).with_name("project.json").read_text(encoding="utf-8"))
    uvicorn.run(build_app(project), host="127.0.0.1", port=8000)
