# Wasil

Wasil is a training assistant for riders of the fictional Darb Transit Authority. It checks trip status, explains fares and refund policies, and files complaints in Arabic and English. Riders can check what happened on a trip and find out how to follow up. Support staff receive clearer requests when a case is referred to them. All trip, policy, and complaint data is synthetic.

**Participant:** Homoud Al-Husini, in the Building AI Agent Systems program. The project notebook documents all four days of work, including the assistant's identity, the choice of agent step limit and abstention threshold, and the FastAPI integration. See the [technical documentation](docs/architecture.md), [SDAIA Academy on GitHub](https://github.com/SDAIAAcademy), and the [AE-203 labs at the project's source revision](https://github.com/SDAIAAcademy/ae-203/tree/ba00f32aa651c0ed76e0c929ca916b63806a404f).

## Run locally

Run the following commands from the repository root in a Python 3.12 virtual environment. Dependency installation requires internet access. The simulator runs without an API key.

```bash
python -m pip install -r requirements.txt
python -m pytest -q verify_service.py
python student_service.py
```

Open Swagger UI at `http://127.0.0.1:8000/docs`. `GET /health` returns the service status, team name, and simulator mode. `POST /ask` accepts a JSON object with `text` and an optional `received` date in `YYYY-MM-DD` format. Blank requests and invalid dates return HTTP 422.

| Request text | Example `answer` |
|---|---|
| ما الحد اليومي للأجرة عند الدفع بالبطاقة؟ | تتوقف المدفوعات بالبطاقة والتطبيق عن الخصم بعد 16 ريالًا في يوم الخدمة الواحد. [P02.1] |
| What is the daily fare cap for card payments? | Card and app payments stop charging after SAR 16 in one service day. [P02.1] |
| تأخرت الحافلة 40 أمس وأريد تسجيل شكوى | تأخر المسار B40 30 دقيقة في 2026-11-14. عدد الرحلات الملغاة 0. سُجلت الشكوى برقم DT-1001. |
| Write a poem about the sea | I could not find this in Darb's published policies, so I will not guess. You can ask for a member of staff in the app or through the contact centre. |

Ticket numbering starts at DT-1001 each time the service starts.

## Evaluation and verification

Run `python evaluate.py` to repeat both runs and write [runs.jsonl](runs.jsonl). The [evaluation set](cases.json) contains 42 cases, with 16 for structured extraction, 10 for tool use, and 16 for policy answers. The notebook adds two project-specific cases to the 40 reference cases. Extraction is evaluated directly. Tool and policy behavior is evaluated over HTTP. Each run records results by category and language, along with field accuracy, citation, and abstention metrics.

| BM25 threshold | Passed | Simulator calls | Abstention | False abstention | Estimated USD per 1,000 requests |
|---|---:|---:|---:|---:|---:|
| 6.0 | 37/42 | 60 | 6/16 | 0/10 | 0.0596 / 1.8929 |
| 4.0 | 36/42 | 66 | 5/16 | 0/10 | 0.0637 / 2.0204 |

The estimates use approximate token counts and illustrative rates of USD 0.10/0.40 and 3/15 per million input/output tokens. Each run's estimated cost is divided by 42 and multiplied by 1,000. The service uses the 6.0 threshold because 4.0 let the assistant answer a case where it should have abstained and required more calls.

Both runs passed all 16 extraction cases and all 10 trip-status cases. At 6.0, the citation matched the expected passage in 8 of 10 answerable questions, and 5 of 16 policy cases failed. In GC-29, the assistant cited P02.1 and selected its sentence about applying the cap per card, omitting the requested SAR 16 amount.

In the [grader calibration](evidence/activity_B.json), simulator verdicts matched human labels on all 30 cases, with a kappa of 1.0. The [safeguard evaluation](evidence/activity_C.json) recorded 12 of 12 required redactions, 12 of 12 injected-instruction cases blocked, and 5 of 6 benign inputs passed through unchanged. The sixth benign input, RK-25, was partially redacted. None of the six benign inputs was blocked.

## Limitations and release

The simulator results apply to the training data. The assistant can retrieve a relevant passage and still select an incomplete or unsuitable sentence. Personal-data detection and recognition of requests to file complaints use approximate patterns. Tickets and referrals are stored in local service memory. The assistant explains the refund policy. Staff decide refund requests.

The `v1.0` tag identifies the final submission. The repository includes the project notebook and the [original Day 4 archive](checkpoints/Wasil_Day4.zip). See the [technical documentation](docs/architecture.md) for the settings and release history.
