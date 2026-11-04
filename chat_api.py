"""
chat_api.py - Flask blueprint exposing the NLP chatbot.

    from chat_api import chat_bp, init_chat
    init_chat(submit_fn=my_service.submit_complaint)   # submit_fn(complaint) -> dict, optional
    app.register_blueprint(chat_bp)

The NLP layer never imports the GNN. `submit_fn` is the thin service-layer hook
that calls GNNModel.predict() and turns "model not ready" into a controlled response.
"""
import json
import os
import re
import time
import uuid
from datetime import datetime
from io import BytesIO
from typing import Callable, Optional
from flask import Blueprint, jsonify, request
from llm_extractor import LLMExtractor
from nlp_complaint import ChatSession, RegistryIndex, GREETING, load_registry_from_sample_db
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

chat_bp = Blueprint("chat", __name__)
_state = {"registry": None, "submit": None, "llm": None, "sessions": {}}


def extract_bill_image(file_storage, now: Optional[datetime] = None, registry=None) -> dict:
    """Extract receipt fields with Sarvam Vision. Returns complaint seed fields.

    Kept here so both this blueprint and the live webapp route use the same
    Sarvam integration. Restaurant registry lookup is used only when the bill
    did not yield an FSSAI registration number.
    """
    api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not configured.")

    try:
        from sarvamai import SarvamAI
    except ImportError as exc:
        raise RuntimeError("Sarvam support is not installed. Install the project requirements.") from exc

    filename = os.path.basename(file_storage.filename or "bill.png")
    content_type = (file_storage.mimetype or "").lower()
    if content_type not in {"image/jpeg", "image/png"}:
        raise ValueError("Upload a JPEG or PNG bill image.")
    raw = file_storage.read()
    valid = (content_type == "image/png" and raw.startswith(b"\x89PNG\r\n\x1a\n")) or \
            (content_type == "image/jpeg" and raw.startswith(b"\xff\xd8\xff"))
    if not valid:
        raise ValueError("The uploaded file does not appear to be a valid JPEG or PNG image.")

    schema = {
        "type": "object",
        "properties": {
            "restaurant_name": {"type": "string", "description": "Printed name of the restaurant or food vendor."},
            "registration_number": {"type": "string", "description": "FSSAI 14 digit license or registration number, only if printed on the bill; do not substitute GSTIN, phone, or invoice number."},
            "bill_date": {"type": "string", "description": "Date printed for this order, as YYYY-MM-DD when possible; empty if absent."},
            "bill_time": {"type": "string", "description": "Time printed for this order, preferably 24-hour HH:MM; empty if absent."},
            "ordered_items": {"type": "array", "items": {"type": "string"}, "description": "Names of food and drink line items ordered, excluding prices, taxes, and fees."},
        },
    }
    client = SarvamAI(api_subscription_key=api_key)
    job = client.doc_ai.extract(
        file=[(filename, BytesIO(raw), content_type)],
        schema=json.dumps(schema), language="en-IN", output_format="json",
    )

    terminal = {"completed", "partially_completed", "failed", "rejected"}
    deadline = time.monotonic() + 120
    while True:
        status = client.doc_ai.get_status(job_id=job.job_id)
        state = str(status.status).lower()
        if state in terminal:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Sarvam is still processing this bill. Please try again shortly.")
        time.sleep(2)
    if state not in {"completed", "partially_completed"}:
        raise RuntimeError(f"Sarvam bill extraction ended with status: {state}.")

    response = client.doc_ai.get_results(job_id=job.job_id)
    if hasattr(response, "model_dump"):
        response = response.model_dump()
    elif not isinstance(response, dict):
        response = vars(response)
    extracted = response.get("result", response) if isinstance(response, dict) else {}
    if hasattr(extracted, "model_dump"):
        extracted = extracted.model_dump()
    if not isinstance(extracted, dict):
        raise RuntimeError("Sarvam returned bill data in an unexpected format.")

    name = str(extracted.get("restaurant_name") or "").strip() or None
    raw_reg_no = str(extracted.get("registration_number") or "").strip()
    reg_match = re.search(r"\b(?:\d{14}|FSSAI-[A-Z]-\d+)\b", raw_reg_no, re.I)
    # A non-registration string is an extraction miss and triggers registry RAG.
    reg_no = reg_match.group(0).upper() if reg_match else None
    items = extracted.get("ordered_items") or []
    if isinstance(items, str):
        items = [items]
    items = list(dict.fromkeys(str(item).strip() for item in items if str(item).strip()))[:20]

    now = now or datetime.now().astimezone()
    consumed_at = _bill_datetime(extracted.get("bill_date"), extracted.get("bill_time"), now)
    location = None
    tier = None
    if reg_no:
        # Preserve the extracted identifier; enrich only through an exact ID match.
        rec = (registry.by_id.get(reg_no) if registry is not None else None)
        if rec:
            name = rec.get("name") or name
            location = rec.get("location") or None
            tier = rec.get("tier")
    elif name and registry is not None:
        # Name RAG/fuzzy lookup is deliberately the fallback when ID extraction failed.
        rec, _, ambiguous = registry.resolve(name)
        if rec:
            name, reg_no = rec.get("name") or name, rec.get("registration_id")
            location, tier = rec.get("location") or None, rec.get("tier")
        elif ambiguous:
            name = ambiguous[0].get("name") or name

    return {"restaurant_name": name, "registration_id": reg_no, "registration_tier": tier,
            "location": location, "ordered_items": items, "consumed_at": consumed_at}


def _bill_datetime(date_value, time_value, now: datetime) -> Optional[str]:
    """Convert the printed date/time without replacing a missing date with today."""
    from datetime import date

    raw_date = str(date_value or "").strip()
    parsed_date = None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y", "%d %B %Y",
                "%b %d, %Y", "%B %d, %Y"):
        try:
            parsed_date = datetime.strptime(raw_date, fmt).date()
            break
        except ValueError:
            pass
    if parsed_date is None:
        try:
            parsed_date = date.fromisoformat(raw_date[:10])
        except ValueError:
            return None

    raw_time = str(time_value or "").strip()
    parsed_time = None
    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M %p", "%I:%M%p", "%I %p"):
        try:
            parsed_time = datetime.strptime(raw_time.upper(), fmt).time()
            break
        except ValueError:
            pass
    # Keep a date-only value if the bill did not print a time; don't invent one.
    if parsed_time is None:
        return parsed_date.isoformat()
    return datetime.combine(parsed_date, parsed_time, tzinfo=now.tzinfo).isoformat(timespec="seconds")


def init_chat(registry: Optional[RegistryIndex] = None, submit_fn: Optional[Callable[[dict], dict]] = None, llm="auto"):
    """llm="auto": use the local Qwen fallback only if llama-cpp-python and the model file exist; None disables it."""
    _state["registry"] = registry or load_registry_from_sample_db()
    _state["submit"] = submit_fn
    _state["llm"] = LLMExtractor.from_env() if llm == "auto" else llm


@chat_bp.get("/api/chat/greeting")
def greeting():
    return jsonify({"reply": GREETING})


@chat_bp.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    msg = str(body.get("message", "")).strip()
    if not msg:
        return jsonify({"error": "message is required"}), 400
    if _state["registry"] is None:
        init_chat()
    sid = body.get("session_id") or uuid.uuid4().hex
    sess = _state["sessions"].setdefault(sid, ChatSession(_state["registry"], llm=_state["llm"]))
    out = sess.handle(msg)
    out["session_id"] = sid
    out["analysis"] = None
    if out["complaint_ready"] and _state["submit"]:
        try:
            out["analysis"] = _state["submit"](out["complaint"])
        except Exception as e:  # e.g. model not trained yet
            out["analysis"] = {"status": "unavailable", "detail": str(e)}
    return jsonify(out)
