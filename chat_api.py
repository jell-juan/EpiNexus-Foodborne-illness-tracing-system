"""
chat_api.py - Flask blueprint exposing the NLP chatbot.

    from chat_api import chat_bp, init_chat
    init_chat(submit_fn=my_service.submit_complaint)   # submit_fn(complaint) -> dict, optional
    app.register_blueprint(chat_bp)

The NLP layer never imports the GNN. `submit_fn` is the thin service-layer hook
that calls GNNModel.predict() and turns "model not ready" into a controlled response.
"""
import uuid
from typing import Callable, Optional
from flask import Blueprint, jsonify, request
from llm_extractor import LLMExtractor
from nlp_complaint import ChatSession, RegistryIndex, GREETING, load_registry_from_sample_db

chat_bp = Blueprint("chat", __name__)
_state = {"registry": None, "submit": None, "llm": None, "sessions": {}}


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
