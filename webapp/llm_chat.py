"""LLM-driven complaint chatbot for EpiNexus.

A small local LLM (Qwen2.5-Instruct) runs the conversation: every turn it reads the chat,
updates the complaint fields and writes the next reply, as one JSON object constrained by a
schema. There is no rule-based dialogue. Python only *checks* what the model returns:

  * restaurant names are resolved against the FSSAI registry (nlp_complaint.RegistryIndex, a
    TF-IDF retriever over sample_db) to get registration_id / tier,
  * dish, restaurant and location must appear in the user's own words (anti-hallucination),
  * symptoms are limited to the canonical list the GNN side uses,
  * severity is clamped to 1-10 and consumed_at must be a sensible recent ISO time.

Backends (choose with EPINEXUS_LLM_BACKEND):
  llama_cpp (default)  in-process llama-cpp-python + a GGUF file (Metal GPU on Apple Silicon)
                       EPINEXUS_LLM_MODEL=models/qwen2.5-3b-instruct-q4_k_m.gguf
  ollama               local Ollama server, EPINEXUS_OLLAMA_MODEL=qwen2.5:3b
"""
from __future__ import annotations

from datetime import datetime, timedelta
from difflib import SequenceMatcher
import json
import os
import re
import threading
import time
import urllib.request

from llm_extractor import _clean_str, _grounded, parse_llm_json
from nlp_complaint import SYMPTOM_PATTERNS, SYMPTOM_WEIGHT, DISH_KB, extract_symptoms, norm

REQUIRED = ("restaurant_name", "location", "dish")
QUESTION = {
    "restaurant_name": "Which restaurant or outlet was it?",
    "location": "Which area or city is it in?",
    "dish": "What did you eat there?",
}
SYMPTOMS = list(SYMPTOM_PATTERNS)

# JSON schema the model must follow (llama.cpp turns it into a grammar; Ollama uses it as `format`).
SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "complaint": {
            "type": "object",
            "properties": {
                "restaurant_name": {"type": ["string", "null"]},
                "location": {"type": ["string", "null"]},
                "dish": {"type": ["string", "null"]},
                "ingredients": {"type": "array", "items": {"type": "string"}},
                "symptoms": {"type": "array", "items": {"type": "string", "enum": SYMPTOMS}},
                "severity": {"type": "integer"},
                "consumed_at": {"type": ["string", "null"]},
                "num_affected": {"type": ["integer", "null"]},
            },
            "required": ["restaurant_name", "location", "dish", "ingredients", "symptoms", "severity", "consumed_at"],
        },
        "complete": {"type": "boolean"},
    },
    "required": ["reply", "complaint", "complete"],
}


class LLMUnavailable(RuntimeError):
    pass


# ============================================================ backends
class LlamaCppBackend:
    name = "llama_cpp"

    def __init__(self, model_path, n_ctx=4096):
        self.model_path, self.n_ctx = model_path, n_ctx
        self._llm = None
        self._lock = threading.Lock()
        self.error = None

    def status(self):
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return False, "llama-cpp-python is not installed (pip install llama-cpp-python)."
        if not os.path.exists(self.model_path):
            return False, f"Model file not found: {self.model_path}"
        if self.error:
            return False, self.error
        return True, "loaded" if self._llm else "ready (loads on first use)"

    def load(self):
        with self._lock:
            if self._llm is None:
                from llama_cpp import Llama
                try:
                    # n_gpu_layers=-1 puts every layer on the GPU (Metal on Apple Silicon); CPU builds ignore it.
                    self._llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, n_gpu_layers=-1, verbose=False)
                except Exception as exc:
                    self.error = f"Could not load the model: {exc}"
                    raise LLMUnavailable(self.error) from exc
        return self._llm

    def chat(self, messages):
        llm = self.load()
        with self._lock:
            try:
                res = llm.create_chat_completion(messages=messages, temperature=0.2, max_tokens=420,
                                                 response_format={"type": "json_object", "schema": SCHEMA})
            except TypeError:  # older llama-cpp-python without schema support
                res = llm.create_chat_completion(messages=messages, temperature=0.2, max_tokens=420,
                                                 response_format={"type": "json_object"})
        return res["choices"][0]["message"]["content"]

    @property
    def label(self):
        return os.path.basename(self.model_path)


class OllamaBackend:
    name = "ollama"

    def __init__(self, model, host="http://127.0.0.1:11434"):
        self.model, self.host = model, host.rstrip("/")
        self.error = None

    def _post(self, path, body, timeout):
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def status(self):
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2) as r:
                names = {m.get("name") for m in json.load(r).get("models", [])}
        except Exception:
            return False, f"Ollama isn't running at {self.host}. Open the Ollama app or run `ollama serve`."
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"Model {self.model} isn't downloaded. Run `ollama pull {self.model}`."
        return True, "ready"

    def load(self):
        self._post("/api/chat", {"model": self.model, "messages": [{"role": "user", "content": "hi"}], "stream": False,
                                 "options": {"num_predict": 1}}, timeout=120)

    def chat(self, messages):
        out = self._post("/api/chat", {"model": self.model, "messages": messages, "stream": False, "format": SCHEMA,
                                       "options": {"temperature": 0.2, "num_predict": 420}}, timeout=120)
        return out["message"]["content"]

    @property
    def label(self):
        return self.model


def backend_from_env(repo_dir):
    kind = os.environ.get("EPINEXUS_LLM_BACKEND", "llama_cpp").lower()
    if kind == "ollama":
        return OllamaBackend(os.environ.get("EPINEXUS_OLLAMA_MODEL", "qwen2.5:3b"),
                             os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    path = os.environ.get("EPINEXUS_LLM_MODEL", os.path.join("models", "qwen2.5-3b-instruct-q4_k_m.gguf"))
    if not os.path.isabs(path):
        path = os.path.join(repo_dir, path)
    return LlamaCppBackend(path)


# ============================================================ prompt
def _dish_lines(registry):
    lines = [f"- {k.title()}: {', '.join(v)}" for k, v in registry.db_dishes.items()]
    extra = [f"- {d}: {', '.join(ings[:5])}" for d, (ings, _) in list(DISH_KB.items())[:18]]
    return "\n".join(lines + extra)


def system_prompt(registry, now, state, user_text, bill_items=None, bill_mode=False, use_restaurant_rag=True):
    if use_restaurant_rag:
        hits = [r for s, r in registry.search(user_text or "restaurant", k=6) if s > 0.05] or registry.records[:6]
        rest = "\n".join(f"- {r['name']} ({r.get('location') or 'unknown area'})" for r in hits)
    else:
        rest = f"- {state.get('restaurant_name')} ({state.get('location') or 'area not found'})" if state.get("restaurant_name") else "No registry matches were used for this bill."
    return f"""You are EpiNexus, a kind assistant that records food-poisoning complaints for the food safety team in Pune.
Current local time: {now.strftime('%A %d %B %Y, %H:%M')} (UTC{now.strftime('%z')[:3]}:{now.strftime('%z')[3:]}).

Your job: collect the restaurant_name, its location (area or city) and the dish the person ate. Also ask about symptoms and roughly when they ate, if they haven't said. Ask ONE short, friendly question at a time. Don't repeat questions that are already answered.

{(('The user uploaded a bill. Candidate ordered items from that bill: ' + ', '.join(bill_items or []) + '. Ask which of these they personally ate; do not assume they ate every listed item. The printed bill date is the source of truth for consumed_at; do not infer or change that date.' if state.get("consumed_at") else 'The user uploaded a bill without a readable date. Do not guess consumed_at; use an explicit date the user provides.') if bill_mode else '')}

Never invent anything. Use null for what the user hasn't told you. Write names the way the user means them; if they clearly mean one of these registered restaurants, use its exact registered name:
{rest}

Known dishes and their ingredients (use these to fill ingredients for the dish eaten):
{_dish_lines(registry)}

symptoms: only from [{', '.join(SYMPTOMS)}].
severity: integer 1-10. 1-3 mild discomfort, 4-6 vomiting or diarrhoea, 7-8 fever, several people or severe pain, 9-10 hospital or blood.
consumed_at: ISO 8601 with offset worked out from phrases like "last night" or "2 hours ago", else null.
num_affected: how many people got sick if stated, else null.

Facts collected so far (update them with the new message): {json.dumps(state)}

complete = true only when restaurant_name, location and dish are all known AND you have asked about symptoms (or the user gave them). When complete, the reply thanks them, says the report has gone to the food safety team, and suggests seeing a doctor if severity is 7 or more.
Respond with ONLY one JSON object: {{"reply": string, "complaint": {{...}}, "complete": boolean}}"""


# ============================================================ grounding
def _canonical_dish(dish, registry):
    n = norm(dish)
    for key in registry.db_dishes:
        if key == n or key in n or SequenceMatcher(None, key, n).ratio() >= 0.82:
            return key.capitalize(), list(registry.db_dishes[key]), 0.9
    for key, (ings, aliases) in DISH_KB.items():
        if any(v == n or v in n for v in [key] + aliases):
            return dish, list(ings), 0.7
    return dish, [], 0.0


def _parse_time(value, now):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=now.tzinfo)
    if dt > now + timedelta(minutes=10) or dt < now - timedelta(days=14):
        return None
    return dt


def ground(raw, prev, registry, user_text, now, allow_restaurant_rag=True):
    """Merge the model's fields into the previous state, keeping only what is supported."""
    raw = raw if isinstance(raw, dict) else {}
    tn = norm(user_text)
    st = dict(prev)

    loc = _clean_str(raw.get("location"))
    if loc and _grounded(loc, tn):
        st["location"] = loc

    name = _clean_str(raw.get("restaurant_name"))
    if name and _grounded(name, tn):
        if allow_restaurant_rag:
            rec, score, amb = registry.resolve(name, st.get("location"))
            if rec:
                st.update(restaurant_name=rec["name"], registration_id=rec.get("registration_id"), registration_tier=rec.get("tier"))
                if not st.get("location") and rec.get("location"):
                    st["location"] = rec["location"]
            else:
                st.update(restaurant_name=name, registration_id=None, registration_tier=None)
        else:
            # The bill supplied an ID; don't use name retrieval to replace it.
            st["restaurant_name"] = name

    dish = _clean_str(raw.get("dish"))
    not_food = {"yesterday", "today", "tonight", "something", "food", "sick", "ill", "unwell", "it", "there", "meal"}
    if dish and (extract_symptoms(dish) or set(norm(dish).split()) & not_food):
        dish = None  # a symptom or time phrase, not a dish
    if dish and _grounded(dish, tn):
        canon, db_ings, conf = _canonical_dish(dish, registry)
        if canon != st.get("dish"):
            st["dish"], st["ingredients"] = canon, {}
        for i in db_ings:
            st["ingredients"][i] = max(st["ingredients"].get(i, 0), conf)
    ings = raw.get("ingredients") if isinstance(raw.get("ingredients"), list) else []
    for i in ings[:8]:
        i = _clean_str(i, 40)
        if i:
            st["ingredients"].setdefault(i.lower(), 0.7 if _grounded(i, tn) else 0.55)

    syms = raw.get("symptoms") if isinstance(raw.get("symptoms"), list) else []
    st["symptoms"] = list(dict.fromkeys(st["symptoms"] + [s for s in syms if s in SYMPTOM_PATTERNS]))

    sev = raw.get("severity")
    if isinstance(sev, (int, float)) and not isinstance(sev, bool):
        st["severity"] = int(max(1, min(10, round(sev))))
    if not st.get("severity"):
        p = 1.0
        for s in st["symptoms"]:
            p *= 1 - 0.7 * SYMPTOM_WEIGHT.get(s, .2)
        st["severity"] = max(1, min(10, round(1 + 9 * (1 - p))))

    t = _parse_time(raw.get("consumed_at"), now)
    if t:
        st["consumed_at"] = t.isoformat(timespec="seconds")
    n = raw.get("num_affected")
    if isinstance(n, int) and not isinstance(n, bool) and 0 < n < 500:
        st["num_affected"] = n
    return st


def empty_state():
    return {"restaurant_name": None, "location": None, "registration_id": None, "registration_tier": None,
            "dish": None, "ingredients": {}, "symptoms": [], "severity": None, "consumed_at": None, "num_affected": None}


def to_complaint_json(st, now, model_label):
    """Shape expected by GraphBuilder / GNNModel.predict (same keys as nlp_complaint.Complaint.to_json)."""
    sev = int(st.get("severity") or 1)
    out = {
        "restaurant_name": st["restaurant_name"], "location": st["location"], "registration_id": st["registration_id"],
        "dish": st["dish"],
        "inferred_ingredients": [{"name": k, "confidence": round(v, 2)} for k, v in st["ingredients"].items()],
        "symptoms": st["symptoms"], "severity": sev,
        "severity_label": "mild" if sev <= 3 else "moderate" if sev <= 6 else "severe",
        "consumed_at": st["consumed_at"], "reported_at": now.isoformat(timespec="seconds"),
        "nlp_method": f"llm:{model_label}",
    }
    if st.get("registration_tier") is not None:
        out["registration_tier"] = int(st["registration_tier"])
    if st.get("num_affected"):
        out["num_affected"] = st["num_affected"]
    return out


def _bill_item_choice(message, items):
    """Resolve an explicit bill item name or simple numbered/ordinal selection."""
    text = norm(message)
    if not text or not items:
        return None
    for item in items:
        candidate = norm(item)
        if candidate and (candidate in text or text == candidate):
            return item
    ordinals = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
                "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
                "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
                "tenth": 10, "10th": 10}
    for word, number in ordinals.items():
        if re.search(rf"\b(?:the\s+)?{re.escape(word)}(?:\s+one)?\b", text):
            return items[number - 1] if number <= len(items) else None
    match = re.search(r"\b(?:item\s*)?(\d{1,2})(?:st|nd|rd|th)?(?:\s+one)?\b", text)
    if match and ("item" in text or len(text.split()) <= 3):
        number = int(match.group(1))
        return items[number - 1] if 1 <= number <= len(items) else None
    return None


# ============================================================ conversation
class LLMChatSession:
    def __init__(self, registry, backend):
        self.registry, self.backend = registry, backend
        self.reset()
        self.last_used = time.time()

    def reset(self):
        self.history, self.user_texts, self.state, self.turns_complete = [], [], empty_state(), 0
        self.bill_items, self.bill_mode, self._bill_consumed_at = [], False, None

    def seed_bill(self, bill):
        """Start a bill-assisted complaint and return the required item-selection prompt."""
        self.reset()
        self.bill_mode = True
        self.bill_items = list(bill.get("ordered_items") or [])[:20]
        self._bill_consumed_at = bill.get("consumed_at")
        for key in ("restaurant_name", "location", "registration_id", "registration_tier", "consumed_at"):
            if bill.get(key) is not None:
                self.state[key] = bill[key]
        if self.bill_items:
            choices = "; ".join(f"{i + 1}. {item}" for i, item in enumerate(self.bill_items[:10]))
            reply = f"I found these items on the bill: {choices}. Which one did you eat?"
        else:
            reply = "I read the bill, but couldn't identify its food items. What did you eat from this order?"
        self.history.append({"role": "assistant", "content": reply})
        self.last_used = time.time()
        return reply

    @property
    def missing(self):
        return [f for f in REQUIRED if not self.state.get(f)]

    def handle(self, message, now=None):
        now = now or datetime.now().astimezone()
        self.last_used = time.time()
        msg = message.strip()[:1500]
        self.user_texts.append(msg)
        self.history.append({"role": "user", "content": msg})
        all_text = " ".join(self.user_texts)
        selected_bill_item = _bill_item_choice(msg, self.bill_items) if self.bill_mode and not self.state.get("dish") else None
        public_state = {k: v for k, v in self.state.items() if k not in ("registration_id", "registration_tier")}
        public_state["ingredients"] = list(self.state["ingredients"])
        use_restaurant_rag = not (self.bill_mode and self.state.get("registration_id"))
        messages = [{"role": "system", "content": system_prompt(self.registry, now, public_state, all_text,
                                                                    self.bill_items, self.bill_mode, use_restaurant_rag)}] + self.history[-12:]

        try:
            raw = self.backend.chat(messages)
        except LLMUnavailable:
            raise
        except Exception as exc:
            self.history.pop(); self.user_texts.pop()
            raise LLMUnavailable(f"The language model didn't answer: {exc}") from exc
        data = parse_llm_json(raw) or {}
        self.state = ground(data.get("complaint"), self.state, self.registry, all_text, now,
                            allow_restaurant_rag=use_restaurant_rag)
        if selected_bill_item:
            canon, db_ings, conf = _canonical_dish(selected_bill_item, self.registry)
            self.state["dish"] = canon
            for ingredient in db_ings:
                self.state["ingredients"][ingredient] = max(self.state["ingredients"].get(ingredient, 0), conf)
        if self.bill_mode and self._bill_consumed_at:
            # A printed receipt time is authoritative and cannot be overwritten
            # by the dialogue model or a later guessed date.
            self.state["consumed_at"] = self._bill_consumed_at
        missing = self.missing
        reply = _clean_str(data.get("reply"), 600) or ""

        said_done = bool(data.get("complete"))
        if not missing:
            self.turns_complete += 1
        ready = not missing and (said_done or bool(self.state["symptoms"]) or self.turns_complete >= 2)
        if missing and (said_done or not reply.endswith("?")):
            # The model thought it was done (or didn't ask anything) but a required field is still missing.
            reply = (reply + " " if reply and not said_done else "") + QUESTION[missing[0]]
        if ready and not said_done:
            reply = ("Thank you. I've sent your report to the food safety team."
                     + (" Please see a doctor if you feel worse." if (self.state.get("severity") or 0) >= 7 else ""))
        self.history.append({"role": "assistant", "content": reply})
        return {"reply": reply, "ready": ready, "missing": missing,
                "complaint": to_complaint_json(self.state, now, self.backend.label)}
