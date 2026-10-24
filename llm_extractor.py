"""
llm_extractor.py - optional local-LLM fallback for the EpiNexus chatbot NER.

The rule-based parser in nlp_complaint.py always runs first. This extractor is only
asked about messages the rules could not fully understand (a missing dish, restaurant,
location or symptoms), matching the deck: "llama-cpp-python (Qwen2.5-3B-Instruct) fallback".

Safe by design:
  * disabled (returns None) when llama-cpp-python or the model file is missing,
  * model is loaded lazily on first use, so Flask start-up is never blocked,
  * output must be one JSON object; anything else is discarded,
  * every extracted name must be grounded in the user's own words (anti-hallucination),
  * symptoms are restricted to the canonical list the GNN side expects.

Model path is relative by default; override with the EPINEXUS_LLM_MODEL environment variable.
"""
from __future__ import annotations

import json
import os
import re
import threading
from difflib import SequenceMatcher
from typing import Optional

from nlp_complaint import SYMPTOM_PATTERNS, norm

DEFAULT_MODEL_PATH = os.path.join("models", "qwen2.5-3b-instruct-q4_k_m.gguf")
SYSTEM_PROMPT = (
    "You extract details from a food-poisoning complaint. Reply with ONE JSON object and nothing else:\n"
    '{"dish": string|null, "restaurant_name": string|null, "location": string|null, '
    '"symptoms": [string], "ingredients": [string]}\n'
    "Rules: use null when something is not stated; copy dish, restaurant and location exactly as the user "
    "wrote them; never guess. symptoms must come from: " + ", ".join(SYMPTOM_PATTERNS) + ". "
    "ingredients are only ones the user names or that the named dish obviously contains."
)


def _grounded(value: str, text_norm: str) -> bool:
    """True if some word of `value` (len>=3) appears, allowing small typos, in the user's text."""
    words = [w for w in norm(value).split() if len(w) >= 3]
    tokens = text_norm.split()
    return bool(words) and any(
        w in tokens or any(SequenceMatcher(None, w, t).ratio() >= .85 for t in tokens) for w in words)


def _clean_str(v, limit=80) -> Optional[str]:
    if not isinstance(v, str):
        return None
    v = re.sub(r"\s+", " ", v).strip(" .,\"'")
    return v[:limit] if v and v.lower() not in {"null", "none", "unknown", "n/a"} else None


def parse_llm_json(raw: str) -> Optional[dict]:
    """Pull the first JSON object out of the model reply; None if it is not valid JSON."""
    if not isinstance(raw, str):
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def validate(data: dict, user_text: str) -> dict:
    """Keep only well-formed, grounded fields."""
    tn = norm(user_text)
    out = {}
    for key in ("dish", "restaurant_name", "location"):
        v = _clean_str(data.get(key))
        if v and _grounded(v, tn):
            out[key] = v
    syms = data.get("symptoms")
    out["symptoms"] = [s for s in dict.fromkeys(syms) if s in SYMPTOM_PATTERNS] if isinstance(syms, list) else []
    ings = data.get("ingredients")
    out["ingredients"] = ([n for n in (_clean_str(i, 40) for i in ings[:8]) if n] if isinstance(ings, list) else [])
    out["ingredients"] = [n.lower() for n in out["ingredients"]]
    return out


class LLMExtractor:
    """Wraps a llama_cpp.Llama (or any object with create_chat_completion)."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, llama=None, n_ctx: int = 2048, n_threads: Optional[int] = None):
        self.model_path, self.n_ctx, self.n_threads = model_path, n_ctx, n_threads
        self._llama = llama
        self._lock = threading.Lock()
        self._failed = False

    @classmethod
    def from_env(cls) -> Optional["LLMExtractor"]:
        """Return an extractor only if llama-cpp-python and the model file are both present."""
        path = os.environ.get("EPINEXUS_LLM_MODEL", DEFAULT_MODEL_PATH)
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return None
        return cls(path) if os.path.exists(path) else None

    @property
    def available(self) -> bool:
        return not self._failed and (self._llama is not None or os.path.exists(self.model_path))

    def _load(self):
        if self._llama is None:
            from llama_cpp import Llama
            self._llama = Llama(model_path=self.model_path, n_ctx=self.n_ctx, n_threads=self.n_threads, verbose=False)
        return self._llama

    def extract(self, text: str) -> Optional[dict]:
        """-> {dish?, restaurant_name?, location?, symptoms[], ingredients[]} or None on any problem."""
        if not self.available or not (text or "").strip():
            return None
        try:
            with self._lock:
                llm = self._load()
                res = llm.create_chat_completion(
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": text[:1500]}],
                    temperature=0.0, max_tokens=200, response_format={"type": "json_object"})
            data = parse_llm_json(res["choices"][0]["message"]["content"])
        except Exception:
            self._failed = True  # missing/corrupt model: stop retrying, keep the chatbot on rules
            return None
        return validate(data, text) if data else None
