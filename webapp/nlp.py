"""Complaint NLP class: turns chatbot messages into the complaint JSON the GNN expects.

This is a rule-based extractor so the demo runs offline. The output keys match the
system spec and `GNNModel.predict()`. To use an LLM (e.g. a local Qwen model) later,
replace `extract()` and keep the same return shape.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import re

REQUIRED_FIELDS = ("restaurant_name", "location", "dish")

QUESTIONS = {
    "restaurant_name": "Which restaurant or outlet was it?",
    "location": "Which city or area is it in?",
    "dish": "What did you eat there?",
}

# Dish → ingredients. Names that exist in the graph database come first.
DISH_INGREDIENTS = {
    "paneer curry": ["paneer"],
    "paneer butter masala": ["paneer"],
    "paneer tikka": ["paneer"],
    "shahi paneer": ["paneer"],
    "palak paneer": ["paneer"],
    "garden salad": ["tomato", "lettuce"],
    "salad": ["tomato", "lettuce"],
    "caesar salad": ["lettuce"],
    "tomato soup": ["tomato"],
    "sandwich": ["tomato", "lettuce"],
    "burger": ["lettuce", "tomato"],
}
# Spoken variants mapped to the dish names used in the graph database.
DISH_CANONICAL = {"salad": "Garden salad", "garden salad": "Garden salad", "paneer curry": "Paneer curry"}
INGREDIENT_WORDS = ["paneer", "tomato", "lettuce", "milk", "curd", "cheese", "chicken", "egg", "fish", "rice"]

LOCATIONS = ["pune", "mumbai", "nashik", "satara", "baner", "wakad", "kothrud", "hinjewadi", "aundh",
             "viman nagar", "koregaon park", "shivajinagar", "hadapsar", "pimpri", "chinchwad", "thane", "navi mumbai"]

SYMPTOMS = [
    (r"hospital|admitted|emergency|\bicu\b|blood", "hospitalised", 9),
    (r"vomit|threw up|throwing up", "vomiting", 6),
    (r"diarrh|loose motion", "diarrhea", 6),
    (r"fever", "fever", 5),
    (r"nause|queasy", "nausea", 4),
    (r"cramp|stomach (ache|pain)|upset stomach|stomach upset|tummy", "stomach pain", 4),
    (r"headache", "headache", 3),
    (r"\bsick\b|unwell|\bill\b", "felt sick", 3),
]
GROUP = r"whole family|all of us|everyone|both of us|two of us|\bwe\b|my (sister|brother|wife|husband|friend|mother|father|son|daughter)"
UNSURE = ("not sure", "don't know", "dont know", "no idea", "skip")


def _norm(text):
    return " ".join(str(text or "").casefold().split())


class ComplaintNLP:
    def __init__(self, nodes):
        self.restaurants = [n for n in nodes if n.get("type") == "restaurant"]
        self.db_dishes = {_norm(n["name"]): n["name"] for n in nodes if n.get("type") == "dish"}

    # ---------- restaurant lookup (stands in for RAG over the FSSAI registry) ----------
    def _aliases(self, node):
        name = _norm(node["name"])
        short = re.sub(r"\b(cafe|café|dining|hotel|restaurant|kitchen)\b", "", name).strip()
        return [a for a in {name, short} if len(a) >= 4]

    def find_restaurant(self, text):
        t = _norm(text)
        for node in self.restaurants:
            if any(a in t for a in self._aliases(node)):
                return node
        best, score = None, 0.0
        for node in self.restaurants:
            s = SequenceMatcher(None, t, _norm(node["name"])).ratio()
            if s > score:
                best, score = node, s
        return best if score >= 0.72 else None

    # ---------- field extractors ----------
    def find_dish(self, text):
        t = _norm(text)
        for key in sorted(DISH_INGREDIENTS, key=len, reverse=True):
            if re.search(r"\b" + re.escape(key) + r"\b", t):
                return DISH_CANONICAL.get(key, key.capitalize()), key
        for key, name in self.db_dishes.items():
            if key in t:
                return name, key
        return None, None

    def ingredients(self, dish_key, text):
        t = _norm(text)
        found = {}
        for name in DISH_INGREDIENTS.get(dish_key or "", []):
            found[name] = 0.8
        for name in INGREDIENT_WORDS:
            if re.search(r"\b" + name + r"s?\b", t):
                found[name] = max(found.get(name, 0), 0.92)
        return [{"name": k, "confidence": round(v, 2)} for k, v in found.items()]

    @staticmethod
    def symptoms_and_severity(text):
        t = _norm(text)
        hits = [(label, score) for pattern, label, score in SYMPTOMS if re.search(pattern, t)]
        labels = [h[0] for h in hits]
        severity = max([h[1] for h in hits], default=1)
        severity += max(0, len(hits) - 1)
        if re.search(GROUP, t):
            severity += 1
        return labels, int(min(10, severity))

    @staticmethod
    def consumed_at(text, now):
        t = _norm(text)
        m = re.search(r"(\d+)\s*(hours?|hrs?)\s*ago", t)
        if m:
            return (now - timedelta(hours=int(m.group(1)))).isoformat()
        local_midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if "last night" in t:
            return (local_midnight - timedelta(hours=3)).isoformat()
        if "yesterday" in t:
            return (local_midnight - timedelta(hours=10)).isoformat()
        if "this morning" in t or "breakfast" in t:
            return (local_midnight + timedelta(hours=8)).isoformat()
        if "lunch" in t:
            return (local_midnight + timedelta(hours=13)).isoformat()
        if "dinner" in t or "tonight" in t:
            return (local_midnight + timedelta(hours=20)).isoformat()
        return None

    @staticmethod
    def find_location(text):
        t = _norm(text)
        for loc in sorted(LOCATIONS, key=len, reverse=True):
            if re.search(r"\b" + re.escape(loc) + r"\b", t):
                return loc.title()
        return None

    # ---------- main entry ----------
    def extract(self, messages, answers=None, now=None):
        """Build the complaint JSON from every user message so far.

        `answers` holds direct replies to follow-up questions, e.g. {"location": "Pune"}.
        Returns (complaint_json, missing_fields).
        """
        answers = answers or {}
        now = now or datetime.now().astimezone()  # local time, so "last night" means the user's night
        text = ". ".join(m for m in messages if m)

        restaurant = self.find_restaurant(text)
        if restaurant is None and answers.get("restaurant_name"):
            restaurant = self.find_restaurant(answers["restaurant_name"])
        restaurant_name = restaurant["name"] if restaurant else _clean(answers.get("restaurant_name"))

        location = self.find_location(text) or _clean(answers.get("location"))
        if location is None and restaurant is not None:
            location = restaurant.get("location")

        dish, dish_key = self.find_dish(text)
        if dish is None and answers.get("dish"):
            dish, dish_key = self.find_dish(answers["dish"])
            if dish is None:
                dish = _clean(answers["dish"])

        symptoms, severity = self.symptoms_and_severity(text)
        complaint = {
            "restaurant_name": restaurant_name,
            "location": location,
            "registration_id": restaurant.get("registration_id") if restaurant else None,
            "dish": dish,
            "inferred_ingredients": self.ingredients(dish_key, text + " " + (answers.get("dish") or "")),
            "symptoms": symptoms,
            "severity": severity,
            "consumed_at": self.consumed_at(text, now),
            "reported_at": now.isoformat(),  # set from the server clock, never from the user
        }
        if restaurant is not None and restaurant.get("tier") is not None:
            complaint["registration_tier"] = restaurant["tier"]

        missing = [f for f in REQUIRED_FIELDS if not complaint.get(f)]
        return complaint, missing


def _clean(value):
    if not value:
        return None
    v = str(value).strip()
    if not v or _norm(v) in UNSURE:
        return None
    return v
