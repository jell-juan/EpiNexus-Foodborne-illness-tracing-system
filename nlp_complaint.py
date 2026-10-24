"""
nlp_complaint.py - EpiNexus NLP / chatbot component.

Turns free-text (and multi-turn) food-illness complaints into the JSON
complaint consumed by GNNModel.predict().  Pure standard library, no model
downloads, so it can run next to Flask while the GNN trains.

Output schema (see Complaint.to_json):
    restaurant_name, location, registration_id, dish, ingredients[],
    symptoms[], severity (0..1), severity_label, confidence (0..1),
    reported_at (ISO), consumed_at (ISO, only when the user gave a time),
    num_affected (only when stated)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Callable, Optional

GREETING = "Hello, how can I help you?"
REQUIRED_SLOTS = ("dish", "restaurant_name", "location")

# --------------------------------------------------------------------------
# Knowledge bases (extend freely; kept as plain dicts on purpose)
# --------------------------------------------------------------------------
DISH_KB = {
    "vada pav": (["potato", "gram flour", "bread", "chutney", "oil"], ["wada pav", "vadapav"]),
    "misal pav": (["moth beans", "bread", "onion", "farsan", "oil"], ["misal"]),
    "pav bhaji": (["potato", "mixed vegetables", "butter", "bread"], ["bhaji pav"]),
    "pani puri": (["potato", "chickpeas", "tamarind water", "mint", "water"], ["golgappa", "puchka", "gol gappa"]),
    "bhel puri": (["puffed rice", "onion", "tamarind chutney", "sev"], ["bhel"]),
    "sev puri": (["puri", "potato", "onion", "chutney", "sev"], []),
    "samosa": (["potato", "flour", "oil", "peas"], []),
    "dosa": (["rice", "lentils", "potato", "oil"], ["masala dosa", "plain dosa"]),
    "idli": (["rice", "lentils"], ["idly"]),
    "chicken biryani": (["chicken", "rice", "yogurt", "onion", "spices"], ["biryani", "chicken biriyani"]),
    "veg biryani": (["rice", "mixed vegetables", "yogurt", "spices"], ["vegetable biryani"]),
    "mutton biryani": (["mutton", "rice", "yogurt", "onion"], []),
    "egg biryani": (["egg", "rice", "yogurt"], []),
    "butter chicken": (["chicken", "butter", "cream", "tomato"], []),
    "chicken curry": (["chicken", "onion", "tomato", "spices"], []),
    "paneer tikka": (["paneer", "yogurt", "capsicum", "spices"], ["paneer tikka masala"]),
    "paneer butter masala": (["paneer", "butter", "cream", "tomato"], []),
    "chole bhature": (["chickpeas", "flour", "oil"], ["chole bhatura", "chhole bhature"]),
    "dal rice": (["lentils", "rice"], ["dal khichdi", "dal chawal"]),
    "thali": (["rice", "lentils", "mixed vegetables", "flour", "yogurt"], ["veg thali", "meal thali"]),
    "chicken shawarma": (["chicken", "mayonnaise", "garlic sauce", "bread", "vegetables"], ["shawarma"]),
    "fried rice": (["rice", "egg", "vegetables", "soy sauce"], ["chicken fried rice", "veg fried rice"]),
    "hakka noodles": (["noodles", "vegetables", "soy sauce"], ["noodles", "chowmein", "chow mein"]),
    "pizza": (["cheese", "flour", "tomato", "vegetables"], []),
    "burger": (["bread", "patty", "cheese", "mayonnaise", "lettuce"], ["chicken burger", "veg burger"]),
    "sandwich": (["bread", "vegetables", "cheese", "mayonnaise"], ["grilled sandwich", "club sandwich"]),
    "fish fry": (["fish", "oil", "spices"], ["fish curry", "fried fish", "fish thali"]),
    "prawn curry": (["prawns", "coconut", "spices"], ["prawns", "prawn fry"]),
    "lassi": (["yogurt", "milk", "sugar"], ["buttermilk", "chaas"]),
    "cake": (["flour", "eggs", "cream", "sugar"], ["pastry", "cream cake"]),
    "ice cream": (["milk", "cream", "sugar"], ["kulfi"]),
    "sugarcane juice": (["sugarcane", "ice"], ["juice", "fruit juice"]),
}
INGREDIENT_WORDS = {  # explicitly stated ingredients -> canonical
    "chicken": "chicken", "mutton": "mutton", "egg": "egg", "eggs": "egg", "fish": "fish",
    "prawn": "prawns", "prawns": "prawns", "paneer": "paneer", "cheese": "cheese",
    "mayonnaise": "mayonnaise", "mayo": "mayonnaise", "milk": "milk", "curd": "yogurt",
    "yogurt": "yogurt", "cream": "cream", "rice": "rice", "mushroom": "mushroom",
    "mushrooms": "mushroom", "spinach": "spinach", "lettuce": "lettuce", "sprouts": "sprouts",
    "chutney": "chutney", "salad": "mixed vegetables", "ice": "ice", "water": "water",
}
SYMPTOM_PATTERNS = {  # canonical -> regex, in rough clinical order
    "vomiting": r"vomit\w*|puk(?:e|ed|ing)|threw up|throw(?:ing)? up|retch\w*|\bulti\b",
    "diarrhea": r"diarrh?o?ea|loose motions?|loose stools?|watery (?:stools?|motions?)|\bdast\b|runny stomach",
    "nausea": r"nause\w*|queasy|(?:feel|felt|feeling) (?:sick|ill|unwell)|got sick|\bmutli\b",
    "abdominal_pain": r"(?:stomach|abdominal|belly|tummy)\s*(?:pain|ache|cramps?)|stomach ?ache|cramps?|abdominal|pet (?:me )?dard",
    "fever": r"fever|high temperature|\bbukhar\b|febrile",
    "chills": r"chills?|shiver\w*",
    "headache": r"headache|head ache",
    "weakness": r"weak(?:ness)?|fatigue|exhausted|dizz\w*",
    "dehydration": r"dehydrat\w*|dry mouth",
    "bloody_stool": r"blood in (?:my |the )?(?:stools?|motions?)|bloody (?:stools?|diarrh\w*|motions?)",
    "jaundice": r"jaundice|yellow(?:ish)? (?:eyes|skin)",
}
SYMPTOM_WEIGHT = {
    "bloody_stool": .9, "jaundice": .8, "dehydration": .6, "fever": .45, "vomiting": .4,
    "diarrhea": .4, "abdominal_pain": .3, "weakness": .25, "chills": .25, "nausea": .2, "headache": .15,
}
DEFAULT_LOCALITIES = [
    "kothrud", "baner", "aundh", "wakad", "hinjewadi", "hinjawadi", "viman nagar", "koregaon park",
    "kalyani nagar", "shivajinagar", "hadapsar", "camp", "deccan", "fc road", "jm road", "swargate",
    "katraj", "pimpri", "chinchwad", "pashan", "bavdhan", "magarpatta", "kharadi", "yerwada",
    "sinhgad road", "karve nagar", "warje", "sadashiv peth", "kondhwa", "balewadi", "pune",
]
GENERIC_NAME_WORDS = {"hotel", "restaurant", "cafe", "dhaba", "bhavan", "the", "canteen", "mess", "kitchen"}
NAME_TRIGGER = r"hotel|restaurant|cafe|dhaba|bhavan|canteen|mess|kitchen|bakery|stall|corner|house|palace|bhojanalay|darbar"
EAT_VERBS = r"\b(?:ate|eat|eaten|eating|had|have|having|ordered|consumed|dined|tried|bought|lunch|dinner|breakfast)\b"
NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "half": 1}

# Demo registry - replace with real data (see load_registry_from_sample_db / JSON path).
DEMO_REGISTRY = [
    {"name": "Hotel Sagar", "registration_id": "11521012000123", "location": "Kothrud", "tier": 1},
    {"name": "Burger Barn", "registration_id": "10020999000451", "location": "Baner", "tier": 2},
    {"name": "Burger Barn", "registration_id": "10020999000452", "location": "Kothrud", "tier": 2},
    {"name": "Shree Misal House", "registration_id": "21521012000777", "location": "Deccan", "tier": 0},
    {"name": "Spice Garden Restaurant", "registration_id": "11521012000888", "location": "Hinjewadi", "tier": 1},
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


# --------------------------------------------------------------------------
# Registry retrieval (RAG-lite: char-trigram TF-IDF + fuzzy mention scan)
# --------------------------------------------------------------------------
class RegistryIndex:
    """Retrieves restaurant records (name, registration_id, location, tier)."""

    def __init__(self, records: Optional[list] = None, dishes: Optional[dict] = None):
        self.records = [dict(r) for r in (records if records is not None else DEMO_REGISTRY)]
        self.db_dishes = {norm(k): list(v) for k, v in (dishes or {}).items()}  # dish name -> ingredient names
        docs = [self._grams(norm(r["name"])) for r in self.records]
        df = Counter(g for d in docs for g in set(d))
        n = len(docs)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1 for g, c in df.items()}
        self._vecs = [self._vec(d) for d in docs]
        self.by_id = {str(r.get("registration_id")): r for r in self.records if r.get("registration_id")}
        self.localities = sorted({norm(r.get("location", "")) for r in self.records if r.get("location")}
                                 | set(DEFAULT_LOCALITIES), key=len, reverse=True)

    @staticmethod
    def _grams(s: str) -> Counter:
        p = f"  {s} "
        return Counter(p[i:i + 3] for i in range(len(p) - 2))

    def _vec(self, grams: Counter):
        v = {g: c * self.idf.get(g, 1.0) for g, c in grams.items()}
        return v, math.sqrt(sum(x * x for x in v.values())) or 1.0

    def search(self, query: str, k: int = 3):
        qv, qn = self._vec(self._grams(norm(query)))
        out = []
        for rec, (dv, dn) in zip(self.records, self._vecs):
            dot = sum(w * dv.get(g, 0.0) for g, w in qv.items())
            out.append((dot / (qn * dn), rec))
        return sorted(out, key=lambda x: -x[0])[:k]

    def find_in_text(self, text: str):
        """Fuzzy-scan the message for any known restaurant name.
        Returns (score, [records tied at best score])."""
        toks = norm(text).split()
        best, hits = 0.0, []
        for rec in self.records:
            full = norm(rec["name"])
            core = " ".join(t for t in full.split() if t not in GENERIC_NAME_WORDS)
            rec_best = 0.0
            for variant, floor in ((full, .86), (core, .9)):
                if len(variant) < 4:
                    continue
                L = len(variant.split())
                for size in {max(1, L - 1), L, L + 1}:
                    for i in range(len(toks) - size + 1):
                        r = SequenceMatcher(None, " ".join(toks[i:i + size]), variant).ratio()
                        if r >= floor:
                            rec_best = max(rec_best, r - (0.05 if variant is core else 0))
            if rec_best > 0:
                if rec_best > best + 0.02:
                    best, hits = rec_best, [rec]
                elif abs(rec_best - best) <= 0.02:
                    best = max(best, rec_best)
                    hits.append(rec)
        return best, hits

    def resolve(self, name: str, location: Optional[str] = None):
        """Canonicalise a raw name -> (record|None, score, ambiguous_records)."""
        scored = self.search(name, k=len(self.records))
        if not scored or scored[0][0] < 0.55:
            return None, scored[0][0] if scored else 0.0, []
        top = scored[0][0]
        tied = [r for s, r in scored if s >= top - 0.03]
        return self._pick(tied, top, location)

    def _pick(self, tied, score, location):
        if len(tied) > 1 and location:
            loc = norm(location)
            m = [r for r in tied if norm(r.get("location", "")) == loc]
            if m:
                tied = m
        if len(tied) == 1:
            return tied[0], score, []
        return None, score, tied  # ambiguous: need location


def load_registry_from_sample_db() -> RegistryIndex:
    """Registry built from sample_db.load_sample_database() -> (nodes, edges).
    Restaurants become registry records; Dish nodes plus their 'contains' edges become dishes
    whose ingredient names match the graph's Ingredient nodes exactly."""
    try:
        from sample_db import load_sample_database
        nodes, edges = load_sample_database()
        by_id = {n["id"]: n for n in nodes}
        recs = [{"name": n["name"], "registration_id": n.get("registration_id"), "location": n.get("location", ""),
                 "tier": n.get("tier"), "node_id": n["id"]} for n in nodes if n.get("type") == "restaurant"]
        dishes = {}
        for n in nodes:
            if n.get("type") == "dish":
                dishes[n["name"]] = [by_id[e["target"]]["name"] for e in edges
                                     if e.get("relation") == "contains" and e["source"] == n["id"] and e["target"] in by_id]
        return RegistryIndex(recs, dishes) if recs else RegistryIndex()
    except Exception:
        return RegistryIndex()


def load_registry_from_json(path: str) -> RegistryIndex:
    with open(path, encoding="utf-8") as f:
        return RegistryIndex(json.load(f))


# --------------------------------------------------------------------------
# Field extractors
# --------------------------------------------------------------------------
def _negated(text: str, start: int) -> bool:
    before = re.split(r"[.;!?]|\bbut\b", text[max(0, start - 35):start])[-1]
    return bool(re.search(r"\b(no|not|without|never|nor|neither|didn'?t|haven'?t|don'?t|negative for)\b", before))


def extract_symptoms(text: str) -> list:
    t = text.lower()
    found = []
    for name, pat in SYMPTOM_PATTERNS.items():
        for m in re.finditer(pat, t):
            if not _negated(t, m.start()):
                found.append((m.start(), name))
                break
    found = [n for _, n in sorted(found)]
    if "bloody_stool" in found and "diarrhea" not in found:
        found.append("diarrhea")
    return found


def extract_dish(text: str, extra: Optional[dict] = None):
    """-> (dish|None, inferred_ingredients[], stated_ingredients[], confidence).
    `extra` = {normalized dish name: [ingredients]} from the graph database."""
    toks = norm(text).split()
    best = (0.0, None)
    kb = {**DISH_KB, **{k: (v, []) for k, v in (extra or {}).items()}}
    for dish, (_, aliases) in kb.items():
        for variant in [dish] + aliases:
            L = len(variant.split())
            for size in {max(1, L - 1), L, L + 1}:
                for i in range(len(toks) - size + 1):
                    cand = " ".join(toks[i:i + size])
                    r = 1.0 if cand == variant else SequenceMatcher(None, cand, variant).ratio()
                    if len(variant) < 5 and r < 1.0:
                        continue
                    score = r + 0.01 * size  # prefer longer matches
                    if r >= 0.84 and score > best[0]:
                        best = (score, dish)
    stated = [INGREDIENT_WORDS[w] for w in toks if w in INGREDIENT_WORDS]
    stated = list(dict.fromkeys(stated))
    if best[1]:
        return best[1], list(kb[best[1]][0]), stated, min(1.0, best[0])
    m = re.search(r"\b(?:ate|had|eaten|ordered|tried|having|eating)\s+(?:a|an|the|some|my)?\s*"
                  r"([a-z][a-z ]{2,28}?)(?=\s+(?:at|from|in|yesterday|today|last|and|which|but|near)\b|[,.]|$)", text.lower())
    if m and not extract_symptoms(m.group(1)) and not re.search(EAT_VERBS, m.group(1)):
        cand = m.group(1).strip()
        if cand not in {"it", "food", "something", "dinner", "lunch", "breakfast", "there"}:
            return cand, [], stated, 0.45
    return None, [], stated, 0.0


def extract_severity_cues(text: str) -> dict:
    t = text.lower()
    return {
        "hospital": bool(re.search(r"hospital\w*|admitted|emergency|\bicu\b|\ber\b|iv (?:drip|fluids?)|\bdrip\b|saline", t)),
        "strong": bool(re.search(r"severe|terrible|unbearable|worst|extreme|serious", t)),
        "mild": bool(re.search(r"\bmild\b|slight\w*|a little|bit of", t)),
    }


def extract_num_affected(text: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,3}|two|three|four|five|six)\s+(?:people|persons|of us|friends|family members|colleagues|students)", text.lower())
    if m:
        v = m.group(1)
        return int(v) if v.isdigit() else NUM_WORDS[v]
    return None


_WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_PART = {"breakfast": 9, "morning": 9, "noon": 13, "lunch": 13, "afternoon": 15, "evening": 19, "dinner": 20, "night": 21}


def _parse_time_clause(clause: str, now: datetime) -> Optional[datetime]:
    t = clause.lower()
    m = re.search(r"\b(\d+|an?|one|two|three|four|five|six|half an?)\s*(minutes?|mins?|hours?|hrs?|days?)\s+(?:back|ago)", t)
    if m:
        raw = m.group(1)
        n = int(raw) if raw.isdigit() else NUM_WORDS.get(raw.split()[0], 1)
        unit = m.group(2)
        if raw.startswith("half"):
            return now - timedelta(minutes=30)
        return now - (timedelta(minutes=n) if unit.startswith("min") else timedelta(hours=n) if unit[0] == "h" else timedelta(days=n))
    day = None
    if "day before yesterday" in t:
        day = -2
    elif "last night" in t:
        day, t = -1, t + " night"
    elif "yesterday" in t:
        day = -1
    elif re.search(r"\b(today|this (?:morning|afternoon|evening)|tonight)\b", t):
        day = 0
    else:
        for i, wd in enumerate(_WD):
            if re.search(rf"\b{wd}\b", t):
                day = -(((now.weekday() - i) % 7) or 7)
                break
    hm = re.search(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\bat\s+(\d{1,2}):(\d{2})\b", t)
    hour, minute = None, 0
    if hm:
        if hm.group(3):
            hour = int(hm.group(1)) % 12 + (12 if hm.group(3) == "pm" else 0)
            minute = int(hm.group(2) or 0)
        else:
            hour, minute = int(hm.group(4)), int(hm.group(5))
    if hour is None:
        for w, h in _PART.items():
            if re.search(rf"\b{w}\b", t):
                hour = h
                break
    if day is None and hour is None:
        return None
    if day is None:  # explicit clock time, no date -> most recent occurrence
        dt = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return dt - timedelta(days=1) if dt > now else dt
    if hour is None:
        hour = 12
    return (now + timedelta(days=day)).replace(hour=hour, minute=minute, second=0, microsecond=0)


def extract_consumed_at(text: str, now: datetime) -> Optional[datetime]:
    """Only reads times attached to *eating* clauses, so 'started vomiting 3 hours
    ago' is not mistaken for the meal time. Returns None when not stated."""
    onset = r"\b(?:started|began|got sick|felt|feeling)\b"
    for sent in re.split(r"[.;!?\n]", text):
        if not re.search(EAT_VERBS, sent.lower()):
            continue
        parts = re.split(r",|\b(?:and|but|then|later|after that|since|before)\b", sent, flags=re.I)
        neutral = [not re.search(EAT_VERBS, p.lower()) and not extract_symptoms(p)
                   and not re.search(onset, p.lower()) for p in parts]
        for i, p in enumerate(parts):
            if re.search(EAT_VERBS, p.lower()) and not extract_symptoms(p):
                for cand in (p, *(parts[j] for j in (i - 1, i + 1) if 0 <= j < len(parts) and neutral[j])):
                    dt = _parse_time_clause(cand, now)
                    if dt:
                        return dt
    return None


# --------------------------------------------------------------------------
# Complaint state + parser
# --------------------------------------------------------------------------
class Complaint:
    def __init__(self):
        self.dish = self.restaurant_name = self.location = self.registration_id = None
        self.ingredients: dict = {}  # name -> confidence
        self.symptoms: list = []
        self.consumed_at: Optional[datetime] = None
        self.num_affected: Optional[int] = None
        self.hospital = self.strong = self.mild = False
        self.conf = {"dish": 0.0, "restaurant": 0.0}
        self.ambiguous: list = []  # restaurant records awaiting location
        self.tier = None
        self.llm_used = False

    @property
    def missing(self) -> list:
        return [s for s in REQUIRED_SLOTS if not getattr(self, s)]

    def severity(self) -> float:
        p = 1.0
        for s in self.symptoms:
            p *= 1 - 0.7 * SYMPTOM_WEIGHT.get(s, .2)
        sev = 1 - p
        sev += 0.1 * self.strong - 0.1 * self.mild + (0.05 if (self.num_affected or 0) > 1 else 0)
        if self.hospital:
            sev = max(sev + 0.25, 0.7)
        return round(min(1.0, max(0.0, sev)), 3)

    def confidence(self) -> float:
        c = (0.3 * self.conf["dish"] + 0.3 * self.conf["restaurant"] + 0.15 * bool(self.location)
             + 0.25 * min(1.0, len(self.symptoms) / 2))
        return round(min(1.0, c), 3)

    def to_json(self, reported_at: datetime) -> dict:
        sev = self.severity()
        out = {
            "restaurant_name": self.restaurant_name, "location": self.location,
            "registration_id": self.registration_id, "dish": self.dish,
            # GraphBuilder contract: list of {name, confidence}; confidence gates dish->ingredient edges
            "inferred_ingredients": [{"name": n, "confidence": round(v, 2)} for n, v in self.ingredients.items()],
            "symptoms": self.symptoms,
            # GraphBuilder/GNN contract: integer 1-10 (features use severity/10); 0-1 score kept alongside
            "severity": max(1, min(10, round(1 + 9 * sev))), "severity_score": sev,
            "severity_label": "mild" if sev < .35 else "moderate" if sev < .65 else "severe",
            "confidence": self.confidence(), "nlp_method": "rules+llm" if self.llm_used else "rules",
            "reported_at": reported_at.isoformat(timespec="seconds"),
        }
        if self.tier is not None:
            out["registration_tier"] = int(self.tier)
        if self.consumed_at:
            out["consumed_at"] = self.consumed_at.isoformat(timespec="seconds")
        if self.num_affected:
            out["num_affected"] = self.num_affected
        return out


class ComplaintParser:
    def __init__(self, registry: Optional[RegistryIndex] = None, llm=None):
        self.registry = registry or RegistryIndex()
        self.llm = llm  # optional LLMExtractor (llm_extractor.py); duck-typed: .extract(text) -> dict|None

    # -- LLM fallback ---------------------------------------------------------
    def _llm_fill(self, c: Complaint, text: str) -> None:
        """Ask the local LLM only for what the rules missed; never overwrite rule results."""
        try:
            out = self.llm.extract(text)
        except Exception:
            out = None
        if not out:
            return
        used = False
        if not c.dish and out.get("dish"):
            c.dish, c.conf["dish"], used = out["dish"], 0.5, True
            for n in self.registry.db_dishes.get(norm(c.dish), []):
                c.ingredients[n] = max(c.ingredients.get(n, 0), 0.6)
        if not c.restaurant_name and out.get("restaurant_name"):
            rec, sc, amb = self.registry.resolve(out["restaurant_name"], c.location)
            c.restaurant_name = rec["name"] if rec else (amb[0]["name"] if amb else out["restaurant_name"])
            c.conf["restaurant"], c.ambiguous, used = (sc if (rec or amb) else 0.4), amb, True
            c.registration_id = rec.get("registration_id") if rec else None
            c.tier = rec.get("tier") if rec else None
            if rec and not c.location and rec.get("location"):
                c.location = rec["location"]
        if not c.location and out.get("location"):
            c.location, used = out["location"], True
        for sym in out.get("symptoms", []):
            if sym not in c.symptoms:
                c.symptoms.append(sym); used = True
        for n in out.get("ingredients", []):
            if n not in c.ingredients:
                c.ingredients[n] = 0.5; used = True
        c.llm_used |= used

    # -- location -----------------------------------------------------------
    def _location(self, text: str, exclude: str = "") -> Optional[str]:
        n = " " + norm(text) + " "
        ex = norm(exclude)
        for loc in self.registry.localities:
            if loc == "pune" or not loc:
                continue
            if f" {loc} " in n and loc not in ex:
                return loc.title()
        bad = set(_WD) | {"i", "yesterday", "today", "hotel", "restaurant"}
        for m in re.finditer(r"\b(?:in|near|around|at|from)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", text):
            cand = norm(m.group(1))
            if cand in bad or cand in ex or cand.split()[0] in GENERIC_NAME_WORDS or (ex and cand.split()[0] in ex.split()):
                continue
            return m.group(1)
        return None

    # -- restaurant ---------------------------------------------------------
    def _restaurant(self, text: str, c: Complaint, location: Optional[str]):
        reg = self.registry
        m = re.search(r"\b(\d{14}|FSSAI-[A-Z]-\d+)\b", text, re.I)
        if m and (m.group(1) in reg.by_id or m.group(1).upper() in reg.by_id):
            rec = reg.by_id.get(m.group(1)) or reg.by_id[m.group(1).upper()]
            return rec["name"], rec, 1.0, []
        score, hits = reg.find_in_text(text)
        if hits:
            rec, sc, amb = reg._pick(hits, score, location)
            return (rec["name"] if rec else hits[0]["name"]), rec, sc, amb
        raw = None
        m = re.search(rf"\b(?:at|from|in)\s+((?:the\s+)?(?:[\w'&.-]+\s+){{0,3}}(?:{NAME_TRIGGER}))\b", text, re.I) or \
            re.search(rf"\b((?:{NAME_TRIGGER})\s+[\w'&-]+(?:\s+[\w'&-]+)?)", text, re.I) or \
            re.search(r"\b(?:ate|had|ordered|eaten|dined)\b[^.]*?\b(?:at|from)\s+(?:the\s+)?([A-Z][\w'&.-]*(?:\s+[A-Z][\w'&.-]*){0,3})", text)
        if m:
            raw = re.sub(r"^(?:the)\s+", "", m.group(1).strip(), flags=re.I)
        if not raw:
            return None, None, 0.0, []
        rec, sc, amb = reg.resolve(raw, location)
        if rec or amb:
            return (rec["name"] if rec else amb[0]["name"]), rec, sc, amb
        return raw.title() if raw.islower() else raw, None, 0.4, []

    # -- main ---------------------------------------------------------------
    def update(self, c: Complaint, text: str, now: datetime, expected: Optional[list] = None) -> Complaint:
        """Merge information from one user message into the complaint state."""
        name, rec, rconf, amb = self._restaurant(text, c, c.location)
        loc = self._location(text, exclude=name or c.restaurant_name or "")
        if loc and (amb or (name and rec is None)):  # location may disambiguate / resolve the restaurant
            name, rec, rconf, amb = self._restaurant(text, c, loc)
        # keep restaurant-name words ("Burger Barn", "Misal House") from being read as dishes
        name_toks = norm(name).split() if name else []
        dish_text = " ".join(w for w in text.split()
                             if not any(SequenceMatcher(None, norm(w), t).ratio() >= .8 for t in name_toks if norm(w)))
        db_dishes = self.registry.db_dishes
        dish, inferred, stated, dconf = extract_dish(dish_text, db_dishes)

        # single-slot answers ("Kothrud", "Hotel Sagar", "vada pav")
        if expected and len(expected) == 1:
            bare = re.sub(r"^(?:it was|it's|its|i had|i ate|at|in|from|near)\s+", "", text.strip(), flags=re.I).strip(" .!")
            if expected[0] == "location" and not loc and 0 < len(bare.split()) <= 4:
                loc = bare.title()
            elif expected[0] == "restaurant_name" and not name and 0 < len(bare.split()) <= 6:
                rec2, sc2, amb2 = self.registry.resolve(bare, loc or c.location)
                name, rec, rconf, amb = (rec2["name"] if rec2 else bare.title()), rec2, (sc2 if rec2 else 0.4), amb2
            elif expected[0] == "dish" and not dish and 0 < len(bare.split()) <= 5:
                dish, dconf = bare.lower(), 0.4

        if dish and (not c.dish or dconf >= c.conf["dish"]):
            if dish != c.dish:
                c.ingredients = {}  # new dish -> drop ingredients inferred from the old one
            c.dish, c.conf["dish"] = dish, dconf
            base = 0.9 if norm(dish) in db_dishes else 0.65  # DB-linked dishes are better grounded
            for n in inferred:
                c.ingredients[n] = max(c.ingredients.get(n, 0), round(base * min(1.0, .6 + .4 * dconf), 2))
        for n in stated:
            c.ingredients[n] = 1.0  # user said it explicitly
        if loc and (not c.location or (expected and "location" in expected)):
            c.location = loc
        if name and (not c.restaurant_name or rconf >= c.conf["restaurant"] or (expected and "restaurant_name" in expected)):
            c.restaurant_name, c.conf["restaurant"] = name, rconf
            c.ambiguous = amb
            stated_id = re.search(r"\b(?:\d{14}|FSSAI-[A-Z]-\d+)\b", text, re.I)
            c.registration_id = rec.get("registration_id") if rec else (stated_id.group(0) if stated_id else None)
            c.tier = rec.get("tier") if rec else None
            if rec and not c.location and rec.get("location"):
                c.location = rec["location"]  # unambiguous registry match
        # location arrived later and disambiguates a chain
        if c.ambiguous and c.location:
            rec, sc, amb = self.registry._pick(c.ambiguous, c.conf["restaurant"], c.location)
            if rec:
                c.registration_id, c.tier, c.ambiguous = rec.get("registration_id"), rec.get("tier"), []

        for s in extract_symptoms(text):
            if s not in c.symptoms:
                c.symptoms.append(s)
        cues = extract_severity_cues(text)
        c.hospital |= cues["hospital"]; c.strong |= cues["strong"]; c.mild |= cues["mild"]
        c.num_affected = extract_num_affected(text) or c.num_affected
        c.consumed_at = extract_consumed_at(text, now) or c.consumed_at
        if self.llm and (c.missing or not c.symptoms):
            self._llm_fill(c, text)
        return c


# --------------------------------------------------------------------------
# Dialogue manager
# --------------------------------------------------------------------------
class ChatSession:
    """One user conversation. Call handle(message) per turn."""

    def __init__(self, registry: Optional[RegistryIndex] = None, now_fn: Callable[[], datetime] = lambda: datetime.now().astimezone(),
                 llm=None):
        self.parser = ComplaintParser(registry, llm)
        self.now_fn = now_fn
        self.complaint = Complaint()
        self.expected: list = []
        self.turns = 0

    @staticmethod
    def greeting() -> str:
        return GREETING

    def _question(self, missing: list, c: Complaint) -> str:
        if c.ambiguous and "location" in missing:
            locs = ", ".join(sorted({r.get("location", "?") for r in c.ambiguous}))
            return (f"{c.restaurant_name} has more than one outlet ({locs}). Which area was the one you visited?")
        asks = {"dish": "what dish you ate", "restaurant_name": "the name of the restaurant",
                "location": "where the restaurant is located (area or locality)"}
        parts = [asks[m] for m in missing]
        s = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        return f"Thanks. Could you tell me {s}?"

    def handle(self, message: str) -> dict:
        now = self.now_fn()
        self.turns += 1
        msg = (message or "").strip()
        if re.fullmatch(r"(?:reset|restart|new complaint|start over)", msg.lower()):
            self.__init__(self.parser.registry, self.now_fn, self.parser.llm)
            return self._resp("Okay, starting fresh. " + GREETING, False)
        before = (self.complaint.dish, self.complaint.restaurant_name, self.complaint.location, tuple(self.complaint.symptoms))
        self.parser.update(self.complaint, msg, now, expected=self.expected or None)
        c = self.complaint
        after = (c.dish, c.restaurant_name, c.location, tuple(c.symptoms))

        if before == after and not c.dish and not c.restaurant_name and not c.symptoms:
            return self._resp("I'm sorry to hear you may be unwell. Please tell me what you ate, where you ate it, "
                              "and the symptoms you've had.", False)
        missing = c.missing
        if c.ambiguous and "location" not in missing:
            missing = ["location"]
        if missing:
            self.expected = missing
            return self._resp(self._question(missing, c), False)

        self.expected = []
        out = c.to_json(now)
        reply = (f"Thank you. I've recorded your complaint about {c.dish} at {c.restaurant_name} ({c.location})"
                 + (f" with symptoms: {', '.join(s.replace('_', ' ') for s in c.symptoms)}." if c.symptoms else ".")
                 + (" Please seek medical care if symptoms worsen." if out["severity"] >= .65 else ""))
        self.complaint = Complaint()  # next message starts a new complaint
        return self._resp(reply, True, out)

    def _resp(self, reply, ready, complaint=None) -> dict:
        c = self.complaint
        return {"reply": reply, "complaint_ready": ready, "missing": [] if ready else list(self.expected or c.missing),
                "complaint": complaint if ready else c.to_json(self.now_fn())}


def parse_complaint(text: str, registry: Optional[RegistryIndex] = None, now: Optional[datetime] = None, llm=None) -> dict:
    """One-shot helper: parse a single message into a (possibly incomplete) complaint JSON."""
    now = now or datetime.now().astimezone()
    p = ComplaintParser(registry, llm)
    c = p.update(Complaint(), text, now)
    out = c.to_json(now)
    out["missing"] = c.missing
    return out


if __name__ == "__main__":  # tiny CLI for manual testing
    s = ChatSession()
    print("Bot:", s.greeting())
    while True:
        try:
            r = s.handle(input("You: "))
        except (EOFError, KeyboardInterrupt):
            break
        print("Bot:", r["reply"])
        if r["complaint_ready"]:
            print(json.dumps(r["complaint"], indent=2))
