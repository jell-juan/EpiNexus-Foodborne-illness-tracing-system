import json
from datetime import datetime, timezone
from nlp_complaint import ChatSession, parse_complaint, load_registry_from_sample_db
from llm_extractor import LLMExtractor, parse_llm_json, validate

NOW = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)
reg = load_registry_from_sample_db()

class FakeLlama:
    def __init__(self, reply): self.reply, self.calls = reply, 0
    def create_chat_completion(self, **kw):
        self.calls += 1
        return {"choices": [{"message": {"content": self.reply}}]}

def llm(reply): return LLMExtractor(llama=FakeLlama(reply))

# 1 rules miss an unusual dish/typo'd place; LLM fills it, grounded in the text
msg = "my tummy is wrecked after the khichdi at green bowl cafe pune"
base = parse_complaint(msg, reg, NOW)
assert "dish" in base["missing"] or base["dish"] is None
c = parse_complaint(msg, reg, NOW, llm=llm('Sure! {"dish":"khichdi","restaurant_name":null,"location":null,"symptoms":["abdominal_pain","not_a_symptom"],"ingredients":["rice"]}'))
assert c["dish"] == "khichdi" and c["nlp_method"] == "rules+llm" and "abdominal_pain" in c["symptoms"]
assert "not_a_symptom" not in c["symptoms"] and c["registration_id"] == "FSSAI-R-1001"

# 2 hallucinated names (not in the user's words) are rejected
v = validate({"dish": "lobster thermidor", "restaurant_name": "Ritz", "location": "Paris", "symptoms": "fever", "ingredients": "x"}, msg)
assert "dish" not in v and "restaurant_name" not in v and v["symptoms"] == [] and v["ingredients"] == []

# 3 bad / non-JSON output and exceptions never break the chatbot
assert parse_llm_json("no json here") is None and parse_llm_json("{bad json}") is None
c = parse_complaint(msg, reg, NOW, llm=llm("I cannot help"))
assert c["nlp_method"] == "rules"
class Boom:
    def create_chat_completion(self, **kw): raise RuntimeError("corrupt model")
ex = LLMExtractor(llama=Boom()); assert ex.extract("hi there") is None and not ex.available

# 4 LLM is NOT called when rules already got everything; never overrides rule results
fake = FakeLlama('{"dish":"pizza","restaurant_name":null,"location":null,"symptoms":[],"ingredients":[]}')
s = ChatSession(reg, now_fn=lambda: NOW, llm=LLMExtractor(llama=fake))
r = s.handle("I ate Paneer curry at Green Bowl Cafe in Pune last night, vomiting and fever")
assert r["complaint_ready"] and fake.calls == 0 and r["complaint"]["dish"] == "paneer curry" and r["complaint"]["nlp_method"] == "rules"

# 5 disabled when llama-cpp-python / model are absent (this sandbox)
assert LLMExtractor.from_env() is None
print("LLM FALLBACK OK")
