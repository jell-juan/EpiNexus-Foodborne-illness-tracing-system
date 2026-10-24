import json
from datetime import datetime
from nlp_complaint import ChatSession, parse_complaint

NOW = datetime(2026, 10, 23, 14, 0)
def run(msgs):
    s = ChatSession(now_fn=lambda: NOW)
    for m in msgs:
        r = s.handle(m)
        print("You:", m); print("Bot:", r["reply"])
    print(json.dumps(r["complaint"], indent=1) if r["complaint_ready"] else "(incomplete)"); print("-"*50)
    return r

# 1 complete in one message, registry match, negation, time
r = run(["I ate chicken biryani at Hotel Sagar in Kothrud yesterday night, started vomiting 3 hours ago and have diarrhoea. No fever."])
c = r["complaint"]; assert c["registration_id"] == "11521012000123" and "fever" not in c["symptoms"] and 1 <= c["severity"] <= 10
assert c["consumed_at"] == "2026-10-22T21:00:00" and c["dish"] == "chicken biryani"
# 2 missing slots, slot filling over turns, chain disambiguation
r = run(["I got food poisoning, vomiting and fever", "vada pav", "Burger Barn", "Baner"])
assert r["complaint_ready"] and r["complaint"]["registration_id"] == "10020999000451"
# 3 typo + hospital
r = run(["had masla dosa from shree misal hous deccan, ended up in hospital with severe stomach pain and loose motions"])
assert r["complaint"]["severity"] >= .7 and r["complaint"]["registration_id"] == "21521012000777"
# 4 unknown restaurant, no time -> no consumed_at
r = run(["Ate paneer tikka at Blue Lagoon Cafe near Baner, felt nauseous and had a headache"])
assert "consumed_at" not in r["complaint"] and r["complaint"]["registration_id"] is None
print(parse_complaint("nothing useful", now=NOW))
print("ALL OK")
