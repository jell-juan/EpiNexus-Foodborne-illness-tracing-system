"""NLP -> GraphBuilder contract check (torch-free; mirrors what GNNModel.predict feeds in)."""
import os, tempfile
from datetime import datetime, timezone
from nlp_complaint import ChatSession, load_registry_from_sample_db
from graph_builder import GraphBuilder

NOW = datetime(2026, 10, 23, 14, 0, tzinfo=timezone.utc)
reg = load_registry_from_sample_db()
gb = GraphBuilder(os.path.join(tempfile.mkdtemp(), "v.json"))

def complaint(*msgs):
    s = ChatSession(reg, now_fn=lambda: NOW)
    for m in msgs: r = s.handle(m)
    assert r["complaint_ready"], r["reply"]
    return r["complaint"]

def check(c, rest_id, dish_id, ings):
    g = gb.build(c)
    ids = {n["id"] for n in g.nodes}
    assert rest_id in ids and "query_restaurant" not in ids, "restaurant not matched to DB node"
    assert "query_dish" not in ids if dish_id else True
    contains = {(g.nodes[a]["id"], g.nodes[b]["id"]) for a, b, rel, p in g.edge_index if rel == "contains"}
    for i in ings: assert (dish_id, i) in contains, (dish_id, i)
    assert all(0 <= f <= 1 for f in [x for row in g.features for x in row[6:]]), "feature out of range"
    return g

c1 = complaint("I ate Paneer curry at Green Bowl Cafe in Pune last night and I'm vomiting with fever")
g = check(c1, "rest_a", "dish_paneer", ["ing_paneer"])
print(c1)
c2 = complaint("Had garden salad at marigold dining pune, stomach pain and nausea")
check(c2, "rest_b", "dish_salad", ["ing_tomato", "ing_lettuce"])
c3 = complaint("ate chicken biryani at Blue Lagoon Cafe in Baner, diarrhoea")  # not in DB
g3 = gb.build(c3); print("unmatched restaurant ->", [n["id"] for n in g3.nodes if n["id"].startswith("query")])
print("INTEGRATION OK")
