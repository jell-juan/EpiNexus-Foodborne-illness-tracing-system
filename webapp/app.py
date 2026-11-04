"""EpiNexus web service: Flask routes around the trained GNNModel.

Run from the repository root:
    python webapp/app.py
then open http://127.0.0.1:5050
"""
from __future__ import annotations

import os
import re
import secrets
import sys
import threading

from flask import Flask, jsonify, render_template, request, session

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
from dotenv import load_dotenv
load_dotenv(os.path.join(REPO, ".env"))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from gnn_model import GNNModel  # noqa: E402
from link_prior import bayesian_edge_probability  # noqa: E402
from llm_chat import LLMChatSession, LLMUnavailable, backend_from_env  # noqa: E402
from nlp_complaint import load_registry_from_sample_db  # noqa: E402
from chat_api import extract_bill_image  # noqa: E402
import auth  # noqa: E402
from auth import admin_required, current_user, login_required  # noqa: E402

CHECKPOINT = os.environ.get("EPINEXUS_CHECKPOINT", os.path.join(REPO, "Trained Model", "gnn_checkpoint.pt"))
VERIFIED_EDGES = os.environ.get("EPINEXUS_VERIFIED_EDGES", os.path.join(REPO, "verified_edges.json"))
RESULTS = os.environ.get("EPINEXUS_RESULTS", os.path.join(REPO, "complaint_probability_maps.json"))

model = GNNModel(checkpoint_path=CHECKPOINT, verified_edges_path=VERIFIED_EDGES, results_path=RESULTS)


def _drop_superseded_edges():
    """After a restart, an invoice-verified edge replaces its old inferred copy from sample_db."""
    verified = {(e["source"], e["target"], e.get("relation")) for e in model.builder.edges if e.get("verified") and e.get("invoice_id")}
    model.builder.edges = [e for e in model.builder.edges
                           if e.get("verified") or (e["source"], e["target"], e.get("relation")) not in verified]


_drop_superseded_edges()
registry = load_registry_from_sample_db()   # teammate's RegistryIndex over sample_db (RAG for the LLM)
llm = backend_from_env(REPO)
chat_sessions = {}                           # chat id -> LLMChatSession
chat_lock = threading.Lock()


def _warm_up_llm():
    ok, _ = llm.status()
    if ok:
        try:
            llm.load()
            print(f"[EpiNexus] Chat model ready: {llm.label} via {llm.name}")
        except Exception as exc:  # reported through /api/meta and /api/chat
            print(f"[EpiNexus] Chat model failed to load: {exc}")


threading.Thread(target=_warm_up_llm, daemon=True).start()
lock = threading.Lock()

def _secret_key():
    """Keep the session key on disk so people stay signed in across restarts."""
    if os.environ.get("EPINEXUS_SECRET_KEY"):
        return os.environ["EPINEXUS_SECRET_KEY"]
    path = os.path.join(HERE, ".secret_key")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        key = secrets.token_hex(32)
        with open(path, "w", encoding="utf-8") as f:
            f.write(key)
        return key


app = Flask(__name__)
app.secret_key = _secret_key()
app.config.update(JSON_SORT_KEYS=False, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
app.register_blueprint(auth.bp)


@app.errorhandler(Exception)
def _api_error(exc):
    """Return readable JSON for unexpected API errors and print the traceback in the terminal."""
    from werkzeug.exceptions import HTTPException
    if isinstance(exc, HTTPException):
        return exc
    app.logger.exception("Unhandled error on %s", request.path)
    if request.path.startswith("/api/"):
        return jsonify(error=f"Server error: {type(exc).__name__}: {exc}. Check the terminal running app.py."), 500
    raise exc

SOURCE_TYPES = {"restaurant", "distributor", "farm"}


# ---------------------------------------------------------------- helpers
def nodes_by_id():
    return {n["id"]: n for n in model.builder.nodes}


def describe(node_id, prob=None, lookup=None):
    lookup = lookup or nodes_by_id()
    n = lookup.get(node_id)
    if n is None:
        # Request-specific nodes created by GraphBuilder for unlisted venues.
        name = "Unlisted restaurant" if node_id == "query_restaurant" else node_id
        n = {"id": node_id, "type": "restaurant" if node_id == "query_restaurant" else "unknown", "name": name}
    out = {"id": node_id, "name": n.get("name", node_id), "type": n.get("type"), "location": n.get("location"),
           "registration_id": n.get("registration_id"), "tier": n.get("tier")}
    if prob is not None:
        out["probability"] = round(float(prob), 6)
    return out


def ranked(prob_map):
    lookup = nodes_by_id()
    rows = [describe(k, v, lookup) for k, v in prob_map.items()]
    return sorted(rows, key=lambda r: r["probability"], reverse=True)


def upstream_of(node_id):
    """Nodes reachable from node_id by following buys_from edges (restaurant → supplier → farm)."""
    adj = {}
    for e in model.builder.edges:
        if e.get("relation") == "buys_from":
            adj.setdefault(e["source"], []).append(e["target"])
    seen, stack = [], [node_id]
    while stack:
        cur = stack.pop()
        for t in adj.get(cur, []):
            if t not in seen:
                seen.append(t)
                stack.append(t)
    return seen


def downstream_restaurants(node_id):
    lookup = nodes_by_id()
    return [r for r in lookup.values() if r.get("type") == "restaurant" and node_id in upstream_of(r["id"])]


def edge_view(e, lookup):
    s, t = lookup.get(e["source"], {}), lookup.get(e["target"], {})
    return {
        "source": e["source"], "target": e["target"], "relation": e.get("relation", "related"),
        "source_name": s.get("name", e["source"]), "target_name": t.get("name", e["target"]),
        "verified": bool(e.get("verified")), "invoice_id": e.get("invoice_id"),
        "supplier_licence": e.get("supplier_licence"), "verified_at": e.get("verified_at"),
        "probability": round(bayesian_edge_probability(s, t, e), 4),
    }


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(ok=True, model_trained=bool(getattr(model, "_trained", False)),
                   checkpoint=os.path.relpath(CHECKPOINT, REPO))


@app.get("/api/meta")
def meta():
    lookup = nodes_by_id()
    return jsonify(
        restaurants=[{"name": n["name"], "location": n.get("location")} for n in lookup.values() if n["type"] == "restaurant"],
        dishes=[n["name"] for n in lookup.values() if n["type"] == "dish"],
        model_trained=bool(getattr(model, "_trained", False)),
        llm=llm_status(),
    )


def llm_status():
    ok, detail = llm.status()
    return {"ready": ok, "backend": llm.name, "model": llm.label, "detail": detail}


# ---------------------------------------------------------------- customer chatbot
def _session_chat():
    """One LLM conversation per signed-in browser session; idle ones are dropped after 2 hours."""
    import time
    import uuid
    from flask import session
    cid = session.get("chat_id")
    with chat_lock:
        for k in [k for k, v in chat_sessions.items() if time.time() - v.last_used > 7200]:
            chat_sessions.pop(k, None)
        if not cid or cid not in chat_sessions:
            cid = cid or uuid.uuid4().hex
            session["chat_id"] = cid
            chat_sessions[cid] = LLMChatSession(registry, llm)
        return chat_sessions[cid]


@app.post("/api/chat")
@login_required
def chat():
    bill_image = request.files.get("bill_image")
    if request.mimetype == "multipart/form-data":
        message = str(request.form.get("message") or "").strip()
    else:
        body = request.get_json(silent=True) or {}
        message = str(body.get("message") or "").strip()
    if not message and not bill_image:
        return jsonify(error="Type a message first."), 400
    ok, detail = llm.status()
    if not ok:
        return jsonify(error=f"The chatbot's language model isn't available: {detail}", llm=llm_status()), 503

    conv = _session_chat()
    if bill_image:
        try:
            bill = extract_bill_image(bill_image, registry=registry)
            reply = conv.seed_bill(bill)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except TimeoutError as exc:
            return jsonify(error=str(exc)), 504
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 503
        except Exception:
            app.logger.exception("Sarvam bill extraction failed")
            return jsonify(error="I couldn't read that bill. Please try another clear JPEG or PNG, or continue by text."), 502
        return jsonify(status="asking", reply=reply, missing=conv.missing,
                       bill={"restaurant_name": bill.get("restaurant_name"),
                             "ordered_items": bill.get("ordered_items"),
                             "consumed_at": bill.get("consumed_at")})
    try:
        turn = conv.handle(message)
    except LLMUnavailable as exc:
        return jsonify(error=str(exc), llm=llm_status()), 503
    if not turn["ready"]:
        return jsonify(status="asking", reply=turn["reply"], missing=turn["missing"])

    complaint = turn["complaint"]
    complaint["reported_by"] = current_user()["email"]
    try:
        with lock:
            probabilities = model.predict(complaint)  # GNN: complaint JSON -> source probability map
    except RuntimeError as exc:  # no trained checkpoint loaded
        return jsonify(error=str(exc)), 503
    conv.reset()  # the next message starts a new complaint
    return jsonify(status="filed", reply=turn["reply"], complaint=complaint, top_sources=ranked(probabilities)[:3])


@app.post("/api/chat/reset")
@login_required
def chat_reset():
    _session_chat().reset()
    return jsonify(ok=True)


@app.get("/api/llm/status")
def llm_status_route():
    return jsonify(llm_status())


# ---------------------------------------------------------------- admin data
@app.get("/api/admin/overview")
@admin_required
def overview():
    with lock:
        combined = model.get_combined_map()
        top = model.get_most_likely_source()
        recent = model.get_recent_complaints()
    rows = ranked(combined)
    most_likely = None
    if top:
        node_id = top["node"]["id"]
        lookup = nodes_by_id()
        supporting = sum(1 for r in recent if r.get("probabilities") and max(r["probabilities"], key=r["probabilities"].get) == node_id)
        most_likely = {
            **describe(node_id, top["probability"], lookup),
            "inspection": lookup.get(node_id, {}).get("inspection"),
            "violation_flag": round(model.builder._inspection_risk(lookup[node_id]), 4) if node_id in lookup else 0.0,
            "supplies_from": [describe(x, None, lookup) for x in upstream_of(node_id)],
            "serves_restaurants": [describe(r["id"], None, lookup) for r in downstream_restaurants(node_id)] if lookup.get(node_id, {}).get("type") != "restaurant" else [],
            "complaints_ranked_first": supporting,
        }
    return jsonify(
        complaints_24h=len(recent),
        combined=rows,
        most_likely=most_likely,
        model={"trained": bool(getattr(model, "_trained", False)), "checkpoint": os.path.relpath(CHECKPOINT, REPO)},
    )


@app.get("/api/admin/graph")
@admin_required
def graph():
    with lock:
        combined = model.get_combined_map()
    lookup = nodes_by_id()
    nodes = []
    for n in lookup.values():
        nodes.append({
            **describe(n["id"], combined.get(n["id"]), lookup),
            "inspection": n.get("inspection"),
            "violation_flag": round(model.builder._inspection_risk(n), 4),
            "candidate": n["type"] in SOURCE_TYPES,
        })
    edges = [edge_view(e, lookup) for e in model.builder.edges]
    return jsonify(nodes=nodes, edges=edges)


@app.get("/api/admin/node/<node_id>")
@admin_required
def node_detail(node_id):
    lookup = nodes_by_id()
    n = lookup.get(node_id)
    if n is None:
        return jsonify(error="No node with that ID."), 404
    with lock:
        combined = model.get_combined_map()
        recent = model.get_recent_complaints()
    complaints = []
    for r in recent:
        p = (r.get("probabilities") or {}).get(node_id)
        if p is not None:
            order = sorted(r["probabilities"], key=r["probabilities"].get, reverse=True)
            complaints.append({"timestamp": r["timestamp"], "complaint": r.get("complaint", {}),
                               "probability": p, "rank": order.index(node_id) + 1})
    complaints.sort(key=lambda c: c["probability"], reverse=True)
    return jsonify(
        node={**describe(node_id, combined.get(node_id), lookup), "inspection": n.get("inspection"),
              "violation_flag": round(model.builder._inspection_risk(n), 4)},
        outgoing=[edge_view(e, lookup) for e in model.builder.edges if e["source"] == node_id],
        incoming=[edge_view(e, lookup) for e in model.builder.edges if e["target"] == node_id],
        complaints=complaints[:20],
    )


@app.get("/api/admin/complaints")
@admin_required
def complaints():
    with lock:
        recent = model.get_recent_complaints()
    out = []
    for r in sorted(recent, key=lambda x: x.get("timestamp", ""), reverse=True):
        out.append({"timestamp": r.get("timestamp"), "complaint": r.get("complaint", {}),
                    "top_sources": ranked(r.get("probabilities") or {})[:3]})
    return jsonify(complaints=out)


@app.post("/api/admin/edges")
@admin_required
def add_edge():
    body = request.get_json(silent=True) or {}
    try:
        with lock:
            edge = model.add_verified_edge(
                body.get("source_id"), body.get("supplier_id"),
                (body.get("invoice_id") or "").strip(), (body.get("supplier_licence") or "").strip(),
                body.get("relation") or "buys_from",
            )
    except (ValueError, KeyError) as exc:
        msg = exc.args[0] if exc.args else str(exc)
        return jsonify(error=str(msg)), 400
    return jsonify(ok=True, edge=edge_view(edge, nodes_by_id()))


@app.post("/api/admin/clear-complaints")
@admin_required
def clear_complaints():
    with lock:
        model.tracker._write([])
    return jsonify(ok=True)


if __name__ == "__main__":
    ok, detail = llm.status()
    print(f"[EpiNexus] Chat model ({llm.name}): {'OK' if ok else detail}")
    if not getattr(model, "_trained", False):
        print(f"[EpiNexus] No checkpoint at {CHECKPOINT}. Train first: python gnn_model.py --epochs 30 --patience 6")
    port = int(os.environ.get("PORT", "5050"))  # 5000 is taken by AirPlay on macOS
    print(f"[EpiNexus] Open http://127.0.0.1:{port}")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
