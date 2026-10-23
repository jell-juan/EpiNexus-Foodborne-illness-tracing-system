"""Build an assumed heterogeneous supply graph from NLP complaint JSON."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from datetime import datetime, timezone
import json
import math
import os
import threading

from link_prior import bayesian_edge_probability, tier_path_probability
from sample_db import load_sample_database


@dataclass
class AssumedGraph:
    nodes: list[dict]
    edges: list[dict]
    complaint: dict
    candidate_ids: list[str]
    features: list[list[float]]
    edge_index: list[tuple[int, int, str, float]]


class GraphBuilder:
    """Creates request graphs; verified links are persisted as invoice/licence evidence."""
    def __init__(self, verified_edges_path: str = "verified_edges.json", nodes=None, edges=None):
        db_nodes, db_edges = load_sample_database()
        self.nodes = nodes if nodes is not None else db_nodes
        self.edges = edges if edges is not None else db_edges
        self.verified_edges_path = verified_edges_path
        self._lock = threading.RLock()
        self._load_verified_edges()

    def _load_verified_edges(self):
        if os.path.exists(self.verified_edges_path):
            try:
                with open(self.verified_edges_path, encoding="utf-8") as handle:
                    saved = json.load(handle)
                self.edges.extend(e for e in saved if e not in self.edges)
            except (OSError, ValueError):
                pass

    @staticmethod
    def _norm(value):
        return " ".join(str(value or "").casefold().split())

    def _match(self, name, location):
        candidates = [n for n in self.nodes if n["type"] == "restaurant"]
        best, score = None, 0.0
        for node in candidates:
            ns = SequenceMatcher(None, self._norm(name), self._norm(node.get("name"))).ratio()
            ls = SequenceMatcher(None, self._norm(location), self._norm(node.get("location"))).ratio() if location else 0.5
            combined = .75 * ns + .25 * ls
            if combined > score:
                best, score = node, combined
        return best if score >= .58 else None

    @staticmethod
    def _inspection_risk(node, now=None):
        inspection = node.get("inspection", {})
        if not inspection.get("date"):
            return 0.0
        try:
            inspected = datetime.fromisoformat(inspection["date"]).replace(tzinfo=timezone.utc)
            now = now or datetime.now(timezone.utc)
            age_days = max(0.0, (now - inspected).total_seconds() / 86400)
        except (TypeError, ValueError):
            return 0.0
        grade = str(inspection.get("grade", "B")).upper()
        score = {"A": 92, "B": 78, "C": 60, "D": 40}.get(grade, 70)
        # CIR-style historical component: α(100-S) exp(-λt), scaled to [0,1].
        historical = .8 * (100 - score) * math.exp(-.012 * age_days) / 100
        live = .06 * len(inspection.get("non_compliance_items", [])) + (.08 if inspection.get("improvement_notice") else 0)
        return min(1.0, max(0.0, historical + live))

    def add_verified_edge(self, source_id, supplier_id, invoice_id, supplier_licence, relation="buys_from"):
        if not invoice_id or not supplier_licence:
            raise ValueError("Verified supplier edges require invoice_id and supplier_licence.")
        with self._lock:
            ids = {n["id"] for n in self.nodes}
            if source_id not in ids or supplier_id not in ids:
                raise KeyError("Both edge endpoints must exist in the graph database.")
            target = next(n for n in self.nodes if n["id"] == supplier_id)
            if target.get("registration_id") != supplier_licence:
                raise ValueError("supplier_licence must match the supplier node registration_id.")
            edge = {"source": source_id, "target": supplier_id, "relation": relation, "verified": True,
                    "invoice_id": str(invoice_id), "supplier_licence": str(supplier_licence), "verified_at": datetime.now(timezone.utc).isoformat()}
            self.edges = [e for e in self.edges if not (e["source"] == source_id and e["target"] == supplier_id and e.get("relation") == relation)]
            self.edges.append(edge)
            os.makedirs(os.path.dirname(os.path.abspath(self.verified_edges_path)), exist_ok=True)
            tmp = self.verified_edges_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump([e for e in self.edges if e.get("verified") and e.get("invoice_id")], handle, indent=2)
            os.replace(tmp, self.verified_edges_path)
            return dict(edge)

    def build(self, complaint_json: dict) -> AssumedGraph:
        if not isinstance(complaint_json, dict):
            raise TypeError("complaint_json must be a JSON object/dict.")
        nodes = [dict(n) for n in self.nodes]
        edges = [dict(e) for e in self.edges]
        restaurant = self._match(complaint_json.get("restaurant_name"), complaint_json.get("location"))
        if restaurant is None:
            restaurant = {"id": "query_restaurant", "type": "restaurant", "name": complaint_json.get("restaurant_name") or "Unknown restaurant",
                          "location": complaint_json.get("location") or "Unknown", "registration_id": complaint_json.get("registration_id"),
                          "tier": int(complaint_json.get("registration_tier", 0))}
            nodes.append(restaurant)
        complaint = {"id": "complaint_query", "type": "complaint", **complaint_json}
        nodes.append(complaint)
        by_id = {n["id"]: n for n in nodes}
        # Match dish or add a request-specific node; connect extracted ingredients.
        dish_name = complaint_json.get("dish") or "Unknown dish"
        dish = next((n for n in nodes if n["type"] == "dish" and self._norm(n["name"]) == self._norm(dish_name)), None)
        if dish is None:
            dish = {"id": "query_dish", "type": "dish", "name": dish_name}
            nodes.append(dish); by_id[dish["id"]] = dish
        edges.extend([{"source": restaurant["id"], "target": dish["id"], "relation": "serves", "verified": False, "dynamic": True},
                      {"source": "complaint_query", "target": restaurant["id"], "relation": "reports_at", "verified": False},
                      {"source": "complaint_query", "target": dish["id"], "relation": "reports_dish", "verified": False}])
        extracted = complaint_json.get("inferred_ingredients", []) or []
        ingredient_ids = []
        for item in extracted:
            name = item.get("name", "") if isinstance(item, dict) else str(item)
            confidence = float(item.get("confidence", 1.0)) if isinstance(item, dict) else 1.0
            ingredient = next((n for n in nodes if n["type"] == "ingredient" and self._norm(n["name"]) == self._norm(name)), None)
            if ingredient is None:
                ingredient = {"id": "ingredient_" + str(len(ingredient_ids)), "type": "ingredient", "name": name}
                nodes.append(ingredient); by_id[ingredient["id"]] = ingredient
            ingredient_ids.append(ingredient["id"])
            # Dish gate: weak NLP confidence lowers inferred edge confidence.
            prior = tier_path_probability("dish", 0, "ingredient", 0)
            p = prior * max(0.0, min(1.0, confidence))
            edges.append({"source": dish["id"], "target": ingredient["id"], "relation": "contains", "verified": False, "dynamic": True, "probability": p})
            edges.append({"source": "complaint_query", "target": ingredient["id"], "relation": "mentions_ingredient", "verified": False, "dynamic": True, "probability": p})
        # Model candidates are possible contamination sources only.
        candidate_ids = [n["id"] for n in nodes if n["type"] in {"restaurant", "distributor", "farm"}]
        type_id = {"restaurant": 0, "dish": 1, "ingredient": 2, "distributor": 3, "farm": 4, "complaint": 5}
        features = []
        for node in nodes:
            ti = int(node.get("tier", 0))
            features.append([float(type_id.get(node["type"], 0)), float(ti), self._inspection_risk(node),
                             float(node["id"] == restaurant["id"]), float(node["id"] == dish["id"]),
                             float(node["id"] in ingredient_ids), float(complaint_json.get("severity", 0) or 0) / 10,
                             float(len(complaint_json.get("symptoms", []) or [])) / 5])
        index = {n["id"]: i for i, n in enumerate(nodes)}
        indexed_edges = []
        for edge in edges:
            if edge["source"] not in index or edge["target"] not in index:
                continue
            prob = float(edge.get("probability", bayesian_edge_probability(by_id.get(edge["source"], {}), by_id.get(edge["target"], {}), edge)))
            indexed_edges.append((
                index[edge["source"]],
                index[edge["target"]],
                edge.get("relation", "related"),
                prob,))
        return AssumedGraph(nodes, edges, complaint, candidate_ids, features, indexed_edges)