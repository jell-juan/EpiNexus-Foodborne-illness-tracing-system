"""Knowledge-informed Bayesian edge priors and graph domain randomization."""
from __future__ import annotations

import random


def tier_path_probability(source_type: str, source_tier: int, target_type: str, target_tier: int) -> float:
    """P(edge | relation, registration tiers), with lower probability for implausible jumps."""
    if source_type == "restaurant" and target_type == "distributor":
        gap = target_tier - source_tier
        return { -2: .12, -1: .35, 0: .82, 1: .66, 2: .28 }.get(gap, .08)
    if source_type == "distributor" and target_type == "distributor":
        gap = target_tier - source_tier
        return { -2: .08, -1: .25, 0: .70, 1: .86, 2: .58 }.get(gap, .06)
    if source_type == "distributor" and target_type == "farm":
        return .82 if target_tier <= source_tier else .48
    if source_type == "dish" and target_type == "ingredient":
        return .90
    if source_type == "restaurant" and target_type == "dish":
        return .88
    return .05


def bayesian_edge_probability(source: dict, target: dict, observed: dict | None = None) -> float:
    """Posterior edge probability from a tier-conditioned prior and optional evidence."""
    prior = tier_path_probability(source.get("type", ""), int(source.get("tier", 0)), target.get("type", ""), int(target.get("tier", 0)))
    if observed and observed.get("verified"):
        return .995
    # Inspection traceability failures reduce confidence in inferred supply links.
    inspection = source.get("inspection", {})
    violations = [str(v).lower() for v in inspection.get("non_compliance_items", [])]
    likelihood_ratio = .55 if any("trace" in v or "supplier" in v for v in violations) else 1.0
    odds = prior / max(1e-8, 1.0 - prior) * likelihood_ratio
    return odds / (1.0 + odds)


def randomize_supply_edges(edges: list[dict], nodes_by_id: dict, rng: random.Random,
                           drop_probability: float = .15, spurious_probability: float = .08) -> list[dict]:
    """Perturb only unverified supply links; verified invoice edges are immutable evidence."""
    result = []
    for edge in edges:
        if edge.get("relation") == "buys_from" and not edge.get("verified") and rng.random() < drop_probability:
            continue
        result.append(dict(edge))
    candidates = [(a, b) for a in nodes_by_id.values() for b in nodes_by_id.values()
                  if (a.get("type"), b.get("type")) in {("restaurant", "distributor"), ("distributor", "distributor"), ("distributor", "farm")}
                  and a["id"] != b["id"]]
    existing = {(e["source"], e["target"]) for e in result}
    for a, b in candidates:
        if (a["id"], b["id"]) not in existing and rng.random() < spurious_probability:
            result.append({"source": a["id"], "target": b["id"], "relation": "buys_from", "verified": False, "domain_randomized": True})
    return result