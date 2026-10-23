"""Small, replaceable example food-supply database for the GNN demo."""
from __future__ import annotations

from copy import deepcopy


REGISTRATION_TIERS = {"basic": 0, "state": 1, "central": 2}

# IDs are stable demo identifiers. Replace this module with a database adapter
# when real supplier/licence records are available.
SAMPLE_NODES = [
    {"id": "rest_a", "type": "restaurant", "name": "Green Bowl Cafe", "location": "Pune", "registration_id": "FSSAI-R-1001", "tier": 0, "inspection": {"date": "2026-09-28", "grade": "A", "non_compliance_items": [], "improvement_notice": False}},
    {"id": "rest_b", "type": "restaurant", "name": "Marigold Dining", "location": "Pune", "registration_id": "FSSAI-R-1002", "tier": 1, "inspection": {"date": "2026-08-20", "grade": "B", "non_compliance_items": ["cold storage"], "improvement_notice": True}},
    {"id": "rest_c", "type": "restaurant", "name": "Grand Meridian Hotel", "location": "Mumbai", "registration_id": "FSSAI-R-1003", "tier": 2, "inspection": {"date": "2026-07-01", "grade": "A", "non_compliance_items": [], "improvement_notice": False}},
    {"id": "dist_local", "type": "distributor", "name": "Deccan Fresh Supply", "location": "Pune", "registration_id": "FSSAI-D-2001", "tier": 0, "inspection": {"date": "2026-09-15", "grade": "B", "non_compliance_items": ["vehicle sanitation"], "improvement_notice": False}},
    {"id": "dist_regional", "type": "distributor", "name": "Western Harvest Foods", "location": "Maharashtra", "registration_id": "FSSAI-D-2002", "tier": 1, "inspection": {"date": "2026-08-10", "grade": "A", "non_compliance_items": [], "improvement_notice": False}},
    {"id": "dist_national", "type": "distributor", "name": "National Pantry Network", "location": "India", "registration_id": "FSSAI-D-2003", "tier": 2, "inspection": {"date": "2026-06-10", "grade": "C", "non_compliance_items": ["traceability", "cold storage"], "improvement_notice": True}},
    {"id": "farm_a", "type": "farm", "name": "Sahyadri Produce Farm", "location": "Nashik", "registration_id": "FSSAI-F-3001", "tier": 0},
    {"id": "farm_b", "type": "farm", "name": "Riverbend Dairy", "location": "Satara", "registration_id": "FSSAI-F-3002", "tier": 1},
    {"id": "dish_paneer", "type": "dish", "name": "Paneer curry"},
    {"id": "dish_salad", "type": "dish", "name": "Garden salad"},
    {"id": "ing_paneer", "type": "ingredient", "name": "paneer"},
    {"id": "ing_tomato", "type": "ingredient", "name": "tomato"},
    {"id": "ing_lettuce", "type": "ingredient", "name": "lettuce"},
]

# Supplier edges are invoice-derived examples and retain licence provenance.
SAMPLE_EDGES = [
    {"source": "rest_a", "target": "dist_local", "relation": "buys_from", "verified": True, "invoice_id": "INV-001", "supplier_licence": "FSSAI-D-2001"},
    {"source": "rest_b", "target": "dist_regional", "relation": "buys_from", "verified": True, "invoice_id": "INV-002", "supplier_licence": "FSSAI-D-2002"},
    {"source": "rest_c", "target": "dist_national", "relation": "buys_from", "verified": True, "invoice_id": "INV-003", "supplier_licence": "FSSAI-D-2003"},
    {"source": "dist_local", "target": "dist_regional", "relation": "buys_from", "verified": False},
    {"source": "dist_regional", "target": "farm_a", "relation": "buys_from", "verified": True, "invoice_id": "INV-004", "supplier_licence": "FSSAI-F-3001"},
    {"source": "dist_national", "target": "farm_b", "relation": "buys_from", "verified": True, "invoice_id": "INV-005", "supplier_licence": "FSSAI-F-3002"},
    {"source": "dish_paneer", "target": "ing_paneer", "relation": "contains", "verified": True},
    {"source": "dish_salad", "target": "ing_tomato", "relation": "contains", "verified": True},
    {"source": "dish_salad", "target": "ing_lettuce", "relation": "contains", "verified": True},
    {"source": "rest_a", "target": "dish_paneer", "relation": "serves", "verified": True},
    {"source": "rest_b", "target": "dish_paneer", "relation": "serves", "verified": True},
    {"source": "rest_c", "target": "dish_salad", "relation": "serves", "verified": True},
]


def load_sample_database():
    """Return fresh copies so request-specific graph edits cannot mutate globals."""
    return deepcopy(SAMPLE_NODES), deepcopy(SAMPLE_EDGES)