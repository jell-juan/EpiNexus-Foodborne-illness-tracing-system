# EpiNexus foodborne illness tracing prototype

This repository contains the heterogeneous graph model and supporting modules used by the Colab notebook. The current demo is self-contained and uses a small synthetic food-supply database; replace `sample_db.py` with verified local records before using it beyond a hackathon demonstration.

## Setup and training

Use Python 3.10 or later. Install the single third-party dependency:

```bash
python -m pip install -r requirements.txt
```

Train from the repository root:

```bash
python gnn_model.py --epochs 30 --patience 6
```

Training generates 1,024 randomized synthetic scenarios for training, 192 for validation, and 192 for held-out testing. It selects the checkpoint by validation loss, uses early stopping and `ReduceLROnPlateau`, and prints held-out loss, top-1 accuracy, top-3 accuracy, and macro-F1. The checkpoint is written to the relative path `Trained Model/gnn_checkpoint.pt` unless `--checkpoint` specifies another path. The directory is created automatically if needed.

The train/validation/test splits contain independently randomized scenarios, but share the same small example graph and source-node classes. Their metrics measure the prototype's synthetic task only; they are not real-world outbreak performance or calibrated contamination probabilities.

## Python API

```python
from gnn_model import GNNModel

api = GNNModel(checkpoint_path="Trained Model/gnn_checkpoint.pt")
probabilities = api.predict({
    "restaurant_name": "Green Bowl Cafe",
    "location": "Pune",
    "dish": "Paneer curry",
    "inferred_ingredients": [{"name": "paneer", "confidence": 0.9}],
    "symptoms": ["nausea"],
    "severity": 6,
})
```

`predict()` returns a softmax probability map over candidate restaurant, distributor, and farm nodes. The probabilities sum to 1 and are stored in the 24-hour results tracker. The class also provides `get_combined_map()`, `get_most_likely_source()`, `get_recent_complaints()`, and `add_verified_edge(...)` for use by a Flask service layer. This repository does not define Flask routes; the web application should wrap this class in its own service/API.

The supporting modules are `graph_builder.py` (assumed graph construction and invoice-verified edges), `link_prior.py` (tier-aware Bayesian supply-edge priors and domain randomization), `results_tracker.py` (JSON-backed 24-hour aggregation), and `sample_db.py` (replaceable demo records). File paths default to relative paths from the process working directory.
