"""Heterogeneous attention link-prediction model and Flask-friendly API.

Install: pip install torch. The implementation uses native PyTorch so it works
without a compiled PyG extension; each edge relation has its own attention and
message transforms. Run `python gnn_model.py` to train/save a synthetic demo.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import random
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from graph_builder import GraphBuilder
from link_prior import bayesian_edge_probability, randomize_supply_edges
from results_tracker import ResultsTracker
from sample_db import load_sample_database


RELATIONS = ["buys_from", "serves", "contains", "reports_at", "reports_dish", "mentions_ingredient", "related"]


class HeterogeneousAttentionLayer(nn.Module):
    """Relation-aware multi-head attention over a homogeneous tensorized heterograph."""
    def __init__(self, in_dim: int, out_dim: int, relations=RELATIONS, heads=2):
        super().__init__()
        self.relations = list(relations)
        self.heads = heads
        self.head_dim = out_dim // heads
        if out_dim % heads: raise ValueError("out_dim must be divisible by heads")
        self.query = nn.ModuleDict({r: nn.Linear(in_dim, out_dim, bias=False) for r in relations})
        self.key = nn.ModuleDict({r: nn.Linear(in_dim, out_dim, bias=False) for r in relations})
        self.value = nn.ModuleDict({r: nn.Linear(in_dim, out_dim, bias=False) for r in relations})
        self.out = nn.ModuleDict({r: nn.Linear(out_dim, out_dim, bias=False) for r in relations})
        self.residual = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, edge_index, node_count):
        messages = x.new_zeros((node_count, self.heads * self.head_dim))
        weights = x.new_zeros((node_count, 1))
        grouped = {}
        for src, dst, relation, prior in edge_index:
            if relation not in self.query: relation = "related"
            grouped.setdefault(relation, []).append((src, dst, prior))
        for relation, edges in grouped.items():
            src = torch.tensor([e[0] for e in edges], dtype=torch.long, device=x.device)
            dst = torch.tensor([e[1] for e in edges], dtype=torch.long, device=x.device)
            prior = torch.tensor([e[2] for e in edges], dtype=x.dtype, device=x.device).clamp(1e-5, 1.0)
            q = self.query[relation](x[dst]).view(-1, self.heads, self.head_dim)
            k = self.key[relation](x[src]).view(-1, self.heads, self.head_dim)
            v = self.value[relation](x[src]).view(-1, self.heads, self.head_dim)
            logits = (q * k).sum(-1) / math.sqrt(self.head_dim) + prior.log().unsqueeze(-1)
            alpha = torch.sigmoid(logits).mean(-1, keepdim=True)
            weighted = (v * alpha.unsqueeze(-1)).reshape(-1, self.heads * self.head_dim)
            messages.index_add_(0, dst, weighted)
            weights.index_add_(0, dst, alpha)
        aggregated = messages / weights.clamp_min(1.0)
        rel_out = sum(self.out[r](aggregated) for r in grouped) if grouped else aggregated
        return self.norm(self.residual(x) + F.gelu(rel_out))


class HeterogeneousAttentionNetwork(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=32, layers=2):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([HeterogeneousAttentionLayer(hidden_dim, hidden_dim) for _ in range(layers)])
        self.source_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, features, edge_index, candidate_indices):
        x = F.gelu(self.input(features))
        for layer in self.layers: x = layer(x, edge_index, len(x))
        logits = self.source_head(x).squeeze(-1)
        candidate_indices = torch.as_tensor(candidate_indices, dtype=torch.long, device=x.device)
        return logits[candidate_indices]


class GNNModel:
    """JSON in, normalized source-node probability map out; safe to wrap in Flask routes."""
    def __init__(self, checkpoint_path=os.path.join("Trained Model", "gnn_checkpoint.pt"), verified_edges_path="verified_edges.json",
                 results_path="complaint_probability_maps.json", device=None):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            # This network uses tiny graphs; a large OpenMP pool adds more overhead than work.
            torch.set_num_threads(1)
        self.builder = GraphBuilder(verified_edges_path)
        self.tracker = ResultsTracker(results_path)
        self.model = HeterogeneousAttentionNetwork().to(self.device)
        self._trained = False
        if os.path.exists(checkpoint_path): self.load(checkpoint_path)

    @staticmethod
    def _tensorize(graph):
        features = torch.tensor(graph.features, dtype=torch.float32)
        # normalize first fields while keeping the binary and complaint fields bounded
        features[:, 0] /= 5.0; features[:, 1] /= 2.0; features[:, 6:] = features[:, 6:].clamp(0, 1)
        return features

    def predict(self, complaint_json: dict[str, Any]) -> dict[str, float]:
        if not self._trained:
            raise RuntimeError("No trained checkpoint is loaded. Run `python gnn_model.py` or call train() before predict().")
        graph = self.builder.build(complaint_json)
        if not graph.candidate_ids: return {}
        node_index = {node["id"]: i for i, node in enumerate(graph.nodes)}
        candidate_indices = [node_index[node_id] for node_id in graph.candidate_ids]
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self._tensorize(graph).to(self.device), graph.edge_index, candidate_indices)
            probabilities = torch.softmax(logits, dim=0).cpu().tolist()
        probability_map = dict(zip(graph.candidate_ids, probabilities))
        self.tracker.add(probability_map, complaint=complaint_json)
        return probability_map

    def add_verified_edge(self, source_id, supplier_id, invoice_id, supplier_licence, relation="buys_from"):
        return self.builder.add_verified_edge(source_id, supplier_id, invoice_id, supplier_licence, relation)

    def get_combined_map(self):
        connectivity = {}
        for edge in self.builder.edges:
            connectivity[edge["source"]] = connectivity.get(edge["source"], 0) + 1
            connectivity[edge["target"]] = connectivity.get(edge["target"], 0) + 1
        return self.tracker.combined_map(connectivity)

    def get_most_likely_source(self):
        """Return the highest-ranked source node and its aggregated probability, or None."""
        probabilities = self.get_combined_map()
        if not probabilities: return None
        node_id = max(probabilities, key=probabilities.get)
        node = next((n for n in self.builder.nodes if n["id"] == node_id), {"id": node_id})
        return {"node": dict(node), "probability": probabilities[node_id]}

    def get_recent_complaints(self): return self.tracker.complaints_last_24h()

    def save(self, path=None):
        path = path or self.checkpoint_path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "input_dim": 8, "hidden_dim": 32}, path)

    def load(self, path=None):
        path = path or self.checkpoint_path
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
        self._trained = True
        return self

    def _make_synthetic_examples(self, db_nodes, db_edges, count, seed):
        """Create balanced, independently randomized outbreak scenarios with no label in features."""
        rng = random.Random(seed)
        nodes_by_id = {node["id"]: node for node in db_nodes}
        sources = [n for n in db_nodes if n["type"] in {"restaurant", "distributor", "farm"}]
        restaurants = [n for n in db_nodes if n["type"] == "restaurant"]
        true_adjacency = {}
        for edge in db_edges:
            if edge.get("relation") == "buys_from":
                true_adjacency.setdefault(edge["source"], set()).add(edge["target"])

        # For each venue find suppliers reachable in the assumed direction (restaurant -> upstream supplier).
        reachable_by_restaurant = {}
        for restaurant in restaurants:
            reachable = {restaurant["id"]}
            frontier = [restaurant["id"]]
            while frontier:
                current = frontier.pop()
                for target in true_adjacency.get(current, ()):
                    if target not in reachable:
                        reachable.add(target)
                        frontier.append(target)
            reachable_by_restaurant[restaurant["id"]] = reachable
        restaurants_by_source = {
            source["id"]: [r for r in restaurants if source["id"] in reachable_by_restaurant[r["id"]]]
            for source in sources
        }
        impossible = [sid for sid, venues in restaurants_by_source.items() if not venues]
        if impossible:
            raise ValueError(f"Synthetic DB sources have no connected complaint venue: {impossible}")

        examples = []
        # Round-robin labels make each split balanced instead of allowing an easy majority class.
        labels = [sources[i % len(sources)]["id"] for i in range(count)]
        rng.shuffle(labels)
        for source_id in labels:
            source = nodes_by_id[source_id]
            restaurant = rng.choice(restaurants_by_source[source_id])
            venue_dishes = [e["target"] for e in db_edges
                            if e.get("relation") == "serves" and e["source"] == restaurant["id"]]
            dish_id = rng.choice(venue_dishes) if venue_dishes else next(n["id"] for n in db_nodes if n["type"] == "dish")
            dish = nodes_by_id[dish_id]
            ingredient_ids = [e["target"] for e in db_edges
                              if e.get("relation") == "contains" and e["source"] == dish_id]
            if not ingredient_ids:
                ingredient_ids = [n["id"] for n in db_nodes if n["type"] == "ingredient"]
            ingredient = nodes_by_id[rng.choice(ingredient_ids)]

            # Randomized observations may omit uncertain links or add plausible spurious links.
            observed_edges = randomize_supply_edges(db_edges, nodes_by_id, rng,
                                                    drop_probability=.20, spurious_probability=.06)
            complaint = {
                "restaurant_name": restaurant["name"],
                "location": restaurant.get("location", "Unknown"),
                "dish": dish["name"],
                "inferred_ingredients": [{"name": ingredient["name"], "confidence": rng.uniform(.55, 1.0)}],
                "symptoms": rng.sample(["nausea", "vomiting", "diarrhea", "fever", "stomach pain"], k=rng.randint(1, 3)),
                "severity": rng.randint(1, 10),
            }
            graph = GraphBuilder(verified_edges_path="__training_no_persist__",
                                 nodes=db_nodes, edges=observed_edges).build(complaint)
            candidates = graph.candidate_ids
            if source_id not in candidates:
                raise ValueError(f"Source {source_id} is missing from graph candidates")
            node_index = {node["id"]: i for i, node in enumerate(graph.nodes)}
            examples.append({
                "features": self._tensorize(graph),
                "edges": graph.edge_index,
                "candidate_indices": [node_index[node_id] for node_id in candidates],
                "target": candidates.index(source_id),
                "candidate_ids": candidates,
            })
        return examples

    @staticmethod
    def _batches(examples, batch_size, shuffle=False, seed=0):
        indices = list(range(len(examples)))
        if shuffle:
            random.Random(seed).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            yield [examples[i] for i in indices[start:start + batch_size]]

    def _evaluate_examples(self, examples, batch_size):
        self.model.eval()
        loss_sum = 0.0
        correct = top3 = total = 0
        all_targets, all_predictions = [], []
        with torch.no_grad():
            for batch in self._batches(examples, batch_size):
                node_count = len(batch[0]["features"])
                candidate_ids = batch[0]["candidate_ids"]
                if any(len(item["features"]) != node_count or item["candidate_ids"] != candidate_ids for item in batch):
                    raise ValueError("Synthetic graphs in a batch must share node and candidate ordering")
                features = torch.cat([item["features"] for item in batch], dim=0).to(self.device)
                edges, candidate_indices = [], []
                for batch_index, item in enumerate(batch):
                    offset = batch_index * node_count
                    edges.extend((src + offset, dst + offset, relation, prior)
                                 for src, dst, relation, prior in item["edges"])
                    candidate_indices.extend(index + offset for index in item["candidate_indices"])
                logits = self.model(features, edges, candidate_indices).view(len(batch), -1)
                targets = torch.tensor([item["target"] for item in batch], dtype=torch.long, device=self.device)
                loss = F.cross_entropy(logits, targets)
                batch_count = len(batch)
                loss_sum += float(loss) * batch_count
                predictions = logits.argmax(dim=1)
                correct += int((predictions == targets).sum())
                k = min(3, logits.shape[1])
                top3 += int((logits.topk(k, dim=1).indices == targets[:, None]).any(dim=1).sum())
                total += batch_count
                all_targets.extend(targets.cpu().tolist())
                all_predictions.extend(predictions.cpu().tolist())
        classes = len(examples[0]["candidate_ids"]) if examples else 0
        f1s = []
        for class_id in range(classes):
            tp = sum(t == class_id and p == class_id for t, p in zip(all_targets, all_predictions))
            fp = sum(t != class_id and p == class_id for t, p in zip(all_targets, all_predictions))
            fn = sum(t == class_id and p != class_id for t, p in zip(all_targets, all_predictions))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom else 0.0)
        return {
            "loss": loss_sum / max(1, total),
            "accuracy": correct / max(1, total),
            "top3_accuracy": top3 / max(1, total),
            "macro_f1": sum(f1s) / max(1, len(f1s)),
            "examples": total,
        }

    def train(self, epochs=30, patience=6, min_delta=1e-4, lr=1e-3, seed=17,
              save=True, verbose=True, num_train=1024, num_validation=192,
              num_test=192, batch_size=32):
        """Train on balanced randomized outbreaks; select on validation and report held-out test metrics."""
        if min(num_train, num_validation, num_test, batch_size, epochs, patience) < 1:
            raise ValueError("Dataset sizes, batch_size, epochs, and patience must be positive")
        torch.manual_seed(seed)
        random.seed(seed)
        if self.device.type == "cpu":
            torch.set_num_threads(1)

        db_nodes, db_edges = load_sample_database()
        train_examples = self._make_synthetic_examples(db_nodes, db_edges, num_train, seed + 1)
        validation_examples = self._make_synthetic_examples(db_nodes, db_edges, num_validation, seed + 2)
        test_examples = self._make_synthetic_examples(db_nodes, db_edges, num_test, seed + 3)
        # Always train from a fresh initialization so a stale checkpoint cannot contaminate evaluation.
        self.model = HeterogeneousAttentionNetwork().to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.5, patience=3, min_lr=1e-5
        )
        best_val_loss, best_state, stale = float("inf"), None, 0
        epochs_run = 0
        for epoch in range(epochs):
            self.model.train()
            train_loss_sum = train_count = 0
            for batch in self._batches(train_examples, batch_size, shuffle=True, seed=seed + epoch):
                node_count = len(batch[0]["features"])
                candidate_ids = batch[0]["candidate_ids"]
                if any(len(item["features"]) != node_count or item["candidate_ids"] != candidate_ids for item in batch):
                    raise ValueError("Synthetic graphs in a batch must share node and candidate ordering")
                features = torch.cat([item["features"] for item in batch], dim=0).to(self.device)
                edges, candidate_indices = [], []
                for batch_index, item in enumerate(batch):
                    offset = batch_index * node_count
                    edges.extend((src + offset, dst + offset, relation, prior)
                                 for src, dst, relation, prior in item["edges"])
                    candidate_indices.extend(index + offset for index in item["candidate_indices"])
                targets = torch.tensor([item["target"] for item in batch], dtype=torch.long, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(features, edges, candidate_indices).view(len(batch), -1)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                train_loss_sum += float(loss.detach()) * len(batch)
                train_count += len(batch)

            train_loss = train_loss_sum / max(1, train_count)
            validation = self._evaluate_examples(validation_examples, batch_size)
            scheduler.step(validation["loss"])
            epochs_run = epoch + 1
            if validation["loss"] < best_val_loss - min_delta:
                best_val_loss, stale = validation["loss"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
            if verbose:
                print(f"epoch={epoch + 1:03d} train_loss={train_loss:.4f} "
                      f"val_loss={validation['loss']:.4f} val_acc={validation['accuracy']:.3f} "
                      f"val_top3={validation['top3_accuracy']:.3f} "
                      f"lr={optimizer.param_groups[0]['lr']:.6f}")
            if stale >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch + 1}; best validation loss={best_val_loss:.4f}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        test_metrics = self._evaluate_examples(test_examples, batch_size)
        self._trained = True
        results = {
            "epochs_run": epochs_run,
            "best_val_loss": best_val_loss,
            "best_loss": best_val_loss,  # backward-compatible alias
            "train_examples": len(train_examples),
            "validation_examples": len(validation_examples),
            "test_examples": len(test_examples),
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_top3_accuracy": test_metrics["top3_accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "trained": self._trained,
        }
        self.training_metrics = results
        if save:
            self.save()
        if verbose:
            print("Held-out test metrics: " + json.dumps({k: results[k] for k in
                  ("test_loss", "test_accuracy", "test_top3_accuracy", "test_macro_f1")}, indent=2))
        return results


def main():
    parser = argparse.ArgumentParser(description="Train the food-supply heterogenous attention GNN demo")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--checkpoint", default=os.path.join("Trained Model", "gnn_checkpoint.pt"))
    args = parser.parse_args()
    api = GNNModel(checkpoint_path=args.checkpoint)
    result = api.train(epochs=args.epochs, patience=args.patience)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
