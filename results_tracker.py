"""Thread-safe, JSON-backed 24-hour probability-map aggregation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import threading


class ResultsTracker:
    def __init__(self, path="complaint_probability_maps.json", retention_hours=24):
        self.path = path
        self.retention = timedelta(hours=retention_hours)
        self._lock = threading.RLock()

    def _read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def _live(self, now=None):
        now = now or datetime.now(timezone.utc)
        cutoff = now - self.retention
        live = []
        for item in self._read():
            try:
                ts = datetime.fromisoformat(item["timestamp"])
                if ts.tzinfo is None: ts = ts.replace(tzinfo=timezone.utc)
                if ts >= cutoff: live.append(item)
            except (KeyError, TypeError, ValueError):
                continue
        return live

    def _write(self, rows):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        os.replace(tmp, self.path)

    def add(self, probability_map, complaint=None, timestamp=None):
        if not probability_map:
            return
        values = {str(k): max(0.0, float(v)) for k, v in probability_map.items()}
        total = sum(values.values())
        if total <= 0: return
        values = {k: v / total for k, v in values.items()}
        with self._lock:
            rows = self._live()
            rows.append({"timestamp": (timestamp or datetime.now(timezone.utc)).isoformat(), "probabilities": values, "complaint": complaint or {}})
            self._write(rows)

    def complaints_last_24h(self):
        with self._lock:
            return self._live()

    def combined_map(self, connectivity=None):
        """Average maps then normalize. Degree correction prevents hubs losing mass solely due to connectivity."""
        with self._lock:
            rows = self._live()
        if not rows: return {}
        sums, counts = {}, {}
        for row in rows:
            for node, value in row["probabilities"].items():
                sums[node] = sums.get(node, 0.0) + float(value)
                counts[node] = counts.get(node, 0) + 1
        combined = {node: sums[node] / counts[node] for node in sums}
        if connectivity:
            # Correct for per-map softmax dilution: scale by sqrt(degree+1), capped for stability.
            combined = {node: value * min(2.0, max(1.0, (float(connectivity.get(node, 0)) + 1) ** .25)) for node, value in combined.items()}
        total = sum(combined.values())
        return {node: value / total for node, value in combined.items()} if total else {}

    get_combined_map = combined_map