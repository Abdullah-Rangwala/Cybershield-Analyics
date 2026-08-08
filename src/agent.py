"""
CyberShield Analytics Agent.

Simulates a live feed of security log entries (drawn from the held-out test set),
runs each one through the trained Random Forest model, and takes an action:

    normal          -> log only
    low-priority    -> Probe / U2R  (reconnaissance, low-volume attacks)
    high-priority   -> DoS / R2L    (active attacks / breaches)

Every decision (input -> prediction -> action) is appended to alerts_log.csv,
which the Streamlit dashboard reads and visualizes in real time.

Run:
    python3 src/agent.py --n 500 --delay 0.05
"""

import os
import time
import argparse
import random
from datetime import datetime, timezone

import joblib
import pandas as pd

from columns import CATEGORICAL_FEATURES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TEST_CLEAN = os.path.join(DATA_DIR, "test_clean.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "threat_detector.joblib")
ALERTS_LOG = os.path.join(DATA_DIR, "alerts_log.csv")

# Priority routing: what action the agent takes for each predicted category.
PRIORITY_MAP = {
    "normal": "info",
    "Probe": "low",
    "U2R": "low",
    "DoS": "high",
    "R2L": "high",
}


class ThreatDetectionAgent:
    """A minimal perceive -> reason -> act loop around the trained classifier."""

    def __init__(self, model_path=MODEL_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.encoders = bundle["encoders"]
        self.label_encoder = bundle["label_encoder"]
        self.feature_columns = bundle["feature_columns"]

    def _encode_row(self, row: pd.Series) -> pd.DataFrame:
        encoded = {}
        for col in self.feature_columns:
            if col in CATEGORICAL_FEATURES:
                le = self.encoders[col]
                val = str(row[col])
                if val not in set(le.classes_):
                    val = le.classes_[0]
                encoded[col] = le.transform([val])[0]
            else:
                encoded[col] = row[col]
        return pd.DataFrame([encoded], columns=self.feature_columns)

    def perceive_reason_act(self, row: pd.Series) -> dict:
        """Take one raw log row, classify it, and decide on an action."""
        X = self._encode_row(row)
        pred_idx = self.model.predict(X)[0]
        pred_proba = self.model.predict_proba(X)[0]
        category = self.label_encoder.inverse_transform([pred_idx])[0]
        confidence = float(pred_proba[pred_idx])
        priority = PRIORITY_MAP.get(category, "low")

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "src_service": row.get("service", "unknown"),
            "protocol": row.get("protocol_type", "unknown"),
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "priority": priority,
            "true_label": row.get("attack_category", "unknown"),
        }


def stream_logs(n: int, delay: float, shuffle: bool = True):
    agent = ThreatDetectionAgent()
    test_df = pd.read_csv(TEST_CLEAN)
    if shuffle:
        test_df = test_df.sample(frac=1, random_state=random.randint(0, 10_000)).reset_index(drop=True)
    test_df = test_df.head(n)

    # Start a fresh alerts log each run.
    results = []
    print(f"Agent starting. Streaming {n} log entries...\n")

    for i, row in test_df.iterrows():
        result = agent.perceive_reason_act(row)
        results.append(result)

        if result["priority"] == "high":
            tag = "🔴 HIGH ALERT"
        elif result["priority"] == "low":
            tag = "🟡 low priority"
        else:
            tag = "🟢 normal"

        print(
            f"[{i+1}/{n}] {tag} | service={result['src_service']:<10} "
            f"proto={result['protocol']:<5} -> {result['predicted_category']:<7} "
            f"(confidence={result['confidence']:.2f})"
        )

        if delay:
            time.sleep(delay)

    out_df = pd.DataFrame(results)
    out_df.to_csv(ALERTS_LOG, index=False)
    print(f"\nDone. {len(out_df)} entries processed.")
    print(f"  High-priority alerts: {(out_df.priority == 'high').sum()}")
    print(f"  Low-priority alerts:  {(out_df.priority == 'low').sum()}")
    print(f"  Normal traffic:       {(out_df.priority == 'info').sum()}")
    print(f"\nAlerts log written to: {ALERTS_LOG}")
    print("Run `streamlit run dashboard/app.py` to view it on the live dashboard.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyberShield Analytics threat detection agent")
    parser.add_argument("--n", type=int, default=500, help="number of log entries to stream")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between entries")
    args = parser.parse_args()
    stream_logs(n=args.n, delay=args.delay)
