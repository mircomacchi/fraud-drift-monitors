"""Apply the alarm rules of PROTOCOL.md to results/experiment.json."""

import json
from pathlib import Path

import pandas as pd

from fraud_drift.monitors import frauds_needed

LABEL_FREE = ["feature_psi", "score_psi", "alert_rate", "domain_auc"]
WITH_LABELS = ["precision_drop", "recall_drop"]
MIN_FALL = 0.05


def alarms(run: dict) -> pd.DataFrame:
    """One row per scenario, share, injection seed and month, with the alarms raised."""
    monitors = LABEL_FREE + WITH_LABELS
    limits = pd.DataFrame(run["history"])[monitors].max()
    rows = pd.DataFrame(run["rows"])
    control = rows[rows["scenario"] == "control"].set_index("month")
    out = rows[["scenario", "share", "seed", "month", "recall", "fpr"]].copy()
    out.insert(0, "model_seed", run["model_seed"])
    before = rows["month"].map(control["recall"])
    out["recall_fall"] = before - rows["recall"]
    out["frauds_needed"] = [
        frauds_needed(b, a) for b, a in zip(before, rows["recall"], strict=True)
    ]
    for name in monitors:
        raised = rows[name] > limits[name]
        in_control = rows["month"].map(control[name] > limits[name])
        out[f"{name}_alarm"] = raised
        out[f"{name}_missed"] = (out["recall_fall"] > MIN_FALL) & (~raised | in_control)
        out[f"{name}_vs_limit"] = rows[name] / limits[name]
    return out


def main() -> None:
    runs = json.loads(Path("results/experiment.json").read_text())
    table = pd.concat([alarms(r) for r in runs], ignore_index=True)
    table.to_csv("results/alarms.csv", index=False, float_format="%.6g")
    failures = table[table["recall_fall"] > MIN_FALL]
    print(f"{len(failures)} test months with a recall fall above {MIN_FALL:.0%}")
    print(failures.filter(like="_missed").sum().to_string())
    groups = table.groupby(["scenario", "share", "month"])
    print(groups[["recall", "fpr", "recall_fall", "frauds_needed"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
