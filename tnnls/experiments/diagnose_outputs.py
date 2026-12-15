"""Diagnose manuscript consistency assertions without changing result data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "experiments" / "results" / "causal_protocols"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
frame = pd.read_csv(RESULT / "causal_metrics.csv")
configs = json.loads((RESULT / "causal_configs_validated.json").read_text(encoding="utf-8"))
means = frame.groupby(["protocol", "market", "method"])[["test_mse", "test_mae"]].mean().reset_index()

def value(protocol, market, method):
    return float(means[(means.protocol == protocol) & (means.market == market)
                       & (means.method == method)].test_mse.iloc[0])

for protocol in ["daily", "hourly_delayed"]:
    print(protocol, {m: (value(protocol, m, "LEAR"), value(protocol, m, "ASOR_static")) for m in MARKETS})
print("daily better", [m for m in MARKETS if value("daily", m, "ASOR_static") < value("daily", m, "LEAR")])
print("hourly better", [m for m in MARKETS if value("hourly_delayed", m, "ASOR_static") < value("hourly_delayed", m, "LEAR")])
for p in ["daily", "hourly_delayed"]:
    for m in MARKETS:
        a, b = value(p, m, "ASOR_online"), value(p, m, "ASOR_static")
        print(p, m, a, b, a-b, np.allclose(a, b))
online_pair = frame[frame.method.isin(["ASOR_online", "ASOR_static"])].pivot(index=["protocol", "market", "seed"], columns="method", values="test_mse")
online_pair["difference"] = online_pair["ASOR_online"] - online_pair["ASOR_static"]
print(online_pair.to_string())
print("identical config count", int(np.isclose(online_pair["ASOR_online"], online_pair["ASOR_static"], rtol=0, atol=1e-12).sum()))
print("no_update", sum(c["anchor_online"]["eta"] == 0 or c["anchor_online"]["initial"] == 1 for c in configs))
print("configs length", len(configs))
print("example", configs[0])
