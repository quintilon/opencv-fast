"""Summarize matched long runs with the 23rd and 39th ordered ratios."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
root = Path(__file__).resolve().parent / "results"
def report(name, pairs):
    assert len(pairs) == 61
    ratios = sorted(a / b for a, b in pairs)
    print(f"{name}  {median(ratios):.4f}x [{ratios[22]:.4f}, {ratios[-23]:.4f}]"
          f"  median change {median(b - a for a, b in pairs):+.3f} us")
for suite in ("giants", "two"):
    data = defaultdict(lambda: defaultdict(dict))
    with (root / (suite + ".csv")).open() as f:
        for row in csv.DictReader(f):
            key = "/".join(row[k] for k in ("name", "n", "k", "cutoff", "method"))
            pair = data[key][row["round"]]
            assert row["variant"] not in pair
            pair[row["variant"]] = float(row["us"])
    for key, rounds in data.items():
        report(key, [(p["stock"], p["candidate"]) for p in rounds.values()])
with (root / "dense-control.csv").open() as f:
    report("identical/4096/0/0/linear", [(float(r["stock_us"]), float(r["candidate_us"]))
                                       for r in csv.DictReader(f)])
