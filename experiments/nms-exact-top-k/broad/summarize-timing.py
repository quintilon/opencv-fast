#!/usr/bin/env python3
"""Summarize matched NMS call timings and their stock/stock control."""

import argparse
import csv
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def interval(values, seed):
    rng = random.Random(seed)
    draws = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(10_000))
    return draws[249], draws[9749]


def summarize(path, expected_counts=None):
    observations = defaultdict(list)
    pair_cases = defaultdict(set)
    arms_per_pair = {}
    with path.open(newline="", encoding="utf-8") as data:
        for row in csv.DictReader(data):
            comparison = row["comparison"]
            pair = (comparison, int(row["pair"]))
            metadata = (row["order"], row["cpu"], row["seed"])
            case = row["case"]
            if case in pair_cases[pair] or metadata != arms_per_pair.setdefault(pair, metadata):
                raise ValueError(f"Duplicate or inconsistent sample for {pair}: {case}")
            if row["digest_match"] != "True":
                raise ValueError(f"Output digest mismatch for {pair}: {case}")
            pair_cases[pair].add(case)
            stock = float(row["stock_ns"])
            other = float(row["other_ns"])
            if not (stock > 0 and other > 0):
                raise ValueError(f"Invalid elapsed time for {pair}: {case}")
            observations[comparison, case].append((stock, other, row["order"]))

    expected_cases = next(iter(pair_cases.values()), set())
    if not expected_cases or any(cases != expected_cases for cases in pair_cases.values()):
        raise ValueError("Expected a common set of workloads in every timing pair")
    order_counts = Counter((comparison, order) for (comparison, _), (order, _, _) in arms_per_pair.items())
    if expected_counts is None:
        expected_counts = {("aa", "AB"): 5, ("aa", "BA"): 5, ("ab", "AB"): 15, ("ab", "BA"): 15}
    if order_counts != expected_counts:
        raise ValueError(f"Expected the complete balanced timing schedule, got {order_counts}")

    summary_path = path.with_stem(f"{path.stem}-summary")
    with summary_path.open("w", newline="", encoding="utf-8") as data:
        writer = csv.writer(data)
        writer.writerow([
            "comparison", "case", "pairs", "stock_median_us", "other_median_us",
            "latency_ratio", "latency_ci95_low", "latency_ci95_high", "speedup",
            "speedup_ci95_low", "speedup_ci95_high", "ab_order_latency_ratio", "ba_order_latency_ratio",
        ])
        for (comparison, case), values in sorted(observations.items()):
            ratios = [other / stock for stock, other, _ in values]
            low, high = interval(ratios, f"{comparison}-{case}")
            median = statistics.median(ratios)
            by_order = {
                order: statistics.median(other / stock for stock, other, slot in values if slot == order)
                for order in ("AB", "BA")
            }
            writer.writerow([
                comparison, case, len(values),
                statistics.median(stock for stock, _, _ in values) / 1_000,
                statistics.median(other for _, other, _ in values) / 1_000,
                median, low, high, 1 / median, 1 / high, 1 / low, by_order["AB"], by_order["BA"],
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="summarize the triplet replay")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    if args.repeat:
        balanced = {(comparison, order): 18 for comparison in ("aa", "ab") for order in ("AB", "BA")}
        summarize(directory / "timing-repeat.csv", balanced)
    else:
        summarize(directory / "timing.csv")
