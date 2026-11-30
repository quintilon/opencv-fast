"""Report paired NMS latency ratios and blocked percentile intervals."""

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def read_run(path):
    workloads = {}
    observations = defaultdict(dict)
    arms = {"stock", "current", "current_b", "ratio", "ungated"}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            case = row["case"]
            gate = int(row["eligible"]), int(row["top_k"])
            if workloads.setdefault(case, gate) != gate:
                raise ValueError(f"Changed workload configuration for {case}")
            key = case, int(row["block"]), int(row["trial"])
            arm = row["arm"]
            elapsed = float(row["ns_per_call"])
            if arm in observations[key] or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"Invalid or repeated observation for {key}, {arm}")
            observations[key][arm] = elapsed, int(row["position"]), row["output_digest"]

    for key, trial in observations.items():
        if set(trial) != arms or {v[1] for v in trial.values()} != set(range(len(arms))):
            raise ValueError(f"Incomplete or unbalanced trial {key}")
        if len({v[2] for v in trial.values()}) != 1:
            raise ValueError(f"Output mismatch for {key}")
    return workloads, observations


def summarize(path):
    workloads, observations = read_run(path)
    comparisons = [("current_b", "current"), ("current", "stock"), ("ratio", "current"),
                   ("ungated", "current"), ("ungated", "ratio")]
    draws = 5_000
    blocks = sorted({block for _, block, _ in observations})
    if len(blocks) < 2:
        raise ValueError("At least two complete blocks are needed for the paired analysis")
    rng = random.Random(0x42BEC1)
    resamples = [rng.choices(blocks, k=len(blocks)) for _ in range(draws)]
    with path.with_name("summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["case", "eligible", "top_k", "candidate", "reference", "pairs",
                         "reference_us", "candidate_us", "latency_ratio", "ci95_low", "ci95_high",
                         "candidate_first", "reference_first", "first_half", "second_half"])
        for case, (eligible, cap) in workloads.items():
            trials = [(block, samples) for (name, block, _), samples in observations.items() if name == case]
            block_counts = {block: sum(b == block for b, _ in trials) for block in blocks}
            if set(block_counts.values()) != {10}:
                raise ValueError(f"Expected 10 matched trials per complete block for {case}")
            for candidate, reference in comparisons:
                reference_times, candidate_times = [], []
                by_block = defaultdict(list)
                by_order = defaultdict(list)
                for block, values in trials:
                    other_time, other_position, _ = values[candidate]
                    ref_time, ref_position, _ = values[reference]
                    ratio = other_time / ref_time
                    by_block[block].append(ratio)
                    by_order[other_position < ref_position].append(ratio)
                    candidate_times.append(other_time)
                    reference_times.append(ref_time)
                median = statistics.median
                sample = lambda indices: [ratio for block in indices for ratio in by_block[block]]
                ratios = sorted(median(sample(indices)) for indices in resamples)
                split = len(blocks) // 2
                writer.writerow([case, eligible, cap, candidate, reference, len(trials),
                                 median(reference_times) / 1000, median(candidate_times) / 1000,
                                 median(sample(blocks)), ratios[124], ratios[4874],
                                 median(by_order[True]), median(by_order[False]),
                                 median(sample(blocks[:split])), median(sample(blocks[split:]))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    summarize(args.input)
