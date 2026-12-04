"""Run a blocked, balanced public-NMS benchmark with a current/current control."""

import argparse
import csv
import os
import random
import subprocess
from pathlib import Path


# Each block visits all cyclic rotations and their reverses. Every arm occurs
# equally often in each position, and each pair is balanced in relative order.
def make_schedule(arms, blocks, seed):
    rng = random.Random(seed)
    for block in range(blocks):
        order = list(arms)
        rng.shuffle(order)
        rotations = [order[i:] + order[:i] for i in range(len(order))]
        orders = rotations + [row[::-1] for row in rotations]
        rng.shuffle(orders)
        for trial, execution in enumerate(orders):
            yield block, trial, rng.randrange(2**31), execution


def run(executable, library, cpu, seed):
    environment = dict(os.environ, LD_LIBRARY_PATH=str(library), LC_ALL="C")
    result = subprocess.run(
        ["taskset", "-c", str(cpu), str(executable), str(seed)],
        env=environment, text=True, capture_output=True, check=True, timeout=120,
    )
    rows = list(csv.reader(result.stdout.splitlines()))
    parsed = {name: (int(eligible), int(cap), float(ns), digest)
              for name, eligible, cap, ns, digest in rows}
    if len(rows) != 17 or len(parsed) != len(rows):
        raise RuntimeError(f"Unexpected workload roster from {library}")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("libraries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0x60477D)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or args.blocks < 1:
        parser.error("use an available CPU and a positive block count")
    args.output.mkdir(parents=True, exist_ok=False)
    executable = args.executable.resolve()
    libraries = args.libraries.resolve()
    arms = {"stock": "stock", "current": "current", "current_b": "current",
            "all-capped": "all-capped"}
    arm_paths = {}
    for arm, library in arms.items():
        directory = libraries / library
        arm_paths[arm] = directory / "lib" if (directory / "lib").is_dir() else directory
    for index, library in enumerate(arm_paths.values()):
        run(executable, library, args.cpu, args.seed + index)

    with (args.output / "raw.csv").open("w", newline="") as raw_file, \
            (args.output / "schedule.csv").open("w", newline="") as schedule_file:
        raw = csv.writer(raw_file)
        schedule = csv.writer(schedule_file)
        raw.writerow(["block", "trial", "seed", "cpu", "position", "arm", "case",
                      "eligible", "top_k", "ns_per_call", "output_digest"])
        schedule.writerow(["block", "trial", "seed", "order"])
        for block, trial, seed, order in make_schedule(arms, args.blocks, args.seed):
            schedule.writerow([block, trial, seed, "/".join(order)])
            schedule_file.flush()
            results = {arm: run(executable, arm_paths[arm], args.cpu, seed) for arm in order}
            expected = {name: (eligible, cap, digest) for name, (eligible, cap, _, digest)
                        in results["stock"].items()}
            for position, arm in enumerate(order):
                for name, (eligible, cap, nanos, digest) in results[arm].items():
                    if (eligible, cap, digest) != expected[name] or nanos <= 0:
                        raise RuntimeError(f"Output or timing mismatch for {block}/{trial}/{arm}/{name}")
                    raw.writerow([block, trial, seed, args.cpu, position, arm, name,
                                  eligible, cap, nanos, digest])
                if results[arm].keys() != expected.keys():
                    raise RuntimeError(f"Incomplete workload roster for {arm}")
            raw_file.flush()
            if trial == 2 * len(arms) - 1:
                print(f"Completed block {block + 1}/{args.blocks}", flush=True)


if __name__ == "__main__":
    main()
