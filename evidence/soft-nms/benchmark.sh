#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
cpu=${CPU:-4}
mkdir -p results
taskset -c "$cpu" bin/bench 21 6731821 main > results/primary.csv
taskset -c "$cpu" bin/bench 21 9183762 main > results/holdout.csv
python3 analyze.py primary holdout > results/analysis.log
taskset -c "$cpu" bin/bench 61 18630191 main giants > results/giants.csv
echo 'n,cap,layout,gaussian,round,stock_us,candidate_us' > results/stress.csv
for cap in 300 0; do taskset -c "$cpu" bin/stress 4096 "$cap"; done > results/stress.log 2>>results/stress.csv
taskset -c "$cpu" bin/bench 61 9183762 main two > results/two.csv
taskset -c "$cpu" bin/dense-control > results/dense-control.csv
python3 followups.py > results/followups.log
