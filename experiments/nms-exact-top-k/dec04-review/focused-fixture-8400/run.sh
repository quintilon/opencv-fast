#!/usr/bin/env bash
set -euo pipefail
workspace='/mnt/d/ChatGPT/Projects/OpenCV Optimizations/opencv-validation'
results="$workspace/results/nms-top-k-draft"
base="$results/dec04-review"
out="$base/focused-fixture-8400"
root=/tmp/opencv-nms-dec04
mkdir -p "$root/source/modules/dnn/src"
tar -xf "$base/variants-and-drivers.tar" -C "$root"
for arm in stock current all-capped; do
 case "$arm" in stock|current) cp "$results/gate-review/variant-sources/$arm.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; all-capped) cp "$base/all-capped.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; esac
 sha256sum -c "$base/hashes-$arm.txt" >"$out/timing-hash-$arm.txt"
done
python3 "$out/measure.py" "$out/driver" "$root/variants" "$out/run-20261204" --cpu 0 --blocks 24 --seed 222069760 >"$out/run-20261204.log" 2>&1
