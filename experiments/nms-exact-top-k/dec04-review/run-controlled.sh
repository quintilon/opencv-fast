#!/usr/bin/env bash
set -euo pipefail
workspace='/mnt/d/ChatGPT/Projects/OpenCV Optimizations/opencv-validation'
results="$workspace/results/nms-top-k-draft"
out="$results/dec04-review"
root=/tmp/opencv-nms-dec04
mkdir -p "$root/source/modules/dnn/src"
tar -xf "$out/variants-and-drivers.tar" -C "$root"
for arm in stock current all-capped; do
 case "$arm" in stock|current) cp "$results/gate-review/variant-sources/$arm.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; all-capped) cp "$out/all-capped.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; esac
 sha256sum -c "$out/hashes-$arm.txt" >"$out/timing-hash-$arm.txt"
done
python3 "$out/measure.py" "$out/driver" "$root/variants" "$out/run-20261204" --cpu 0 --blocks 10 --seed 222036996 >"$out/run-20261204.log" 2>&1
