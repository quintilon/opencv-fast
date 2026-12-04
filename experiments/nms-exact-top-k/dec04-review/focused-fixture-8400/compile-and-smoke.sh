#!/usr/bin/env bash
set -euo pipefail
workspace='/mnt/d/ChatGPT/Projects/OpenCV Optimizations/opencv-validation'
results="$workspace/results/nms-top-k-draft"
base="$results/dec04-review"
out="$base/focused-fixture-8400"
root=/tmp/opencv-nms-dec04
src="$workspace/nms-top-k-upstream-pr"
cache="$HOME/.cache/quintilon-opencv-5x-a03b821"
mkdir -p "$root/source/modules/dnn/src"
tar -xf "$base/variants-and-drivers.tar" -C "$root"
for arm in stock current all-capped; do
 case "$arm" in stock|current) cp "$results/gate-review/variant-sources/$arm.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; all-capped) cp "$base/all-capped.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; esac
 sha256sum -c "$base/hashes-$arm.txt" >"$out/hash-check-$arm.txt"
done
includes=(-I"$cache/build" -I"$src/3rdparty/dlpack/include" -I"$out")
for m in core imgproc geometry flann dnn imgcodecs; do includes+=("-I$src/modules/$m/include"); done
g++ -std=c++17 -O3 -DNDEBUG "${includes[@]}" "$out/driver.cpp" -L"$root/variants/stock/lib" -Wl,-rpath,"$root/variants/stock/lib" -lopencv_dnn -lopencv_imgproc -lopencv_core -pthread -o "$out/driver"
sha256sum "$out/driver" "$out/driver.cpp" "$out/measure.py" "$out/summarize.py" >"$out/driver-hashes.txt"
for arm in stock current all-capped; do
 LD_LIBRARY_PATH="$root/variants/$arm/lib" ldd "$out/driver" >"$out/ldd-$arm.txt"
 LD_LIBRARY_PATH="$root/variants/$arm/lib" taskset -c 0 "$out/driver" 222069760 >"$out/smoke-$arm.csv"
done
python3 - "$out" "$base" <<'PY'
import csv,pathlib,sys
out,base=map(pathlib.Path,sys.argv[1:]);ref=None
for arm in ['stock','current','all-capped']:
 with (out/f'smoke-{arm}.csv').open() as f:rows=list(csv.reader(f))
 assert len(rows)==1 and rows[0][0]=='fixture_8400_32_random'
 v=(rows[0][0],rows[0][1],rows[0][2],rows[0][4])
 if ref is None:ref=v
 assert ref==v,arm
assert ref[3]==(base/'fixture-reference.out').read_text().splitlines()[10]
print('EXACT_FIXTURE_DIGEST_MATCHES_ALL_ARMS')
PY
