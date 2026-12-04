#!/usr/bin/env bash
set -euo pipefail
workspace='/mnt/d/ChatGPT/Projects/OpenCV Optimizations/opencv-validation'
results="$workspace/results/nms-top-k-draft"
out="$results/dec04-review"
root=/tmp/opencv-nms-dec04
src="$workspace/nms-top-k-upstream-pr"
cache="$HOME/.cache/quintilon-opencv-5x-a03b821"
mkdir -p "$root/source/modules/dnn/src"
tar -xf "$out/variants-and-drivers.tar" -C "$root"
for arm in stock current all-capped; do
 case "$arm" in stock|current) cp "$results/gate-review/variant-sources/$arm.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; all-capped) cp "$out/all-capped.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; esac
 sha256sum -c "$out/hashes-$arm.txt" >"$out/hash-check-$arm.txt"
done
includes=(-I"$cache/build" -I"$src/3rdparty/dlpack/include" -I"$out")
for m in core imgproc geometry flann dnn imgcodecs; do includes+=("-I$src/modules/$m/include"); done
for target in driver fixture-reference; do
 g++ -std=c++17 -O3 -DNDEBUG "${includes[@]}" "$out/$target.cpp" -L"$root/variants/stock/lib" -Wl,-rpath,"$root/variants/stock/lib" -lopencv_dnn -lopencv_imgproc -lopencv_core -pthread -o "$out/$target"
done
g++ -std=c++17 -O3 -DNDEBUG "${includes[@]}" "$results/generalization/replay.cpp" -L"$root/variants/stock/lib" -Wl,-rpath,"$root/variants/stock/lib" -lopencv_dnn -lopencv_imgproc -lopencv_core -pthread -o "$out/trace-replay"
sha256sum "$out/driver" "$out/driver.cpp" "$out/fixture-reference" "$out/fixture-reference.cpp" "$out/measure.py" "$out/summarize.py" >"$out/controlled-hashes.txt"
for arm in stock current all-capped; do
 LD_LIBRARY_PATH="$root/variants/$arm/lib" ldd "$out/driver" >"$out/controlled-ldd-$arm.txt"
 LD_LIBRARY_PATH="$root/variants/$arm/lib" taskset -c 0 "$out/driver" 222036996 >"$out/smoke-$arm.csv"
 LD_LIBRARY_PATH="$root/variants/$arm/lib" "$out/trace-replay" <"$results/generalization/trace-input.bin" >"$out/trace-$arm.csv"
 cmp "$results/generalization/stock-outputs.csv" "$out/trace-$arm.csv"
done
LD_LIBRARY_PATH="$root/variants/stock/lib" "$out/fixture-reference" >"$out/fixture-reference.out"
python3 - "$out" <<'PY'
import csv,pathlib,sys
p=pathlib.Path(sys.argv[1]);ref=None
for arm in ['stock','current','all-capped']:
 with (p/f'smoke-{arm}.csv').open() as f:rows=list(csv.reader(f))
 assert len(rows)==17
 actual=[(r[0],r[1],r[2],r[4]) for r in rows]
 if ref is None:ref=actual
 assert actual==ref,arm
reference=(p/'fixture-reference.out').read_text().splitlines()
assert len(reference)==14
assert [r[4] for r in rows[:14]]==reference
print('ALL_17_OUTPUTS_MATCH; EXACT_FIXTURE_14_MATCH; 768_TRACES_MATCH_PER_ARM')
PY
