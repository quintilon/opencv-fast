#!/bin/bash
set -euo pipefail
v=${1:?supply native or native_historical}
out="$v/build"
mkdir -p "$out"
opts=(-std=c++17 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections -I"$v/config" -I"$v/upstream/modules/dnn/src")
for m in dnn core geometry imgproc; do opts+=("-I$v/upstream/modules/$m/include"); done
opts+=(-I. -Igenerated)
compile_opts=("${opts[@]}" -D__OPENCV_BUILD -DCVAPI_EXPORTS)
g++ "${compile_opts[@]}" -c "$v/upstream/modules/dnn/src/nms.cpp" -o "$out/nms.o"
g++ "${compile_opts[@]}" -c "applied/$v/modules/dnn/src/nms.cpp" -o "$out/patched.o"
nm --defined-only "$out/patched.o" | awk '$2=="T"{name=$3;gsub("12softNMSBoxes","21softNMSBoxesCandidate",name);if(name==$3)name="test_only_"name; print $3,name}' > "$out/rename.txt"
objcopy --redefine-syms="$out/rename.txt" "$out/patched.o" "$out/paired.o"
g++ "${opts[@]}" -c "$v/error_stubs.cpp" -o "$out/errors.o"
for test in bench/bench validation/check validation/ftz validation/handoff validation/zero-tail validation/mxcsr; do
    g++ "${opts[@]}" -DNATIVE -Wl,--gc-sections "$test.cpp" "$out/"{errors,nms,paired}.o -o "$out/${test#*/}"
done
"$out/check" --full
"$out/ftz" --flush-modes
"$out/handoff"
"$out/zero-tail"
"$out/mxcsr"
