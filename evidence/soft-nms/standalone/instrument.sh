#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
v=${1:?supply native or native_historical}
out="sanitized_$v"
mkdir -p "$out"
opts=(-std=c++17 -O1 -g -fno-omit-frame-pointer -fno-fast-math -ffp-contract=off
      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-pie -ffunction-sections -fdata-sections
      -I"$v/config" -I"$v/upstream/modules/dnn/src" -I. -Igenerated)
for m in dnn core geometry imgproc; do opts+=("-I$v/upstream/modules/$m/include"); done
compile_opts=("${opts[@]}" -D__OPENCV_BUILD -DCVAPI_EXPORTS)
set -x
g++ "${compile_opts[@]}" -c "$v/upstream/modules/dnn/src/nms.cpp" -o "$out/nms.o"
g++ "${compile_opts[@]}" -c "applied/$v/modules/dnn/src/nms.cpp" -o "$out/patched.o"
nm --defined-only "$out/patched.o" | awk '$2=="T" { old=$3; new=old; gsub("12softNMSBoxes", "21softNMSBoxesCandidate", new); if(new==old) new="test_only_"new; print old,new }' > "$out/rename.txt"
objcopy --redefine-syms="$out/rename.txt" "$out/patched.o" "$out/paired.o"
g++ "${opts[@]}" -c "$v/error_stubs.cpp" -o "$out/errors.o"
g++ "${opts[@]}" -DNATIVE -no-pie -Wl,--gc-sections validation/check.cpp "$out/"{errors,nms,paired}.o -o "$out/check"
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$out/check" --full
