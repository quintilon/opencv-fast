#!/usr/bin/env bash
set -euo pipefail
workspace='/mnt/d/ChatGPT/Projects/OpenCV Optimizations/opencv-validation'
results="$workspace/results/nms-top-k-draft"
out="$results/dec04-review"
root=/tmp/opencv-nms-dec04
mkdir -p "$root/source" "$root/variants"
tar -xf "$out/source-4771e309.tar" -C "$root/source"
cp "$out/perf_nms.cpp" "$root/source/modules/dnn/perf/perf_nms.cpp"
python3 -c 'import pathlib,sys; a,b=(pathlib.Path(p).read_bytes().replace(b"\r\n",b"\n") for p in sys.argv[1:]); assert a==b' "$root/source/modules/dnn/src/nms.inl.hpp" "$results/gate-review/variant-sources/current.hpp"
cp "$results/gate-review/variant-sources/stock.hpp" "$root/source/modules/dnn/src/nms.inl.hpp"
cmake -S "$root/source" -B "$root/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_LIST=core,imgproc,dnn,ts -DBUILD_TESTS=ON -DBUILD_PERF_TESTS=ON -DCPU_BASELINE=SSE3 -DCPU_DISPATCH=AVX2 -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_ADE=OFF -DWITH_ITT=OFF -DWITH_QUIRC=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DOPENCV_DNN_OPENVINO=OFF -DOPENCV_DNN_CUDA=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF -DBUILD_JAVA=OFF >"$out/configure.log" 2>&1
for arm in stock current all-capped; do
 case "$arm" in current) cp "$results/gate-review/variant-sources/current.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; all-capped) cp "$out/all-capped.hpp" "$root/source/modules/dnn/src/nms.inl.hpp";; esac
 cmake --build "$root/build" --parallel 10 --target opencv_test_dnn opencv_perf_dnn >"$out/build-$arm.log" 2>&1
 mkdir -p "$root/variants/$arm/lib"
 cp -a "$root/build/lib/"*.so* "$root/variants/$arm/lib/"
 sha256sum "$root/source/modules/dnn/src/nms.inl.hpp" "$root/variants/$arm/lib/"*.so.5.2.0 >"$out/hashes-$arm.txt"
 echo "BUILT $arm"
done
python3 - "$workspace/archive/opencv_5_1_nms_spatial_benchmark/nms_benchmark/bench.cpp" "$root/nms-frames.hpp" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text();s=s[s.index('enum class Layout'):s.index('static volatile size_t sink')]
s=s.replace('random, tied, descending','random, tied, descending, equal, ascending')
s=s.replace('        frame.scores.push_back(score);','        if (w.distribution == Distribution::equal) score = 0.75f;\n        if (w.distribution == Distribution::ascending) score = static_cast<float>(i + 1) / static_cast<float>(w.n + 1);\n        frame.scores.push_back(score);')
Path(sys.argv[2]).write_text(s)
PY
includes=(-I"$root/build" -I"$root/source/3rdparty/dlpack/include" -I"$root")
for m in core imgproc geometry flann dnn imgcodecs; do includes+=("-I$root/source/modules/$m/include"); done
g++ -std=c++17 -O3 -DNDEBUG "${includes[@]}" "$results/nms-public-expanded.cpp" -L"$root/variants/stock/lib" -Wl,-rpath,"$root/variants/stock/lib" -lopencv_dnn -lopencv_imgproc -lopencv_core -pthread -o "$root/nms-public"
for arm in stock current all-capped; do
 env LD_LIBRARY_PATH="$root/variants/$arm/lib" ldd "$root/nms-public" >"$out/ldd-$arm.txt"
 env LD_LIBRARY_PATH="$root/variants/$arm/lib" OPENCV_TEST_DATA_PATH="$workspace/extra/testdata" "$root/build/bin/opencv_test_dnn" --gtest_filter='NMS.*:BatchedNMS.*:SoftNMS.*' >"$out/tests-$arm.out" 2>"$out/tests-$arm.err"
 env LD_LIBRARY_PATH="$root/variants/$arm/lib" "$root/nms-public" verify >"$out/verify-$arm.out" 2>"$out/verify-$arm.err"
 cmp "$results/stock-verify.out" "$out/verify-$arm.out"
 (cd "$root"; env LD_LIBRARY_PATH="$root/variants/$arm/lib" OPENCV_TEST_DATA_PATH="$workspace/extra/testdata" taskset -c 0 "$root/build/bin/opencv_perf_dnn" --gtest_filter='*NMSBoxesTopK*' --perf_force_samples=1 --perf_min_samples=1 --perf_threads=1 >"$out/perf-smoke-$arm.out" 2>"$out/perf-smoke-$arm.err")
 echo "VERIFIED $arm"
done
sha256sum "$root/build/bin/opencv_test_dnn" "$root/build/bin/opencv_perf_dnn" "$root/nms-public" "$out/perf_nms.cpp" "$out/all-capped.hpp" >"$out/driver-hashes.txt"
tar -cf "$out/variants-and-drivers.tar" -C "$root" variants build/bin/opencv_test_dnn build/bin/opencv_perf_dnn nms-public nms-frames.hpp
echo DEC04_BUILDS_VERIFIED
