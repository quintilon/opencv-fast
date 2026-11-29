#!/usr/bin/env bash
# Linux x86-64 replay recipe. Usage: bash build.sh /path/to/fresh-work-dir
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?specify a new work directory}
mkdir -p "$work"
work=$(cd "$work" && pwd)
test ! -e "$work/source" || { echo 'work/source already exists' >&2; exit 1; }
base=7236b399b8e29f3821d134f1ef370b35d82483fd
git init --quiet "$work/source"
git -C "$work/source" fetch --depth=1 https://github.com/opencv/opencv.git "$base"
git -C "$work/source" checkout --detach FETCH_HEAD
test "$(git -C "$work/source" rev-parse HEAD)" = "$base"
cmake -S "$work/source" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_LIST=core,imgproc,dnn,ts -DBUILD_TESTS=ON -DBUILD_PERF_TESTS=OFF -DCPU_BASELINE=SSE3 -DCPU_DISPATCH=AVX2 -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_ADE=OFF -DWITH_ITT=OFF -DWITH_QUIRC=OFF -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DOPENCV_DNN_OPENVINO=OFF -DOPENCV_DNN_CUDA=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF -DBUILD_JAVA=OFF
cmake --build "$work/build" --parallel "${JOBS:-2}" --target opencv_test_dnn
mkdir "$work/stock" "$work/candidate"
cp -a "$work/build/lib/"*.so* "$work/stock/"
git -C "$work/source" apply --check "$here/candidate.patch"
git -C "$work/source" apply "$here/candidate.patch"
cmake --build "$work/build" --parallel "${JOBS:-2}" --target opencv_test_dnn
cp -a "$work/build/lib/"*.so* "$work/candidate/"
includes=(-I"$work/build" -I"$work/source/3rdparty/dlpack/include" -I"$here/src")
for m in core imgproc geometry flann dnn imgcodecs; do includes+=("-I$work/source/modules/$m/include"); done
for driver in driver fallback; do
  src="$here/src/driver.cpp"
  [[ $driver == fallback ]] && src="$here/fallback/fallback-driver.cpp"
  g++ -std=c++17 -O3 -DNDEBUG "${includes[@]}" "$src" -L"$work/stock" -Wl,-rpath,"$work/stock" -lopencv_dnn -lopencv_imgproc -lopencv_core -pthread -o "$work/$driver"
done
sha256sum "$work/stock/"*.so.5.2.0 "$work/candidate/"*.so.5.2.0 > "$work/libraries.sha256"
echo "Built at $work; inspect library hashes and run the verification commands in README.md."
