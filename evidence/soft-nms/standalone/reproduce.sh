#!/bin/bash
# Run against a local OpenCV Git repository containing the two pinned revisions.
set -euo pipefail
repo=$(realpath "${1:?OpenCV Git checkout}")
cd "$(dirname "$0")"
out=$(mktemp -d)
echo "Writing to $out"
mkdir -p "$out"/{validation,rerun-logs}
cp api.hpp release.sh "$out/"
cp -r ../bench ../fixtures "$out/"
cp ../validation/{ftz,handoff,zero-tail,mxcsr}.cpp "$out/validation/"
cp check.cpp "$out/validation/"
cp instrument.sh "$out/rerun-logs/"
for version in native native_historical; do
    pin=4071f770472f2157f69f6f67fc3b27c5389c8647
    patch=upstream-5.x.patch
    if [[ "$version" == native_historical ]]; then
        pin=e4f78fbcf1a773fbed69e14500e8b734963eb585
        patch=historical-5.1.0.patch
    fi
    src="$out/$version/upstream"
    dest="$out/applied/$version"
    mkdir -p "$src" "$dest/modules/dnn/src"
    cp -r config error_stubs.cpp "$out/$version/"
    git -C "$repo" archive "$pin" modules/{core,dnn,geometry,imgproc}/include modules/dnn/src | tar -xf - -C "$src"
    cp "$src/modules/dnn/src/nms.cpp" "$dest/modules/dnn/src/"
    git -C "$dest" apply --include=modules/dnn/src/nms.cpp "$PWD/../$patch"
    (cd "$out" && bash release.sh "$version")
    bash "$out/rerun-logs/instrument.sh" "$version"
done
cd "$out"
taskset -c "${CPU:-4}" native/build/bench 21 6731821 main > upstream.csv
taskset -c "${CPU:-4}" native_historical/build/bench 21 6731821 main > historical.csv
