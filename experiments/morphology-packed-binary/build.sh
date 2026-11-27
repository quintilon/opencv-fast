#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
compiler="${CXX:-c++}"
"$compiler" -std=c++17 -O3 -DNDEBUG -march=native -shared -fPIC ellipse_bits.cpp -o libbinary_v2.so
"$compiler" -std=c++17 -O3 -DNDEBUG -march=native -shared -fPIC -DMORPH_DISABLE_SUPPORT_BOUND ellipse_bits.cpp -o libbinary_ablation.so
