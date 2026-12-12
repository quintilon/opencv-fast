#!/bin/bash
set -euo pipefail
src=$(realpath "$1")
build=$(realpath "$2")
base=${3:-5355937f838f448ebf52a7e4c0da3801a9eaa8d2}
cd "$(dirname "$0")"
mkdir -p bin
git -C "$src" show "$base:modules/dnn/src/nms.cpp" > bin/stock.cpp
# Reuse the actual CMake flags, including the DNN precompiled header if enabled.
python3 - "$build" <<'PY'
import json, shlex, subprocess, sys
from pathlib import Path
entry, = [x for x in json.loads((Path(sys.argv[1])/'compile_commands.json').read_text())
          if x['file'].endswith('/modules/dnn/src/nms.cpp')]
cmd=shlex.split(entry['command'])
cmd[cmd.index('-o')+1]=str(Path('bin/stock.o').resolve())
cmd[cmd.index('-c')+1]=str(Path('bin/stock.cpp').resolve())
subprocess.run(cmd,cwd=entry['directory'],check=True)
PY
nm --defined-only bin/stock.o | awk '$2=="T"{name=$3;gsub("12softNMSBoxes","17softNMSBoxesStock",name);if(name==$3)name="unused_"name; print $3,name}' >bin/rename.txt
objcopy --redefine-syms=bin/rename.txt bin/stock.o bin/paired.o
flags=(-std=c++17 -O2 -DNDEBUG -DNATIVE -I. -I"$build" -Wl,--gc-sections)
for module in core geometry imgproc dnn; do flags+=(-I"$src/modules/$module/include"); done
for file in validation/check validation/ftz validation/fenv validation/handoff validation/zero-tail validation/mxcsr bench/bench bench/stress bench/dense-control; do
    g++ "${flags[@]}" "$file.cpp" bin/paired.o -L"$build/lib" -Wl,-rpath,"$build/lib" -lopencv_dnn -lopencv_geometry -lopencv_imgproc -lopencv_core -o "bin/${file#*/}"
done
