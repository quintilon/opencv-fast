# Reproduce the Soft-NMS comparison

Run from this directory on Linux x86-64 with GCC, GNU binutils, CMake, Ninja, Python 3, Bash and taskset. The source checkout must contain the fork topic commit and its original base. Set CPU to an allowed logical processor. Keep a clean copy of the recorded measurements because the scripts overwrite result files.

## Linked fork

Check out the topic commit identified in the [report](README.md) in a separate worktree. For the ONNX test use opencv_extra at 8044e5099303044e14312b13557c0da98a379bee. The three YAML reference files used here are also included under fixtures and come from 0727b96905fadb9a4dc586d0b31124738c0956fa.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
export CPU=4
src=/path/to/topic-checkout
build=/path/to/empty-build
export OPENCV_TEST_DATA_PATH=/path/to/opencv_extra/testdata
bash configure.sh "$src" "$build"
cmake --build "$build" --parallel 8 --target opencv_test_dnn opencv_perf_dnn
"$build/bin/opencv_test_dnn" --gtest_filter='SoftNMS.*:NMS.*:BatchedNMS.*'
"$build/bin/opencv_perf_dnn" --gtest_filter='*SoftNMSBoxes*:*NMSBoxesTopK*' --perf_min_samples=5 --perf_max_samples=10 --perf_force_samples=5
bash build-pair.sh "$src" "$build"
bin/check --full
bin/ftz --flush-modes
bin/handoff
bin/zero-tail
bin/mxcsr
bin/fenv
bash benchmark.sh
```

The executable reports include the original checkout plus local modifications as 5355937-dirty. The Git tree was verified before publication. The perf runner warned that the optional perf/dnn.xml baseline was absent. The 23 performance tests use generated inputs and are execution checks with short samples. No XML parity claim is made. The independent paired timings in results drive the speedup comparisons.

## Upstream and release baselines

The standalone helper accepts a Git checkout containing both pinned upstream commits, exports the relevant sources into a temporary directory, and prints its location. It leaves the checkout untouched. The two patches target different revisions. The release patch contains only the implementation. The current patch also contains the registered test and performance changes.

```bash
CPU=4 bash standalone/reproduce.sh /path/to/opencv
```

Copy the generated upstream.csv and historical.csv from the printed directory into results after checking both runs completed. Then run `python3 analyze.py primary holdout upstream historical` to regenerate the combined table. The test fixture images and weights are unnecessary for replay. See [the method](METHOD.md) for the controls and limitations.
