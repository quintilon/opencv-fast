# Review of the exact `top_k` cutoff

The review asks whether the 256-eligible-score cutoff is useful, and whether a cap-ratio gate is needed at all. Four builds share upstream PR head `e5078fa739b407e97c9b56af4d7ea6760787646c` and the same Release configuration. Only the ranking block in `nms.inl.hpp` differs. [Review comment](https://github.com/opencv/opencv/pull/31252#discussion_r4736829927) · [Frozen protocol](controlled/protocol.md)

| Arm | Ranking path |
| --- | --- |
| Stock | Stable sorting followed by the existing cap. |
| Current | Exact partial selection at `M >= 256` and `0 < K <= floor(M/4)`. |
| Ratio only | Exact partial selection at `0 < K <= floor(M/4)`. |
| All capped | Exact partial selection at `0 < K < M`. |

`M` is the number of scores above the confidence threshold and `K` is `top_k`. A cap outside `0 < K < M` uses the existing full ordering. The measured libraries have different DNN hashes. The other OpenCV libraries and the test and measurement executables are identical across arms.

All four builds passed six NMS-family tests and produced identical ordered vectors in 6,999 public API records. The proposed `NMSBoxesTopK` in-tree fixture compiled and executed its 14 cases on every arm. The perf smoke runs reported a missing stored `dnn.xml` sanity baseline. Separate ordered-output checks underpin the correctness comparison. [Perf fixture](perf_nms.cpp) · [Reference test log](tests-stock.txt) · [All-capped test log](tests-ungated.txt)

## Controlled comparison

On Linux x86-64 under WSL2 with GCC 11.4 Release, a 32-workload run used 80 matched groups, including duplicate current arms. The groups produced 12,800 timing observations. All output digests agreed. The current/current point medians were near unity and all 32 A/A upper bounds were at most 1.023.

| Eligible scores, cap and order | Ratio-only/current | All-capped/current |
| --- | ---: | ---: |
| 128, 32, random | 0.888 [0.857–0.914] | 0.688 [0.675–0.698] |
| 255, 63, random | 0.867 [0.859–0.878] | 0.780 [0.769–0.790] |
| 255, 63, ascending | 1.210 [1.202–1.220] | 0.934 [0.927–0.945] |
| 255, 63, equal | 1.231 [1.210–1.253] | 0.924 [0.920–0.932] |
| 8,400, 300, mixed random | 1.036 [1.025–1.042] | 1.015 [1.005–1.023] |
| 8,400, 8,399, clustered random | 1.092 [1.071–1.102] | 1.027 [1.025–1.035] |

Ratios below one mean lower latency. Brackets contain individual, paired 95% block-bootstrap intervals. For all-capped selection, 22 intervals fall below parity and all 32 individual upper bounds fall below the prespecified 1.05 margin. Ratio-only crosses the 5% threshold in 19 workloads, including some workloads with the same ranking route as current. Build code generation and layout can influence timings even where the logical route is identical. [Raw run](controlled/run-20261130/raw.csv) · [Schedule](controlled/run-20261130/schedule.csv) · [All intervals and order diagnostics](controlled/run-20261130/summary.csv)

## Near-full confirmation

The 15-case confirmation used 60 matched groups, fresh seeds and additional order and cap combinations from the same synthetic generator family. The all-capped arm at 384 descending scores with `K=383` measured 1.047 [1.035–1.061]. Its interval crossed the 5% margin and the estimate varied by execution order. All digests matched. [Protocol](holdout-highcap/protocol.txt) · [Raw run](holdout-highcap/run-20261130/raw.csv) · [Summary](holdout-highcap/run-20261130/summary.csv)

The focused retest used 120 matched groups and longer timing batches for descending scores, clustered boxes and caps around the unresolved case. All 2,400 timing observations had matching digests per group and the four current/current intervals were within 0.986–1.008.

| Eligible scores and cap | All-capped/current |
| --- | ---: |
| 383, 382 | 1.054 [1.046–1.059] |
| 384, 383 | 1.048 [1.036–1.056] |
| 385, 384 | 1.063 [1.054–1.070] |
| 384, 384 | 0.994 [0.982–1.001] |

The 384/383 result remains unresolved at 5%. The 385/384 case supports a greater-than-5% median loss on this host. **Keep the current guard in PR #31252.** Ratio-only introduces losses in the small-score cases, and all-capped selection introduces a near-full-cap loss. The measurements describe these binary builds and synthetic workloads on one host. [Focused protocol](focused-384/protocol.txt) · [Raw retest](focused-384/run-20261130/raw.csv) · [Schedule](focused-384/run-20261130/schedule.csv) · [Summary and diagnostics](focused-384/run-20261130/summary.csv)

## Reproduce

Checkout the pinned PR head and copy `perf_nms.cpp` to `modules/dnn/perf/`. Use the adjacent timing package's CMake options with `BUILD_PERF_TESTS=ON`. Build each variant from the guard table above by changing the ranking block in `modules/dnn/src/nms.inl.hpp`, preserving each build's shared libraries in its own `stock`, `current`, `ratio` or `ungated` directory before rebuilding. The stock arm uses the base `9666c647` ranking header. All four arms use one `opencv_perf_dnn` executable under the appropriate `LD_LIBRARY_PATH`, with `--gtest_filter='*NMSBoxesTopK*'`. [Build options](../build.sh)

Compile the chosen standalone `driver.cpp` with `-std=c++17 -O3 -DNDEBUG` and the same OpenCV headers and library flags as the timing package. Run the `measure.py` next to that driver with the executable, variant directory and a new output directory. Select an available CPU using `--cpu`. The runner defaults record each study's block count and seeds. Run `python3 controlled/summarize.py <output-directory>/raw.csv` to regenerate the per-case intervals.
