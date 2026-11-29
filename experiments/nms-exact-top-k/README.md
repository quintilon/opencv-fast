# Historical synthetic NMS timing evidence

This package accompanies the exact `top_k` candidate-selection change in OpenCV DNN. The measurements used OpenCV baseline `7236b399b8e29f3821d134f1ef370b35d82483fd` and that baseline plus the two-file patch from candidate `3e0edc0567eaaa88a24d49caf47d325f5c21a2f6`. The patch changes the ranking helper and adds a tie-order test. [Measured upstream baseline](https://github.com/opencv/opencv/commit/7236b399b8e29f3821d134f1ef370b35d82483fd) · [Measured patch](candidate.patch) · [Historical build library hashes](historical-library-sha256.txt)

The driver calls public `NMSBoxes(Rect)` using eight preconstructed synthetic frames per sample. The generator defines the clustered, mixed, separated and score-distribution inputs. Each output digest is checked between arms. Timing covers single-thread per-call latency, with frame generation and digest calculation outside the timed section. [Driver](src/driver.cpp) · [Input generator](src/nms-frames.hpp)

The host was an Intel Core i7-13700T under x86-64 WSL2, with GCC 11.4 Release, OpenCV SSE3 baseline and AVX2 dispatch, and IPP and OpenCL disabled. Processes used WSL logical CPU 0. The timing estimates apply to the measured synthetic inputs on this configuration.

## Broad interleaved replay

[Raw pairs](broad/timing-repeat.csv) · [Triplet schedule](broad/timing-repeat-schedule.csv) · [Summary](broad/timing-repeat-summary.csv) · [Runner](broad/timing-repeat.py) · [Analysis](broad/summarize-timing.py)

There are 36 triplets per workload in six blocks of all six stock-A/stock-B/candidate-C orderings. Each triplet shares an input seed. The predesignated A arm is the denominator of both A/A and A/B comparisons. All 2,088 output digest comparisons matched. The analysis reports medians of paired latency ratios and 95% percentile intervals from 10,000 resamples of matched process pairs. It reports each order separately.

For mixed 8,400-proposal inputs the observed median paired speedups were 4.38× at K=32 (95% interval 4.21–4.52×), 3.34× at K=100 (3.23–3.47×), 1.73× at K=300 (1.67–1.79×), and 1.13× at K=1,000 (1.08–1.15×). Stock/stock median latency ratios ranged from 0.953 to 1.010 across the 29 workloads, and some intervals excluded parity. Therefore small effects are not resolved by this broad run.

## Focused fallback retest

[Frozen protocol](fallback/protocol.txt) · [Raw pairs](fallback/timing.csv) · [Triplet schedule](fallback/schedule.csv) · [Summary and diagnostics](fallback/summary.json) · [Runner](fallback/run.py) · [Analysis](fallback/summarize.py) · [Modified driver](fallback/fallback-driver.cpp)

The retest used the same two historical binaries and two fallback cases, with 128 times the original timed batches and 120 balanced triplets in 20 blocks. All 480 digest comparisons matched. The two prespecified one-sided 97.5% bootstrap upper bounds for the median candidate/stock ratio were 1.0094 and 1.0034, below 1.05; both stock/stock 95% intervals fell within 0.95–1.05. This supports excluding a 5% median slowdown for these two cases on this host, subject to the stated controls and diagnostics. The two cases and the other limits of this inference are in the protocol.

## Reproduce or inspect

The raw summaries can be regenerated using Python 3.12 from the package directory:

```sh
python3 broad/summarize-timing.py --repeat
python3 fallback/summarize.py
```

Both regenerate the included summary values on the original Python version. A timing rerun requires Linux x86-64, Git, CMake, Ninja, GCC, Python 3 and `taskset`. On an idle host, create a new work directory and build the pinned source and candidate using the original configuration flags.

```sh
bash build.sh /path/to/new-work
LD_LIBRARY_PATH=/path/to/new-work/stock /path/to/new-work/driver verify > /path/to/new-work/stock-verify.csv
LD_LIBRARY_PATH=/path/to/new-work/candidate /path/to/new-work/driver verify > /path/to/new-work/candidate-verify.csv
cmp /path/to/new-work/{stock,candidate}-verify.csv
CPU=0 python3 broad/timing-repeat.py /path/to/new-work /path/to/new-broad-output
CPU=0 python3 fallback/run.py /path/to/new-work /path/to/new-fallback-output
```

Both timing runners refuse an existing output directory. Select an available logical CPU and use the same one for all runs. To analyze new outputs, copy the respective analysis script into the new output directory; for the broad run use `python3 summarize-timing.py --repeat` there and for the fallback use `python3 summarize.py`. A new build or host need not reproduce the original latencies or binary hashes. The build/run recipe has not itself been timed or rebuilt as part of this packaging step.

## Refreshed upstream validation

The submission head `e5078fa739b407e97c9b56af4d7ea6760787646c` was rebuilt on upstream `5.x` at `9666c64710181c0cf685e5a5edc002ace05a82c1` using the same Release configuration. The tested source and regression files match the measured patch. Test data came from `opencv_extra` at `422c7cb050448843e8975d2bb1c7f6300ead46f7`. [Upstream base](https://github.com/opencv/opencv/commit/9666c64710181c0cf685e5a5edc002ace05a82c1) · [Submission head](https://github.com/quintilon/opencv-fast/commit/e5078fa739b407e97c9b56af4d7ea6760787646c) · [Test-data revision](https://github.com/opencv/opencv_extra/commit/422c7cb050448843e8975d2bb1c7f6300ead46f7)

The filter `NMS.*:BatchedNMS.*:SoftNMS.*` passed all six tests, including `NMS.TopKPreservesTieOrder`. All 6,999 ordered public-API records matched the preserved stock reference and all 24 cutoff-boundary cases passed. The refreshed run collected correctness results. The timing results in this package use the `7236b399` build pair. [Test output](refresh/nms-tests.txt) · [Directed boundary checks](refresh/boundary-checks.txt) · [Ordered-output digest](refresh/ordered-output.sha256) · [Source and build hashes](refresh/source-and-build-sha256.txt)
