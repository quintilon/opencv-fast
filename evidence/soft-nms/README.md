# Exact Soft-NMS for OpenCV DNN

This branch records a fork review of the CPU implementation of `cv::dnn::softNMSBoxes`. The code change is isolated in [2edac95954a3](https://github.com/quintilon/opencv-fast/commit/2edac95954a3b58065dcfd3e830f92c25bddb87f) and the preceding three commits. [Review the full change](https://github.com/quintilon/opencv-fast/compare/5355937f838f448ebf52a7e4c0da3801a9eaa8d2...2edac95954a3b58065dcfd3e830f92c25bddb87f).

[Algorithm and controls](METHOD.md) · [Reproduction](REPRODUCE.md) · [118-setting matrix](results/summary.csv) · [Longer follow-ups](results/followups.log) · [Dispatch stress](results/stress.log)

## Paired results

Each factor compares the stock call with the changed call for the same build and inputs. A factor above one is faster. The trace column gives the median of 48 per-setting medians across eight detector traces, six images, three cutoffs and two methods. The mixed synthetic input has 8,400 proposals and a cap of 300.

| Build and raw pairs | Trace median | Traces faster | Mixed linear | Mixed Gaussian | Below parity across all 118 |
|---|---:|---:|---:|---:|---:|
| [Fork, linked, -O2](results/primary.csv) | 28.01× | 48/48 | 94.81× | 21.46× | 2 |
| [Fork repeat, linked, -O2](results/holdout.csv) | 30.05× | 48/48 | 84.05× | 20.87× | 1 |
| [Upstream 5.x, standalone, -O3](results/upstream.csv) | 10.02× | 48/48 | 65.35× | 18.41× | 4 |
| [5.1.0, standalone, -O3](results/historical.csv) | 9.94× | 48/48 | 69.24× | 18.60× | 6 |

The capped Gaussian stress case with nine outliers measured 0.982× in 11 pairs, with individual values from 0.952× to 0.997×. The uncapped median was 1.005×. This small capped loss and the shared host warrant a dedicated hardware rerun.

The estimates depend on compiler flags, build, linkage and host load. The two standalone builds use the original research flags. These numbers measure the suppression call alone. Neither model normally uses Soft-NMS, and the traces cannot establish a detector throughput improvement.

## Regression review

The table retains every setting below parity in at least one main run. Each cell gives the median paired ratio. The [complete results](results/summary.csv) include original times, descriptive intervals and absolute differences. A cap of zero means uncapped.

| Setting | N | Cap | Cutoff | Decay | Fork | Repeat | 5.x | 5.1.0 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| tiny | 1 | 1 | 0.25 | linear | 1.0182× | 1.0214× | 0.9923× | 0.9795× |
| tiny | 1 | 1 | 0.25 | gaussian | 1.0401× | 1.0195× | 0.9692× | 0.9684× |
| tiny | 8 | 0 | 0.25 | linear | 1.0115× | 1.0114× | 0.9845× | 1.0024× |
| tiny | 8 | 0 | 0.25 | gaussian | 1.0380× | 1.0377× | 0.9663× | 0.9736× |
| tf | 38 | 0 | 0.01 | linear | 0.9879× | 1.0132× | 1.0148× | 0.9743× |
| tf | 38 | 0 | 0.01 | gaussian | 0.9998× | 0.9998× | 1.0182× | 0.9965× |
| duplicates | 8400 | 300 | 0.25 | linear | 1.2803× | 1.0833× | 1.1246× | 0.9964× |

The earlier two-cluster regression motivated a final change to order fully suppressed scores directly. Longer linked runs used 61 pairs each. Brackets give the 23rd and 39th ordered ratios. Positive time changes are slower.

```text
giants/512/0/0/linear  1.7221x [1.7026, 1.7395]  median change -690.788 us
two/1024/0/0/linear  20.7379x [20.3699, 21.4219]  median change -3337.345 us
identical/4096/0/0/linear  438.6273x [407.3692, 459.0847]  median change -102101.489 us
```

[Raw two-cluster pairs](results/two.csv) · [Large overlapping boxes](results/giants.csv) · [Identical boxes](results/dense-control.csv) · [Adversarial layouts](results/stress.csv)

## Correctness and scope

- The [linked test runner](results/tests.log) passed 11 tests. The [perf runner](results/perf.log) exercised 12 Soft-NMS cases and 11 existing top-k controls.
- The [linked differential run](results/check.log) passed 13,841 comparisons. Standalone tests passed the same count on each pin at -O3 and under [5.x sanitizers](results/pins/native-sanitizers.log) and [5.1.0 sanitizers](results/pins/native_historical-sanitizers.log). Leak detection was disabled.
- The directed checks cover [heap handoff](results/handoff.log), [denormal modes](results/ftz.log), [standard rounding](results/zero-tail.log) and [x86 SIMD rounding](results/mxcsr.log). The [underflow probe](results/fenv.log) preserves returned values but changes floating-point status and errno.
- The linked run uses [fork base 5355937](https://github.com/quintilon/opencv-fast/commit/5355937f838f448ebf52a7e4c0da3801a9eaa8d2). The [upstream patch](upstream-5.x.patch) targets [4071f770472f](https://github.com/opencv/opencv/commit/4071f770472f2157f69f6f67fc3b27c5389c8647). The [historical patch](historical-5.1.0.patch) targets [e4f78fbcf1a7](https://github.com/opencv/opencv/commit/e4f78fbcf1a773fbed69e14500e8b734963eb585).
- This evidence covers GCC 14.2 on one shared x86-64 Linux host. Another compiler, non-x86 hardware, dedicated performance measurements and human review remain open. The two standalone configurations use stubs for two Core errors. Only the fork was tested through linked OpenCV runners.

