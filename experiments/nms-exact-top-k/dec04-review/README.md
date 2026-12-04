# Exact NMS top_k review follow-up

[OpenCV PR #31252](https://github.com/opencv/opencv/pull/31252) · [Selection review](https://github.com/opencv/opencv/pull/31252#discussion_r4785458772) · [Perf fixture review](https://github.com/opencv/opencv/pull/31252#discussion_r4785488825)

The proposed diff uses `nth_element` and prefix sort whenever `0 < top_k < eligible`, removes the now-unreachable resize after stable sort, and changes the fixture to `SANITY_CHECK_NOTHING()`. Apply [the two-file patch](pr-31252.patch) to PR head `4771e309d31113f42ef56dfca94082cc0d3d1c33`. The PR base is `9666c64710181c0cf685e5a5edc002ace05a82c1`. The affected base source and NMS test blobs also matched upstream `5.x` at `b081cec72ba4daa03417760a1cbe973783566a9e` when checked.

## Correctness

Fresh matched stock, guarded and all-capped builds each passed six focused NMS tests and 14 perf fixture smoke cases. The three builds produced byte-identical output for 6,999 ordered public API records and 768 ordered `Rect2d` comparisons on the existing YOLOX proposal corpus from Open Images V7 and Kornos aerial crowd sequences. All timed-case output digests matched, and a separate program built directly from the checked-in fixture setup matched the timed driver's fixture digests. The perf macro leaves output verification to these separate correctness checks.

## Performance

GCC 11.4 Release under WSL2 on one pinned logical CPU of an Intel Core i7-13700T. Three matched builds were compared across 80 balanced groups with an identical-binary guarded A/A control. Each timed call uses public `NMSBoxes(Rect)`. The panel consists of the 14 existing fixture workloads, two previous fallback workloads and a separate descending near-full-cap workload. The 95% intervals are paired block-bootstrap intervals for individual cases.

| Cases | All-capped versus stock | All-capped versus guarded PR |
|---|---:|---:|
| 14 existing fixture cases, largest individual upper bound | −0.39% | +5.77% |
| 8,400 random scores, `top_k=32` | −78.28% [−78.82%, −78.07%] | +4.05% [+2.46%, +5.77%] |
| 128 mixed proposals, `top_k=32` | −19.57% [−19.99%, −19.19%] | −18.84% [−20.02%, −18.32%] |
| 255 equal scores, `top_k=64` | −13.00% [−13.32%, −12.30%] | −12.28% [−13.12%, −11.97%] |
| 385 descending scores, `top_k=384` | +0.78% [−0.15%, +1.88%] | +6.76% [+5.77%, +7.77%] |

The identical-binary control intervals stayed within approximately −1.9% to +1.8%. The 385/384 case took medians of 22.57 µs on stock, 21.43 µs on the guarded PR and 22.71 µs on the all-capped revision. On this host, the all-capped revision clears the 5% stock-relative margin on the tested panel and gives up a measured guarded-build advantage in the near-full descending case. The earlier 6.3% slowdown used the guarded PR as its denominator. The results cover one host and the listed workloads.

The 8,400/32 random fixture was the only fixture with an initial interval crossing +5% versus the guarded PR. A focused retest used the same matched builds, 192 balanced groups and eight times as many calls per sample. It measured **+2.10% [+1.15%, +2.75%]** versus the guarded PR and **−79.70% [−79.77%, −79.55%]** versus stock. The guarded A/A interval was −1.37% to +0.10%. The retest clears the practical 5% margin for this fixture on the measured host. [Focused protocol](focused-fixture-8400/protocol.txt) · [Focused raw samples](focused-fixture-8400/run-20261204/raw.csv) · [Focused summary](focused-fixture-8400/run-20261204/summary.csv)

[Frozen protocol](protocol.txt) · [Raw samples](run-20261204/raw.csv) · [Paired summary and diagnostics](run-20261204/summary.csv) · [Run order](run-20261204/schedule.csv) · [Matched build script](build-and-verify.sh) · [Controlled replay](run-controlled.sh)
