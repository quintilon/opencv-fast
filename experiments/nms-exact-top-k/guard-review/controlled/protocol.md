# `NMSBoxes` guard comparison protocol

The upstream PR head is `e5078fa739b407e97c9b56af4d7ea6760787646c` with parent `9666c64710181c0cf685e5a5edc002ace05a82c1`. The four Release builds use the same source and compiler configuration apart from the ranking selection in `nms.inl.hpp`. The stock reference applies the parent ranking code. The other three builds use exact partial selection with the following guards.

| Arm | Condition on eligible score count `M` and cap `K` |
| --- | --- |
| Current | `M >= 256` and `0 < K <= floor(M/4)` |
| Ratio only | `0 < K <= floor(M/4)` |
| All capped | `0 < K < M` |

The last condition preserves the iterator range and the ordinary sort for uncapped calls or a cap covering the entire list. All variants use the same tie comparator and suppression code. The experimental lookup table and any alternative dispatch stay outside the patch.

The in-tree perf test is a common test binary for the four arms. The controlled driver extends its workload grid around the small-input and large-cap decisions. It measures public `NMSBoxes(Rect)` calls on eight precomputed frames per sample, one OpenCV thread and one pinned logical CPU. The driver includes strict confidence filtering, ranking, greedy suppression and updates to the output vector. Frame generation and digest computation take place outside the timed section. Confidence-equality scores are filtered out. Expected eligible counts are explicit and include up to 8,400 raw scores filtered down to 128 or 255 entries. The workload includes random, ordered and equal scores, positive caps from one to one less than `M`, and uncapped controls.

One matched trial runs five processes in seed-matched order, including two runs of the same current library for A/A. Each of eight blocks runs all five cyclic shifts and their reverses, shuffled by a fixed seed. Every variant appears twice in each position per block, and relative order is balanced for every pair. The program performs a warmup launch per arm before collection. All timing digests must match the stock arm. No observations are excluded. Builds and loaded-library hashes accompany the raw measurements.

The primary comparison is median paired latency `variant / current` for each workload. The analysis reports 95% percentile intervals from 5,000 resamples of whole blocks, and estimates by relative position and for the first and second halves. These are individual intervals on fixed workloads. The 5% latency margin is a practical decision threshold. A workload with a lower interval bound above 1.05 is evidence of a material loss. An interval crossing 1.05 leaves that workload unresolved. Read each result against its A/A interval and check for order or study-half drift before drawing conclusions. Follow-up at an unresolved boundary uses a new schedule recorded separately.

The ratio-only variant is the simpler candidate if the affected small and heavily filtered cases rule out material losses relative to the current guard. The all-capped variant also has to defend above-quarter and near-full caps. The preferred implementation preserves exact output and should stay conservative wherever this experiment identifies an adverse regime. The experiment supports decisions for the tested workloads and toolchain.
