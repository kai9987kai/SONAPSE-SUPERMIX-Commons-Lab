# COMMONS v1 · prospective protocol

The question concerns equal numbers of predicted training bytes for one small UTF-8 GRU. The comparison is preliminary and local to three domains, one frozen partition and one compute budget. The proposal and its thresholds came from Kai Piper's v1 brief. Related work and differences appear in [LINEAGE](docs/LINEAGE.md). The byte predictor never consults the passage library.

## Before looking at real scores

- `configs/sources.json` pins the three archives. Read [DATA_CARD](DATA_CARD.md) for filtering. Prepare once. A global duplicate group cannot straddle partitions. A profile requires three certified inputs, at least two groups in every domain and partition, 64 distinct warm-up windows per source, and full coverage of each prescribed panel. Reduced-source diagnostics stop at staging, audit and local indexing.
- The fixed source order is OER educational material, PEP technical proposals, and Public Domain Review culture and history. Sort documents by source-qualified stable ID. A document gets its own consecutive, non-overlapping target spans. Full training windows use 128 targets. The first input is byte 256 at document start or the byte just before the target span. Shift the remaining 127 by one. Never score or train on IDs or labels. The GRU starts at zero for every window.
- For each panel and domain, use the SHA-256-derived split, domain and panel stream to shuffle the sorted group list and member lists. Cycle fairly across remaining groups and rotate documents within a group. Each document starts at a stable digest-derived window and wraps once. Include partial tails on development and test. Stop exactly at the cap, truncating the final span if needed. Only full windows enter calibration and controller probes. Padding is masked. Frozen byte offsets and lengths are in `panels.json`.
- Real caps per domain are 1,024 probe bytes (8 full windows), 32,768 development bytes, 65,536 sealed test bytes and 4,096 train calibration bytes. Fixture caps are 1,024 / 2,048 / 4,096 / 1,024. Training-only calibration may overlap model fitting. It cannot overlap any holdout. Probes are compiled once per worker and scored under inference mode, before the first update and at every block boundary. They provide three aggregate losses. The controller has no text reader.
- The CPU recipe uses deterministic PyTorch FP32, two intra-op threads, one inter-op thread and no data loader. Model initialization has an isolated SHA-256-derived seed. Training uses the same initial weights and empty optimizer state within a seed. Use the final checkpoint only. See [MODEL_CARD](MODEL_CARD.md) for numerical details.

## Fixed budgets

| Profile | Split scored | Seeds | Updates per arm | Bytes per arm per seed | Total training bytes |
|---|---|---|---:|---:|---:|
| Smoke | Fixture development | 7 | 32 | 32,768 | 262,144 |
| Pilot | Real development | 19 | 512 | 524,288 | 4,194,304 |
| Confirm | Sealed real test | 101, 211, 307, 401, 503 | 1,024 | 1,048,576 | 41,943,040 |

For each seed train A through H in fresh processes sequentially, rotating the starting arm by three positions per seed. The first three blocks are a common seeded permutation of all domains. Each block contains eight optimizer steps of eight windows each. The first post-warm-up draw occurs at block 4. Seeding uses the leading 15 hex digits of SHA-256 over compact UTF-8 JSON arrays. Model, warm-up, selector, replay, generation, and every (source, epoch) permutation have separate streams. Diagnostic alternatives are forced, with no stochastic information returned to the main arm. The controller stream uses one uniform draw per unforced source selection even if probabilities differ. Equal probabilities need not yield identical counts across sources.

| Arm | Selector | Intentional replay |
|---|---|---|
| A | Proportional to full training-window bytes | Off |
| B | Equal | Off |
| C | Adaptive | Off |
| D | Equal | Uniform |
| E | Equal | Priority |
| F | Adaptive | Uniform |
| G | Adaptive | Priority |
| H | Adaptive with rotated credit | Off |

## Progress estimate and replay

After each boundary compute the previous minus current probe BPB vector. Clip components to ±0.10. Smooth the studied row of an initially zero 3 × 3 matrix with weight 0.25 on the clipped changes. H instead updates row (source + 1) modulo 3, including warm-up. Never rotate the actual training windows or the evaluation labels. Utility is the row mean minus half the magnitude of its most negative entry, with zero penalty if none is negative. Apply stable softmax at temperature 0.02 and mix 80% of that result with 20% uniform. Adaptive probabilities have a floor of 1/15 after warm-up. Log one-hot forced choices. All fixed arms also update the diagnostic matrix. Interpret C's matrix as a recent association with the whole optimizer trajectory. It can be affected by noise, training stage or momentum. Replay arms measure a combination of fresh and revisited windows.

For each source use a NumPy permutation stream that exhausts its queue before reshuffling. Ordinary repeats after a cycle and explicit replay are counted separately. After warm-up, D, E, F and G replace the eighth target window in each update with an earlier window in the chosen domain. Exclude the current seven IDs, then draw before admission. Eligibility failure falls back to the queue, is logged, and fails matched verification. A FIFO per source holds up to 256 unique IDs with first and last step, replay count and pre-update window BPB estimate. Refresh with EMA weight 0.25 without moving an existing key. Uniform draws weight all eligible IDs equally. Priority sorts by descending loss, ascending integer ID for ties, with 80% inverse-square-root rank mass and 20% uniform. The audit reports rank, collision concentration, unique replay count, maximum hits and quality flags in the highest-loss decile. Loss is a signal of difficulty. It cannot establish truth or corruption.

## Decision rule fixed before confirmation

For each domain, divide summed negative natural log likelihood by valid byte count and ln(2). Macro BPB is the unweighted mean of those three values. Pooled BPB and pooled top-1 accuracy weight bytes directly. Byte perplexity is 2 raised to BPB. It is not comparable to wordpiece perplexity.

The sole primary comparison is paired final FP32 gain B minus C in macro BPB. Report each of the five differences, their mean, median, minimum, maximum, positive and negative counts, and exact ties. The relative geometric-mean byte perplexity reduction in percent is 100 × (1 − 2^(−mean gain)). A 5% reduction would take about 0.0740 BPB.

**Promising on this budget** requires all four tests.

1. Mean gain ≥ 0.020 BPB.
2. C wins on at least four of five seeds.
3. The maximum domain mean change C minus B ≤ 0.030 BPB.
4. Median paired training wall time C/B ≤ 1.15.

A negative mean is adverse. A nonnegative result that misses any requirement is inconclusive. Missing, corrupt or incomplete arms have no verdict. Do not revise thresholds, choose a checkpoint or select a compression setting on sealed observations. The exact two-sided paired sign test drops exact ties and doubles the smaller binomial tail at p = 0.5, capped at 1. Five unanimous wins still give 0.0625. These seeds are five model-training repetitions on one partition. There is no independent corpus replication and no byte-level replication claim.

Exploratory gains are A−C, H−C, B−G, B−D, B−E, C−F, C−G, D−E and F−G. Interaction is (F−G)−(D−E). The G versus B contrast alone cannot attribute a difference. A close H challenges the feedback-attribution story. A better A challenges the value of adaptation versus simple proportional sampling.

## Costs, isolation and lock

- Each arm's wall and process CPU clocks include initial and boundary probes, queue and policy work, optimizer updates, event logging, and checkpoint writes. Peak working set on Windows or ru_maxrss on Linux includes the fresh process and loaded arrays. Interpreter startup, data loading, model initialization and final development scoring are outside the paired interval. The suite wall time includes those tasks. Measure disposable B with and without probes, including otherwise identical queue, diagnostic and checkpoint work. The short overhead estimate is noisy.
- `estimate` prints full costs and times four disposable blocks per condition. The CLI defaults are 30 training minutes per session and 2,048 MiB for working data, excluding the Python environment. The time limit stops at a committed boundary. Explicit limits enter the lock. The study can be resumed across sessions. Frozen estimates are projections, not observed performance.
- C pilot block 32 has a full snapshot. Separately clone it three times and force block 33 from each domain. Compare the pre-existing draw, each independent development score, and regret versus the best observed branch. Re-run the entire unchanged suffix in isolation, requiring exact decisions, losses, model and optimizer hashes. Count this work outside the pilot. A single decision does not verify a general advantage.
- `protocol.lock.json` freezes the training/evaluation source file digests, complete settings, profile budgets, seed and order plan, source revisions, split and panel digests, CPU software stack, endpoint, thresholds and resource limits. The code identity covers the numerical pipeline listed in `commons_lab/protocol.py`. Browser, presentation, CLI dispatch and compression tools are separately inventoried in the source archive. The local dataset location is relative to the run and excluded from its scientific identity.
- All final hashes must be present before the single evaluation phase. The evaluator logs test opens and stores one result per frozen checkpoint with raw counters. The local marker binds retries to this run. Preserve that marker. Checksums catch accidental change and do not authenticate hostile edits. Never present a re-preparation of already inspected test documents as a fresh evaluation.
- No retention experiment is part of v1. Any future retention claim requires fixed domain phases, a return to an earlier domain and final minus best earlier phase-end BPB on identical panels. No live training, WASM acceleration or external integration is assumed.

## Change log

1. The two-sampler wiring run used synthetic data only. The eight-arm fixture exposed identical B/C choices at the smoke seed. No controller setting was chosen from that tie.
2. Before any real fitting, the first split audit found 54 cross-split occurrences of aligned 512-byte spans. Added content-defined anchors, retained the split seed, prepared again, and reran the fixture. The resulting real split has no such residual occurrence in the audit. The fixture event logs and model hashes were unchanged. See [Data card](DATA_CARD.md) for the mechanism and its limits.
3. Pilot, preflight and confirmation used the same engine digest `48581a80845efa5679f934284b273d3ee2bef3ae48b1d877b0eacd110d92d481`. The standalone report command needed a CLI dispatch correction. No optimization rule, controller, model, split, scoring code, checkpoint selection or threshold changed in response to the pilot.
4. The projected 4,216.6-second training time exceeded one default 30-minute session. Before confirmation, the session ceiling was explicitly set to 240 minutes. The 2,048 MiB data budget, training bytes and CPU settings were retained. The protocol identity is `79b294873f6c56aa466fe7878589fb6a3e6f769e17267336ba2d6a0b09017a44`.
5. Presentation updates include the effective session limit in the public receipt alongside the unmodified defaults. The additional standard-library checker replays the selection arithmetic from aggregate measurements. The CLI doctor validates the typed recipe. None of these changes affect the numerical engine.
6. Short disposable overhead estimates disagreed in sign. A supplementary alternating-order timing control uses eight off/on pairs on a single seed-9001 B trajectory of 64 updates. It is outside the primary study and uses training and probe partitions only. It cannot change the paired time criterion.
