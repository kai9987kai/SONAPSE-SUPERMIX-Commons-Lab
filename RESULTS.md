# Results · adverse mean effect

Generated from the complete run receipts with `python tools/results.py`. The independent arithmetic check in `tools/recheck.py` needs only the standard library and the corresponding import files. This check is local reproducibility. No external replication was performed.

## Sealed comparison

| Seed | B BPB | C BPB | B−C BPB | Time C/B |
| --- | ---: | ---: | ---: | ---: |
| 101 | 2.973249 | 2.990747 | -0.017498 | 1.102 |
| 211 | 2.981738 | 2.995557 | -0.013819 | 0.567 |
| 307 | 2.987838 | 3.003687 | -0.015849 | 1.007 |
| 401 | 2.984076 | 2.980829 | +0.003248 | 0.984 |
| 503 | 2.988026 | 2.971250 | +0.016776 | 1.014 |

Mean gain -0.005428 BPB, median -0.013819, range [-0.017498, +0.016776]. C won 2, lost 3 and tied 0. Geometric-mean byte perplexity rose by 0.377%.

| Frozen test | Measured | Requirement | Result |
| --- | ---: | ---: | ---: |
| Mean BPB gain | -0.005428 | ≥ 0.020 | Missed |
| C wins | 2 | ≥ 4 | Missed |
| Largest domain worsening | 0.052482 | ≤ 0.030 | Missed |
| Median paired time ratio | 1.007057 | ≤ 1.15 | Met |

**Adverse mean effect.** Two-sided exact paired sign test p = 1.00000, excluding exact ties. Even five wins give 0.0625. The seeds repeat training on one frozen split. No statistical significance or independent replication is claimed.

Mean domain changes C minus B, positive is worse. OER -0.057106 BPB, PEP +0.052482 BPB, PDR +0.020908 BPB.

### Exploratory contrasts

For each X−Y pair, a positive difference means Y had lower BPB.

| BPB contrast | Mean | Median | Positive | Ties | Per seed in the order above |
| --- | ---: | ---: | ---: | ---: | ---: |
| (F-G)-(D-E) | -0.004124 | -0.000563 | 2 | 0 | -0.00509 · -0.00056 · -0.02190 · +0.00052 · +0.00641 |
| A-C | +0.002260 | -0.012309 | 2 | 0 | -0.01231 · -0.01345 · -0.01418 · +0.02175 · +0.02949 |
| B-D | -0.007382 | -0.006213 | 1 | 0 | -0.01662 · +0.00133 · -0.01095 · -0.00621 · -0.00446 |
| B-E | -0.005189 | -0.002502 | 1 | 0 | -0.02232 · +0.00727 · -0.00179 · -0.00250 · -0.00660 |
| B-G | -0.012024 | -0.020042 | 1 | 0 | -0.02067 · -0.00089 · -0.02288 · -0.02004 · +0.00436 |
| C-F | -0.004665 | +0.005705 | 3 | 0 | +0.00763 · +0.00755 · +0.00571 · -0.02752 · -0.01668 |
| C-G | -0.006596 | -0.007033 | 1 | 0 | -0.00317 · +0.01293 · -0.00703 · -0.02329 · -0.01241 |
| D-E | +0.002193 | +0.003711 | 3 | 0 | -0.00570 · +0.00594 · +0.00916 · +0.00371 · -0.00214 |
| F-G | -0.001931 | +0.004234 | 3 | 0 | -0.01079 · +0.00537 · -0.01274 · +0.00423 · +0.00427 |
| H-C | +0.019276 | +0.008326 | 3 | 0 | +0.05528 · -0.00273 · -0.01343 · +0.00833 · +0.04893 |

Compared with deliberately misassigned feedback H, C won 3 of 5 pairs. H minus C averaged +0.019276 BPB. This comparison is exploratory and shares the same split.

D and E compare uniform and priority replay under equal sampling. F and G repeat that comparison under adaptation. The interaction is (F−G)−(D−E). G versus B alone cannot isolate a replay benefit.

### Domain trade-offs

Here positive C−B means worse prediction for C. The domain guard compares means across seeds.

| Domain | B BPB | C BPB | C−B change | C wins | Change by seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| OER | 2.974470 | 2.917364 | -0.057106 | 5 | -0.03967 · -0.03709 · -0.06165 · -0.05094 · -0.09617 |
| PEP | 2.989179 | 3.041662 | +0.052482 | 1 | +0.00627 · +0.10034 · +0.11658 · +0.04184 · -0.00262 |
| PDR | 2.985307 | 3.006216 | +0.020908 | 3 | +0.08590 · -0.02179 · -0.00738 · -0.00064 · +0.04846 |

### Controller feedback versus test loss

| Seed | B blocks OER / PEP / PDR | C blocks OER / PEP / PDR | Final probe B−C | Test B−C |
| --- | ---: | ---: | ---: | ---: |
| 101 | 41 / 45 / 42 | 65 / 43 / 20 | -0.013012 | -0.017498 |
| 211 | 43 / 45 / 40 | 51 / 46 / 31 | -0.006384 | -0.013819 |
| 307 | 39 / 38 / 51 | 64 / 31 / 33 | +0.022462 | -0.015849 |
| 401 | 47 / 43 / 38 | 77 / 25 / 26 | +0.008576 | +0.003248 |
| 503 | 33 / 44 / 51 | 61 / 40 / 27 | +0.040918 | +0.016776 |

The mean terminal controller-probe gain was +0.010512 BPB. The corresponding sealed gain was -0.005428 BPB. This comparison is descriptive and was added after scoring. Each controller probe uses only eight windows per domain and is revisited throughout training. It is an input to the selector. It cannot substitute for the separate test endpoint.

### Means by arm

| Arm | Macro BPB | Pooled BPB | OER | PEP | PDR | Pooled top-1 | Mean pooled byte PPL | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2.99067 | 2.99067 | 2.90569 | 3.05128 | 3.01505 | 42.76% | 7.949 | 87.91 |
| B | 2.98299 | 2.98299 | 2.97447 | 2.98918 | 2.98531 | 42.75% | 7.906 | 94.13 |
| C | 2.98841 | 2.98841 | 2.91736 | 3.04166 | 3.00622 | 42.88% | 7.936 | 89.93 |
| D | 2.99037 | 2.99037 | 2.98556 | 2.99717 | 2.98837 | 42.57% | 7.947 | 83.73 |
| E | 2.98817 | 2.98817 | 2.98505 | 2.99322 | 2.98625 | 42.52% | 7.935 | 77.47 |
| F | 2.99308 | 2.99308 | 2.91893 | 3.05186 | 3.00845 | 42.71% | 7.962 | 55.95 |
| G | 2.99501 | 2.99501 | 2.92785 | 3.04713 | 3.01005 | 42.57% | 7.973 | 53.87 |
| H | 3.00769 | 3.00769 | 3.05253 | 2.88039 | 3.09015 | 42.64% | 8.044 | 56.61 |

Reference losses on this panel were 8.0 BPB for uniform and 3.79459 macro BPB for the smoothed train-only bigram. Full [per-seed counters, timings and exposure](docs/CONFIRM_RUNS.md).

| Arm | Unique | Queue repeats | Intentional replay | OER / PEP / PDR | Median B/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,048,576 | 0 | 0 | 58.0% / 27.0% / 15.0% | 11,928 | 376.7 |
| B | 1,048,576 | 0 | 0 | 31.7% / 33.6% / 34.7% | 11,140 | 376.4 |
| C | 1,048,576 | 0 | 0 | 49.7% / 28.9% / 21.4% | 11,660 | 376.6 |
| D | 920,576 | 0 | 128,000 | 31.7% / 33.6% / 34.7% | 12,523 | 377.0 |
| E | 920,576 | 0 | 128,000 | 31.7% / 33.6% / 34.7% | 13,536 | 376.7 |
| F | 920,576 | 0 | 128,000 | 50.5% / 27.7% / 21.9% | 18,741 | 376.8 |
| G | 920,576 | 0 | 128,000 | 50.8% / 26.6% / 22.7% | 19,466 | 376.6 |
| H | 1,048,576 | 0 | 0 | 20.6% / 55.0% / 24.4% | 18,524 | 377.5 |

Exposure figures are means per run rounded to the nearest byte. Each arm used 1,048,576 training bytes, 396,288 probe bytes and 196,608 evaluation bytes per seed. There were 0 replay fallbacks. Suite wall time including startup was 3,207.3 s. Paired training intervals summed to 2,981.6 wall seconds and 5,363.7 process CPU seconds. The largest fresh-process peak was 377.5 MiB.

The separate read-only scoring phase took 161.3 s. All 40 checkpoint hashes were recorded before opening the test text.

### Replay concentration and quality flags

| Arm | Mean distinct replays | Max hits | Mean HHI | Code | Boilerplate | Encoding flag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 936.6 | 3 | 0.00113 | 28.30% → 38.61% | 1.64% → 2.02% | 0.80% → 1.32% |
| E | 918.4 | 5 | 0.00118 | 28.28% → 38.59% | 1.61% → 2.00% | 0.81% → 1.49% |
| F | 936.6 | 4 | 0.00113 | 24.34% → 36.32% | 2.55% → 2.12% | 1.19% → 1.17% |
| G | 918.4 | 4 | 0.00118 | 23.54% → 34.54% | 2.52% → 2.24% | 1.16% → 1.37% |

Flag columns compare all presentations → highest-loss decile. A whole-document flag may refer to text outside the sampled window. HHI sums squared replay shares by source and ID. These descriptive flags cannot diagnose factuality or validate retention.

## Pilot · development only

| Seed | B BPB | C BPB | B−C BPB | Time C/B |
| --- | ---: | ---: | ---: | ---: |
| 19 | 3.311492 | 3.283212 | +0.028281 | 0.810 |

Mean gain +0.028281 BPB, median +0.028281, range [+0.028281, +0.028281]. C won 1, lost 0 and tied 0. Geometric-mean byte perplexity fell by 1.941%.

| Arm | Macro BPB | Pooled BPB | OER | PEP | PDR | Pooled top-1 | Mean pooled byte PPL | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 3.27672 | 3.27672 | 3.23318 | 3.34829 | 3.24869 | 37.14% | 9.691 | 74.09 |
| B | 3.31149 | 3.31149 | 3.27580 | 3.45004 | 3.20863 | 36.94% | 9.928 | 74.15 |
| C | 3.28321 | 3.28321 | 3.23641 | 3.36327 | 3.24996 | 37.26% | 9.735 | 60.05 |
| D | 3.31214 | 3.31214 | 3.27773 | 3.45985 | 3.19883 | 36.77% | 9.932 | 73.22 |
| E | 3.31413 | 3.31413 | 3.27950 | 3.46035 | 3.20253 | 36.59% | 9.946 | 91.45 |
| F | 3.28158 | 3.28158 | 3.24129 | 3.41432 | 3.18914 | 37.27% | 9.724 | 94.64 |
| G | 3.28599 | 3.28599 | 3.24178 | 3.41999 | 3.19621 | 37.25% | 9.754 | 58.53 |
| H | 3.30626 | 3.30626 | 3.33083 | 3.31104 | 3.27692 | 37.37% | 9.892 | 62.66 |

Reference losses on this panel were 8.0 BPB for uniform and 3.79157 macro BPB for the smoothed train-only bigram. [All pilot runs](docs/PILOT_RUNS.md).

| Arm | Unique | Queue repeats | Intentional replay | OER / PEP / PDR | Median B/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 524,288 | 0 | 0 | 53.1% / 26.6% / 20.3% | 7,076 | 375.4 |
| B | 524,288 | 0 | 0 | 29.7% / 29.7% / 40.6% | 7,070 | 377.0 |
| C | 524,288 | 0 | 0 | 39.1% / 35.9% / 25.0% | 8,731 | 376.1 |
| D | 461,824 | 0 | 62,464 | 29.7% / 29.7% / 40.6% | 7,161 | 374.3 |
| E | 461,824 | 0 | 62,464 | 29.7% / 29.7% / 40.6% | 5,733 | 375.9 |
| F | 461,824 | 0 | 62,464 | 35.9% / 37.5% / 26.6% | 5,540 | 375.8 |
| G | 461,824 | 0 | 62,464 | 35.9% / 37.5% / 26.6% | 8,957 | 376.4 |
| H | 524,288 | 0 | 0 | 15.6% / 40.6% / 43.8% | 8,367 | 376.2 |

Exposure figures are means per run rounded to the nearest byte. Each arm used 524,288 training bytes, 199,680 probe bytes and 98,304 evaluation bytes per seed. There were 0 replay fallbacks. Suite wall time including startup was 694.3 s. Paired training intervals summed to 588.8 wall seconds and 575.6 process CPU seconds. The largest fresh-process peak was 377.0 MiB.

### Pilot branch · C after block 32

| Next source | Probability | Before BPB | After BPB | Gain BPB |
| --- | ---: | ---: | ---: | ---: |
| oer | 0.31144 | 3.637018 | 3.624957 | +0.012061 |
| pep | 0.39922 | 3.637018 | 3.625322 | +0.011697 |
| pdr | 0.28934 | 3.637018 | 3.629511 | +0.007507 |

The actual draw was **pdr**. The lowest measured one-block BPB came from **oer**. Excess loss was 0.004555 BPB. The three alternatives used 24,576 extra training bytes and 10.69 s. Replaying the remaining 32 unmodified blocks cost 27.86 s. The unchanged suffix matched exactly. No branch measurement entered a policy update. This single development decision cannot establish a general advantage.

### Matched pilot exports

| State | Format | Bytes | Dev BPB | Δ BPB | Max Py error | ms/byte | Peak MiB | Invalid / 288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | fp32 | 322,969 | 3.311492 | +0.000000 | 0.00e+00 | 0.599 | 309.1 | 1 |
| B | int8 | 86,389 | 3.311453 | -0.000040 | 0.00e+00 | 0.580 | 317.1 | 1 |
| B | int4 | 46,405 | 3.345888 | +0.034395 | 0.00e+00 | 0.579 | 317.4 | 0 |
| B | mixed | 58,742 | 3.324416 | +0.012924 | 0.00e+00 | 0.633 | 317.4 | 1 |
| C | fp32 | 322,969 | 3.283212 | +0.000000 | 0.00e+00 | 0.451 | 309.2 | 0 |
| C | int8 | 86,389 | 3.284043 | +0.000831 | 0.00e+00 | 0.671 | 317.2 | 0 |
| C | int4 | 46,405 | 3.305580 | +0.022368 | 0.00e+00 | 0.495 | 317.5 | 0 |
| C | mixed | 58,742 | 3.292646 | +0.009435 | 0.00e+00 | 0.453 | 317.5 | 0 |

The INT8 cap calculation for mixed precision includes all metadata and scales. The mixed limit is 64,791 bytes. All formats expand to 322,176 FP32 tensor bytes before PyTorch execution. Runtime errors compare the clean Python reader to corresponding dequantized tensors. Quantization deltas compare to the original fitted state. The three 96-byte samples per state and format are in the local .runtime.json files with their hex buffers. Small storage alone implies no inference speedup.

## Synthetic checks

| Arm | Macro BPB | Pooled BPB | OER | PEP | PDR | Pooled top-1 | Mean pooled byte PPL | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 4.56694 | 4.56694 | 4.24749 | 4.91809 | 4.53524 | 22.51% | 23.702 | 3.36 |
| B | 4.56694 | 4.56694 | 4.24749 | 4.91809 | 4.53524 | 22.51% | 23.702 | 4.79 |
| C | 4.56694 | 4.56694 | 4.24749 | 4.91809 | 4.53524 | 22.51% | 23.702 | 5.15 |
| D | 4.56573 | 4.56573 | 4.24645 | 4.91918 | 4.53155 | 22.49% | 23.682 | 5.06 |
| E | 4.56648 | 4.56648 | 4.24618 | 4.91697 | 4.53629 | 22.49% | 23.694 | 7.89 |
| F | 4.56573 | 4.56573 | 4.24645 | 4.91918 | 4.53155 | 22.49% | 23.682 | 5.15 |
| G | 4.56648 | 4.56648 | 4.24618 | 4.91697 | 4.53629 | 22.49% | 23.694 | 3.88 |
| H | 4.56694 | 4.56694 | 4.24749 | 4.91809 | 4.53524 | 22.51% | 23.702 | 5.21 |

| Arm | Unique | Queue repeats | Intentional replay | OER / PEP / PDR | Median B/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 32,768 | 0 | 0 | 50.0% / 25.0% / 25.0% | 9,742 | 331.5 |
| B | 32,768 | 0 | 0 | 50.0% / 25.0% / 25.0% | 6,842 | 331.4 |
| C | 32,768 | 0 | 0 | 50.0% / 25.0% / 25.0% | 6,357 | 331.3 |
| D | 31,744 | 0 | 1,024 | 50.0% / 25.0% / 25.0% | 6,479 | 330.8 |
| E | 31,744 | 0 | 1,024 | 50.0% / 25.0% / 25.0% | 4,151 | 331.8 |
| F | 31,744 | 0 | 1,024 | 50.0% / 25.0% / 25.0% | 6,365 | 331.6 |
| G | 31,744 | 0 | 1,024 | 50.0% / 25.0% / 25.0% | 8,455 | 330.7 |
| H | 32,768 | 0 | 0 | 50.0% / 25.0% / 25.0% | 6,286 | 331.9 |

Exposure figures are means per run rounded to the nearest byte. Each arm used 32,768 training bytes, 15,360 probe bytes and 6,144 evaluation bytes per seed. There were 0 replay fallbacks. Suite wall time including startup was 122.8 s. Paired training intervals summed to 40.5 wall seconds and 33.5 process CPU seconds. The largest fresh-process peak was 331.9 MiB.

Reference losses on this panel were 8.0 BPB for uniform and 3.33793 macro BPB for the smoothed train-only bigram. [All smoke runs](docs/SMOKE_RUNS.md). Only one post-warm-up block exists in this profile.

### Retrieval

| Fixture method | Pairs | Recall@3 | Abstention | Overall coverage | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 8 | 1.0 | 1.0 | 0.5 | 2.721 |
| overlap | 8 | 1.0 | 1.0 | 0.5 | 42.632 |

Coverage includes equal numbers of present and withdrawn questions. The easy synthetic identifier queries test wiring and abstention. No judged real retrieval score is available. The local training index contains 75,986 passages, occupying 77,340,672 bytes independently of the model. The browser file contains 2,098 first passages.

## Preflight projections

| Profile | Projected training s | B no probes s | B with probes s | CPU overhead | Estimated peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| pilot | 576.4 | 4.18 | 4.50 | +7.84% | 493 |
| confirm | 4216.6 | 3.88 | 3.29 | -21.45% | 492 |

The trials used 32 updates each and were discarded. Operating system load and short timed samples limit these projections. Paired measurements include probes and checkpointing. Training throughput is predicted bytes divided by the measured training interval. Development scoring, diagnostic branches, compression, retrieval and the sealed scoring pass are outside that interval.

### Alternating-order probe timing

The two short projections disagreed about the cost of probes. A separate check after confirmation repeated the same B trajectory 8 times with and without probes. Each measured slice started from seed 9001, used 65,536 training bytes and included full journal and checkpoint writes. The order alternated in one warmed process. The no-probe condition substituted constant scores. The update logs and tensor digests matched in all conditions.

| Pair | Probe order | CPU off s | CPU on s | CPU change | Wall off s | Wall on s | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | off → on | 7.938 | 7.953 | +0.20% | 5.935 | 8.378 | +41.16% |
| 2 | on → off | 7.000 | 8.266 | +18.08% | 6.256 | 7.527 | +20.31% |
| 3 | off → on | 7.109 | 9.438 | +32.75% | 8.132 | 6.360 | -21.79% |
| 4 | on → off | 8.641 | 8.547 | -1.08% | 5.259 | 5.991 | +13.91% |
| 5 | off → on | 8.078 | 6.875 | -14.89% | 5.568 | 6.848 | +22.99% |
| 6 | on → off | 6.188 | 6.641 | +7.32% | 5.968 | 6.541 | +9.61% |
| 7 | off → on | 7.719 | 7.047 | -8.70% | 5.333 | 6.536 | +22.54% |
| 8 | on → off | 6.469 | 6.422 | -0.72% | 6.717 | 6.204 | -7.64% |

The median CPU change was -0.26% with a range from -14.89% to +32.75%. Median wall time changed by +17.11%. The aggregate CPU totals were 59.14 s without probes and 61.19 s with probes. Treat the CPU estimate as noisy. These technical repetitions measure cost on this host. No extra model run enters the paired analysis.

### Width 320 · engineering check only

The optional two-layer model has 1,314,880 parameters. Before the check the projected pilot training time was 1977.0 s and estimated peak memory was 589.2 MiB. Disposable timing used the real training and probe pools. An isolated eight-update fixture block took 3.42 s with a 366.8 MiB process peak. The Python reader reloaded each temporary package.

| Storage | File bytes | Below 5 MiB |
| --- | ---: | ---: |
| FP32 | 5,260,658 | No |
| INT4 | 688,388 | Yes |
| INT8 | 1,343,911 | Yes |

No paired large-model run was performed. These sizes characterize the file layout only.
