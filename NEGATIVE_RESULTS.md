# Negative results and next study

## The primary hypothesis missed three of four criteria

**The frozen v1 outcome was an adverse mean effect.** Across five training seeds, the adaptive sampler C cost 0.005428 additional bits per test byte relative to equal sampling B. Its geometric-mean byte perplexity was 0.377% higher. It won twice and lost three times. The exact paired sign test gave p = 1.0. This is a negative result under the prespecified decision rule. It does not establish that adaptation is generally harmful.

| Criterion | Frozen requirement | Observed | Outcome |
|---|---:|---:|---|
| Mean B−C gain | ≥ +0.020 BPB | −0.005428 BPB | Failed |
| C wins | ≥ 4 / 5 | 2 / 5 | Failed |
| Worst mean increase in domain loss | ≤ 0.030 BPB | 0.052482 BPB on PEP | Failed |
| Median paired elapsed ratio C/B | ≤ 1.15 | 1.007057 | Passed |

The result is a **domain trade-off**. C lowered OER loss on every seed, by 0.057106 BPB on average. Its mean loss increased by 0.052482 on Python proposals and 0.020908 on Public Domain Review. The same number of predicted training bytes yielded different exposure. C devoted 318 of its 640 blocks to OER, compared with 203 for B. This association alone cannot show why the scores changed.

B had the lowest mean macro loss of all eight arms. C edged out proportional sampling A by 0.002260 BPB on average while winning only two of those pairs. C beat shifted feedback H by 0.019276 BPB on average in three pairs. Those controls provide limited evidence for source-specific credit. They do not rescue the primary result.

## Repetition did not improve the mean

All four comparisons with the corresponding no-replay control worsened mean BPB. Under equal sampling, uniform D and priority E cost 0.007382 and 0.005189 BPB, respectively. Under adaptation, F and G cost 0.004665 and 0.006596 BPB against C. The full combination G lost to B by 0.012024 BPB and won one of five pairs. The interaction (F−G)−(D−E) was −0.004124 BPB. All of these are exploratory comparisons.

Every replay arm replaced 128,000 target bytes per seed. There were no queue cycles or fallback draws in confirmation. The most difficult decile includes code-like documents, but suspected encoding issues and repeated-line flags each account for less than 3% of those presentations in every replay arm. These flags describe the containing document. They are poor substitutes for independently reviewed window labels.

## Development results and engineering setbacks

- The first two-sampler synthetic path successfully saved and reloaded a model. Its 40-byte greedy continuation was entirely spaces. In the full smoke suite B and C chose the same four sources in the same order and tied at 4.566941 development BPB. There is only one unforced source decision in that profile.
- The initial data audit rejected the proposed partition. It detected 54 cross-split occurrences of 512 matching bytes. Before real fitting, content-defined anchors joined 524 additional overlapping components. A second audit found zero residual matches in the scan. We kept the split seed fixed and reran the fixture. All eight event hashes, initial states, final weight digests and development scores matched. Shorter overlaps, paraphrases and overly broad grouping remain possible.
- The rights and quality filters removed 1,909 of 7,310 rows. Missing attribution alone accounted for 1,641 rows, including 754 from Public Domain Review. The effect on the study population is substantial. [Data card](DATA_CARD.md) details the source-specific counts and possible false positives.
- Pilot C beat B by 0.028281 BPB at one development seed and a smaller budget. C lost to proportional sampling A. Its PDR loss worsened by about 0.041 BPB versus B. These observations did not establish a confirmatory effect.
- After pilot C block 32, PEP had the highest draw probability. The randomized draw selected PDR. OER achieved the best measured one-block development score. The draw cost 0.004555 BPB versus that observed alternative. Each branch shared the starting state. The untouched suffix replay matched for all 32 remaining blocks. This single draw cannot distinguish a noisy progress estimator from ordinary random exploration.
- The short 32-update cost trials gave opposite signs for CPU overhead. Probe scoring adds work, and elapsed times also reflect CPU scheduling, power states and measurement noise. [The alternating-order timing check](RESULTS.md#alternating-order-probe-timing) reports all pairs. A single apparently faster trial with probes would be a poor basis for a speed claim.
- A standalone report command initially called its module instead of the report function. The dispatch correction has a regression test. Early browser automation used a wait expression blocked by the page policy and read an unexpanded details panel. The harness now polls through the browser test API and expands the raw bytes explicitly. The local page kept its network restrictions. A packaging review found that the browser check still depended on private fixture traces. The ZIP now includes the four synthetic Python traces and the check selects the fixture when opening the combined page. A fresh extraction passed in both browsers.
- The small C model's INT4 package saved space but increased development loss by about 0.02237 BPB relative to its FP32 origin. The mixed package recovered part of the difference within the byte cap. The measured greedy continuation from the original machine prompt repeated “ the” 24 times. [Uncorrected samples](MODEL_CARD.md#actual-pilot-continuations) illustrate the limits of a tiny predictor.
- All eight synthetic retrieval questions use distinctive identifiers. Their withdrawal tests are intentionally easy. No independently labelled real questions were available. The 18-entry local review queue needs independent review before any real accuracy number would be meaningful.

## Limits of interpretation

The five seeds repeat training on the same partition. A different corpus, training duration, domain balance or model may yield a different result. The sign test cannot reach two-sided p < 0.05 with only five pairs. The replay buffer stores window IDs and difficulty estimates. Without an ordered phase experiment there is no retention or forgetting measurement. The matrix records a sequence of observations and cannot identify a causal effect of a source. The test material has now been used. Any new confirmatory claim needs untouched evaluation material.

## Selected follow-up · test the progress estimate

The final average B−C gain on the repeatedly used probes was **+0.010512 BPB**. The separate sealed result went the other way. In particular, seed 307 showed a probe advantage of +0.022462 and a sealed disadvantage of −0.015849 BPB. This post-scoring diagnostic suggests testing feedback reliability. It cannot isolate noise, exposure imbalance or scheduling effects by itself.

The next study should compare the full progress matrix with its diagonal and a scalar moving average in a new development experiment. Retain the equal-sampling arm, model, byte budget, warm-up and exploration. Prespecify a set of decision points across training. At each point clone the state, force the next block from each domain using matched queue positions, and measure independent development loss without returning branch outcomes to any controller. Compare the highest-probability choice with the best observed branch, the sampled choice with its alternatives, and mean one-block regret. Report per-domain harm, realized source shares and extra compute, with training seed as the unit of comparison. A new withheld pack is required before making any further confirmation claim.

This is a proposal only. The current data, thresholds and negative verdict remain unchanged. [Results and raw-counter summaries](RESULTS.md) give the complete v1 evidence.
