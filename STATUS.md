# Implementation and verification status

**All three v1 suites finished.** The five-seed test found an adverse mean effect. Equal sampling B is the reference for this budget. A successful run and a failed hypothesis can coexist.

**Implemented** means the source exists. **Executed** means the path ran locally. **Verified** means its stated check passed against recorded evidence. **Failed** marks a missed criterion or a rejected attempt. **Pending** marks work without the stated evidence. Local checks and reruns establish reproducibility on this stack. They do not constitute independent replication.

| Component | Status | Evidence and scope |
|---|---|---|
| Windows 11 CPU setup | Verified | CPython 3.12.10, PyTorch 2.11.0+cpu, NumPy 2.4.3. The clean editable install and locked reinstall succeeded. All 18 applicable version constraints matched. `pip check` passed. |
| Typed recipe and source pins | Verified | `doctor` validates the recipe. Tests reject wrong types, missing fields, impossible counts and changed thresholds. Protocol verification compares the full recipe and engine digests. |
| Initial synthetic path | Executed | Two small samplers, 16 updates each. Fresh-process generation returned 40 spaces. This was only a wiring check. |
| Regression suite | Verified | 75 passed, 0 failed, 0 skipped under the Python network-denial guard. Includes policy, recovery, mixed precision, source isolation, fabricated retry failures and corrupt receipts. |
| Smoke | Verified | 8 arms, seed 7, 262,144 predicted training bytes. Equal and adaptive arms tied. See [smoke runs](docs/SMOKE_RUNS.md). |
| Clean-copy repeat | Verified | A fresh source copy in a Unicode path reused the locked CPU environment. All 75 tests passed again with 0 failed or skipped. All eight fixture event logs, model tensors, development scores and four exported files matched the originals. |
| Pinned acquisition | Verified | Three archives, 23,656,071 bytes. SHA-256 checks and local offline import matched. No full-corpus download. |
| Preliminary split | Failed | The audit detected 54 cross-split occurrences before any real fitting. The initial data preparation was superseded. |
| Frozen split and reader boundaries | Verified | 5,401 eligible documents across 4,864 groups. No residual shared 512-byte occurrences detected in the final scan. Planted duplicates and sentinel read checks passed. Shorter or undetected similarities remain possible. |
| Development pilot | Verified | 8 arms at seed 19, 4,194,304 training bytes. [Pilot runs](docs/PILOT_RUNS.md) cover development only. |
| Pilot branch isolation | Verified | Three one-block alternatives. The 32-block unchanged suffix matched exactly, including optimizer and policy state. |
| Stop and resume | Verified | Local interrupted fixture training matched uninterrupted event bytes, model, optimizer, RNG and scheduler state. A corrupt checkpoint and incompatible identities were refused. |
| Confirmation training | Verified | 40 of 40 final checkpoints, 41,943,040 training bytes. Same model and optimizer start within seed. All 5,120 source decisions and window sequences replayed. Zero replay fallbacks. |
| Sealed evaluation | Verified | One logged panel opening after the 40-state freeze. 40 score records, one completion, no score changes or extra opening on retry. The unscored receipt is archived locally. [Confirmation runs](docs/CONFIRM_RUNS.md) and [public receipt](demo/confirm.commons.json). |
| Adaptive sampling hypothesis | Failed | Mean gain −0.005428 BPB, 2 wins and 3 losses. Mean, wins and worst-domain criteria missed. Timing passed at median C/B 1.007. [Negative results](NEGATIVE_RESULTS.md). |
| Replay comparisons | Verified | All planned exploratory contrasts and the interaction were recomputed. Each replay configuration had higher mean loss than the corresponding no-replay arm. This is a result within the study budget. |
| Timing controls | Executed | Short pilots plus eight alternating-order timing pairs. Training IDs, updates and tensor hashes matched. Wide variation limits conclusions about CPU cost. |
| Byte GRU exports | Verified | Four formats for fixture C and real pilot B and C. Each matched corresponding dequantized tensors after Python reload. All 12 traces also checked in two browsers. |
| Larger-model option | Verified | Width 320, two layers, 1,314,880 parameters. Disposable preflight, one isolated fixture block, FP32 and both compressed reloads. INT8 and INT4 were below 5 MiB. No larger-model efficacy comparison. |
| Local search | Verified | 75,986 real training passages in SQLite, 2,098 in the local browser subset. The search and briefing path ran. FTS5 and lexical fallback each passed all eight synthetic support-withdrawal pairs. |
| Independent real retrieval judgments | Pending | 18 unlabelled review records in `local/reference.review.json`. No real accuracy claim. |
| Live training | Verified | Browser worker and native CPU modes, controls, keyboard inspection, exports, matched B, paired restart and same-origin access checks. The solo G journal and each paired 64-block prefix matched their original pilots exactly. See [the guide](docs/LIVE.md) and [live checks](docs/live-checks.json). |
| Live browser math | Verified | Three steps of float64 GRU derivatives and AdamW compared with PyTorch. Recomputed all eight selection policies against controlled observations. A separate standard-library reader checks both saved examples and refuses changed decisions. |
| Browser workbench | Verified | Disk-only Chrome 159.0.8154.113 and Edge 159.0.4402.78 in offline contexts at 390, 768 and 1366 pixels. Navigation, keyboard, playback, local model generation, stopping, negative imports, evidence, exports and real training library checked. Only file requests recorded. |
| Portable browser check | Verified | In a fresh extraction, Chrome and Edge exercised the combined lab with no private run directory. Both reproduced all four synthetic Python traces. The browser tests also inspected the frozen comparison and pilot branches from the public receipts. |
| JavaScript numerical parity | Verified | Maximum absolute logit error 3.42 × 10⁻⁶ and hidden-state error 7.60 × 10⁻⁷. All 288 greedy bytes per browser agreed with Python. No near-tie exception used. |
| Source and public evidence | Verified | Extracted to a fresh Unicode path under the network guard. All allowlisted payloads passed SHA-256 checks. The independent standard-library checker reproduced 5,664 policy decisions across 56 runs. The HTML and ZIP rebuilt byte-for-byte. A modified CSS copy was rejected. The ZIP excludes real weights, real search data and private caches. |
| Cross-platform CI | Implemented | Windows and Linux jobs cover Python 3.11 and 3.12. Check [the workflow runs](https://github.com/kai9987kai/SONAPSE-SUPERMIX-Commons-Lab/actions/workflows/fixture.yml) for each commit. Local evidence here used Windows 11 and Python 3.12. |
| Ordered retention, matched larger-model efficacy and independent replication | Pending | Outside v1. None of these conclusions follows from the measured comparisons. |
| Sibling integrations | Implemented | Local evidence and policy interfaces only. No binary or import compatibility with external projects is claimed. See [lineage](docs/LINEAGE.md). |

## Verification boundary

The [machine-readable checks](docs/checks.json) contain hashes and counters, browser versions, matched precision measurements, local execution timings and limitations. [Results](RESULTS.md) contains the tables generated from receipts. The second implementation in `tools/recheck.py` uses the standard library to reconstruct selection probabilities, RNG draws, progress matrices, queue positions, exposures, scores and all 11 comparisons. Raw per-window FIFO eligibility needs the private journals and is checked by `commons_lab verify`.

The environment denies Python network operations through an inherited audit hook during acceptance. Disk-only tests use offline browser contexts. Server tests monitor requests and allow the local trainer. The public package includes the software, synthetic fixture, aggregate traces and verification evidence. The real-data training runs stayed on the local CPU.
