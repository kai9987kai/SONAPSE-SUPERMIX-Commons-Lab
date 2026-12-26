# Watch a model learn

The **Live training** tab starts a new model. **Lesson replay** inspects the frozen runs. Both show decisions in the same source order, OER Commons (OER), Python PEPs (PEP) and Public Domain Review (PDR).

## Try a run

1. Open [the hosted lab](https://huggingface.co/spaces/Kai9987kai/SONAPSE-SUPERMIX-Commons-Lab) or the downloaded `dist/Commons-Lab.html`. Choose **Live training**. Press **One block** to train on the first source. Watch the eight optimizer updates and the change in probe loss.
2. Press **Resume**. After each source has appeared once, watch the probability bars and the white marker. The source covering the marker supplies the next block.
3. Choose a domain under **Learning curve** to see whether its loss rises while the average improves. Lower bits per byte (BPB) means less surprise about the next byte. The chart always includes the untrained model.
4. Use the **Source history** slider or its arrow keys to examine a completed block. Inspect the probabilities and progress matrix *before* the choice and the measured changes *after* training. Press **Follow latest** to return. The generation panel always identifies the latest sampled checkpoint.
5. Press **Pause** to finish the active block. Expand the revisited windows to see IDs, ranks, ages and losses. **Save trace** downloads checksummed JSON. **Export CSV** downloads a compact table. **New run** lets you choose a policy, seed, 4–512 blocks and an optional matched B. **Start fresh** initializes new weights.

![Live view after a PEP block during local CPU training](live-training.png)

## Two ways to train

| | Single HTML file or Space | Local CPU server |
|---|---|---|
| Engine | Browser Web Worker, Float64, width 24 | PyTorch CPU, FP32, width 96 |
| Parameters | 9,768 | 80,544 |
| Inputs | Embedded original synthetic examples | Prepared local pack or generated fixture |
| Default plan | G, seed 19, 64 blocks | G, seed 19, 128 blocks |
| Persistence | Memory until reload or a new run | Journal and restartable checkpoint per run |
| Exports | Trace and CSV | Trace, CSV and candidate INT8 weights |

The worker uses the first eligible passage of each synthetic document. It holds out eight whole documents per domain for probes, with a 128-byte scoring window from each. There are 360, 412 and 360 available training windows respectively. The browser has its own seeded streams and model initialization. Different engines can choose different sources with the same seed. Use one engine and one data pack for a comparison.

Both trainers perform real gradient updates. A block has eight updates of eight 128-target windows, or 8,192 predicted bytes per model. Each model starts from the same initialization as its optional B reference and trains sequentially with independent state. Paired mode doubles the fitting work. The live generation uses the same prompt and sampling seed each time. Its short outputs can be garbled, repetitive or memorized. The generation itself never influences the next lesson.

## How a source wins

Each of the first three blocks visits a different source in a seeded order. For subsequent blocks, the live card shows the actual distribution and uniform draw. Intervals are half-open and follow OER, PEP, PDR order. A wide interval helps a source, while the outcome still depends on chance.

For example, the [paired CPU trace](../demo/live-cpu.json) records block 17. PDR had a probability of about 10.05%. Its interval began at about 0.8995. The draw of 0.8998 fell just inside that interval, so the model trained on PDR. Values in the interface are rounded. The checker uses full precision.

The controller scores a fixed probe panel before training and after each block. For each column, the change is the earlier BPB minus the current BPB. Clamp the change to [−0.1, 0.1] and give it 25% weight in the selected source’s row, retaining 75% of the previous value. Positive entries indicate smoothed progress. A row’s score is its mean minus half the magnitude of its most negative entry, with no penalty when all entries are nonnegative. Adaptive probabilities combine an 80% softmax distribution at temperature 0.02 with 20% uniform exploration.

| Arm | Source choice | Revisited windows after warm-up |
|---|---|---|
| A | Fraction of eligible training windows | None |
| B | Equal | None |
| C | Adaptive | None |
| D | Equal | Uniform |
| E | Equal | Loss priority |
| F | Adaptive | Uniform |
| G | Adaptive | Loss priority |
| H | Adaptive with feedback credited to the next row | None |

Replay replaces one fresh window in each update. Each source retains up to 256 distinct window IDs in insertion order. The eligible set excludes the seven fresh IDs for this update. Priority replay mixes inverse-square-root loss-rank weights (80%) and uniform probabilities (20%). Rank 1 is the largest stored loss. The displayed loss is measured on the revisit. The choice of source happens before the optimizer runs. The completed block checks the native preview against the trainer’s actual choice.

The controller repeatedly sees the same probe panels, so the learning curves describe feedback during fitting. They cannot establish generalization or change the sealed result. See [the original design](../PROTOCOL.md) and [the five-seed result](../RESULTS.md).

## A completed run on the three real sources

At seed 19, both native models started at 7.99559 macro BPB. After 160 blocks each model had processed 1,310,720 target bytes in 1,280 updates. The paired session used 193.0 seconds of measured compute wall time and about 11 minutes of elapsed time with a three-second reading delay. The peak working set was 403.3 MiB. G revisited 1,256 windows. All 320 source choices are in the [CPU trace](../demo/live-cpu.json).

| Probe | G blocks | Equal B blocks | Final G BPB | Final B BPB |
|---|---:|---:|---:|---:|
| OER Commons | 77 | 55 | 2.81120 | 2.93503 |
| Python PEPs | 40 | 49 | 2.95046 | 2.91086 |
| Public Domain Review | 43 | 56 | 2.79648 | 2.82242 |
| **Macro average** | **160 total** | **160 total** | **2.85271** | **2.88944** |

G finished with a lower average probe loss but a higher PEP loss. The ordering also changed near the end. At block 157, B had the lower mean. This is a single adaptive run on reused probes, at a different budget from the study. Equal sampling remains the study reference.

## Start and restore native training

Use the [installed project](../REPRODUCE.md). Start with either command.

```sh
python -m commons_lab live --fixture --open
python -m commons_lab live --data local/three --arm G --paired --seed 19 --blocks 160 --pace 3 --start --open
```

The second command needs a [prepared pack](../REPRODUCE.md#acquire-and-audit). Omitting both source flags selects `local/three` if it exists, otherwise the synthetic fixture. No archive downloads occur in live mode. The default address is `http://127.0.0.1:8797/#live`. Use `--port 0` to select an unused port. The delay is 0 to 10 seconds between blocks. It does not count toward measured training compute. The native runner pauses at a block boundary after 30 minutes of continuous playback.

Closing a browser tab leaves the server available. Refreshing reconnects to its current session. Stop the command with Ctrl+C. A new run has its own directory under `runs/live/`. Copy the run ID from **Session record** or the server’s startup message. With the same pack, environment and output directory, replace `RUN_ID` with that value.

```sh
python -m commons_lab live --data local/three --resume RUN_ID --open
```

A restored run starts paused unless `--start` is supplied. A complete run stays complete. A stored model, optimizer, probe, replay memory, queue and RNG state exist for each learner. An atomic pointer binds them to one committed journal prefix. Restoration checks the model, plan, engine, data identity, checkpoint and prefix digest. It discards trailing uncommitted bytes. Back up the complete run directory with its prepared pack. Browser-only sessions have no restart checkpoint.

## Verify the decisions

From the project root, use Python 3.11 or 3.12. The checker needs only the standard library.

```sh
python tools/recheck.py demo/live-worker.json demo/live-cpu.json
python tools/verify_source.py
```

Pass the path from **Save trace** to `tools/recheck.py` for a new session. The checker reconstructs seeded warm-up order, every draw and distribution, the feedback matrix, queue offsets, replay counts and any reference trajectory. For browser replay records it also checks rank sampling against the recorded eligible counts. Training windows and their full loss history stay private, so the public trace cannot independently prove the measured losses, eligibility or model updates. A checksum detects changes to bytes and cannot certify authorship. **Import run** is for study receipts. Live JSON is for analysis.

The [live QA record](live-checks.json) links the browser and CPU tests to the exact HTML and the pilot. At seed 19 the native G solo journal and both 64-block prefixes of the paired run matched the original pilot journals byte for byte. The public CPU trace was reconstructed from the committed journal without training text or optimizer states. The browser example is an eight-block paired download. These are repeatability checks on this system.

## Local interface and privacy

The server binds to IPv4 loopback with one writer per output directory. `GET /api/live` returns committed summaries and in-flight progress. A run ID and `after` cursor allow incremental reads. `GET /api/model` requires a matching run and completed block. `POST /api/control` accepts only bounded controls for the current run and requires a matching origin and per-process key. The server exposes no directory browser. Keep it on loopback. Multiple tabs share the same native controls.

The local trainer opens training and probe examples and reads the pack’s audit metadata. It leaves the development and sealed evaluation bytes alone. The Space serves a static HTML entry point and training happens inside the visitor’s browser. The offline release requires no analytics, external scripts or remote inference. Treat real-data checkpoints, generated text and local model exports as private pending review.
