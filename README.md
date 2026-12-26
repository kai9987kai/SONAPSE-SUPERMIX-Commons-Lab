# Commons Lab · SONAPSE × SUPERMIX

A small CPU experiment for Kai Piper. Can a byte predictor learn more from educational writing, technical proposals and historical essays if it chooses each new lesson from its recent progress? An independent replay controller can also replace a fraction of fresh examples with earlier ones.

[Train in your browser](https://huggingface.co/spaces/Kai9987kai/SONAPSE-SUPERMIX-Commons-Lab) · [Download the offline lab](https://github.com/kai9987kai/SONAPSE-SUPERMIX-Commons-Lab/releases/download/v1.0.0/Commons-Lab.html) · [Measured results](RESULTS.md) · [Study design](PROTOCOL.md) · [Verification status](STATUS.md) · [Setup and recovery](REPRODUCE.md)

**Sealed result · adverse mean effect.** At 1,048,576 predicted training bytes per model, equal sampling B achieved 2.98299 mean macro BPB. Adaptive C achieved 2.98841 and won two of five pairs. C reduced loss on OER in every pair, with a mean cost of 0.05248 BPB on technical proposals. The full adaptive priority-replay arm G scored 2.99501 BPB. Keep B as the reference for this budget. These repetitions share one split.

## Watch a model learn

Choose **Live training** and press **Start training**. After three warm-up lessons, watch how progress on the three probes changes the odds of selecting OER Commons, Python PEPs or Public Domain Review. The white marker shows the random draw. A lower-probability source can still win. Use **Pause** and **One block** to follow the calculation, or inspect a past decision while training continues.

[![Live source choice, draw interval and probe loss](docs/live-training.png)](docs/LIVE.md)

The single-file lab and [Hugging Face Space](https://huggingface.co/spaces/Kai9987kai/SONAPSE-SUPERMIX-Commons-Lab) train a fresh 9,768-parameter model on synthetic examples in a browser worker. **New run** lets you compare any candidate with an equal-sampling model. The native version uses the study’s 80,544-parameter PyTorch model, checkpoints both learners and supports the prepared real sources. After [installation](#install-and-run), choose one command.

```sh
# Start with original synthetic examples.
python -m commons_lab live --fixture --open

# After preparing the real pack, run adaptive priority replay against equal sampling.
python -m commons_lab live --data local/three --arm G --paired --seed 19 --blocks 160 --pace 3 --start --open
```

Use **Save trace** to inspect the actual choices. Run `python tools/recheck.py demo/live-worker.json demo/live-cpu.json` to replay the two included examples. See the [live training guide](docs/LIVE.md) for the scoring rule, restart instructions and limits, and the [model repository](https://huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-Commons-Lab) for the fixture weights and source bundle.

## Two-minute tour

Open **`dist/Commons-Lab.html`** from disk in Chrome or Edge. It is a single file. No Python, internet connection, account or web server is needed for the demonstration. **Live training** updates weights as you watch. **Lesson replay** uses previously recorded runs. Inference and search also run locally in your browser.

1. **Compare** starts with the frozen five-seed comparison. B samples sources equally. C adapts without replay. Lower bits per byte (BPB) means better prediction. A positive B−C difference favours C. Change the domain or seed to inspect individual pairs. The line chart tracks the controller probes only. Choose **Show gap** to magnify differences and use the slider to inspect a block. The frozen verdict always uses all five test pairs.
2. **Lesson replay** shows the draw probabilities, before and after probe losses, and progress matrix. Select G after block 3 to inspect eight revisited windows in a block of 64. Compare with B or another baseline at the same number of predicted bytes. Select **Mixed changes** when available to see conflicting movement across domains. No source text is needed to follow the decisions.
3. Choose **Pilot** in the experiment menu, then **Branch diagnostic**. See the three measured outcomes from the same block-32 snapshot and compare the actual choice with the best one-step alternative. This is a development diagnostic.
4. Choose **Fixture**, then **Model bench**. Pick an original prompt and press **Generate**. Compare INT4 with FP32, or set temperature to zero for greedy output. For the fitted real model on this machine, choose **Pilot**, then open the files `runs/pilot/exports/C-19-*.commons` together. The pilot weights stay out of the portable archive. A tiny byte predictor often generates fragments or repeats itself.
5. **Library** retrieves attributed passages from a separate search index. Try `Aspenlens003 seeds` in the fixture and `ghostquay9999` for missing evidence. In the local pilot, open `local/reference.passages.json` and search for `Python syntax`. The full SQLite index is available from the command line. Links open their original sources only if you choose to follow them.
6. **Evidence** provides hashes, counts, resource limits and commands. Save a CSV or the JSON receipt. **Import run** accepts a checksummed `*.commons.json` file. Changing experiment clears the loaded models and library. Select Fixture again to return to the built-in examples.

![Recorded comparison and criteria](docs/confirm.png)

[Midpoint branch comparison](docs/branch.png) · [Fixture comparison](docs/fixture.png) · [Narrow lesson view](docs/lesson-mobile.png)

## How it works

```mermaid
flowchart TD
    A["Pinned archives or original fixtures"] --> P["Rights checks, global groups and split"]
    P --> T["Training windows"]
    P --> Q["Controller probes"]
    P --> D["Development panel"]
    P --> S["Sealed test panel"]
    T --> M["Tied byte GRU"]
    M --> Q
    Q -->|aggregate BPB only| U["Source policy"]
    U -->|one source per block| T
    M -->|window losses| F["Per-source FIFO"]
    F -->|replay IDs| T
    M --> K["Final checkpoints and event journals"]
    K --> D
    K --> V["Verify and freeze all 40 states"]
    V --> X["Read-only evaluation"]
    S --> X
    D --> J["Receipts and tables"]
    X --> J
    K --> W["Portable pilot and fixture models"]
    T -->|calibration| W
    T --> R["Separate SQLite library"]
    J --> L["Offline Commons Lab"]
    W -->|matched model files| L
    R -->|training passages| L
```

The model has 80,544 parameters. An update predicts 1,024 bytes. Eight updates form one source decision. The first three lessons cover all domains. Subsequent selection uses corpus proportions (A), equal probabilities (B, D, E), observed progress (C, F, G) or deliberately misassigned feedback (H). D and F replay uniformly, E and G use loss priority. Each replaces one window per update after warm-up. The study compares the final FP32 states at equal training budgets.

Read the [data card](DATA_CARD.md) for eligibility, grouping, attribution and leakage risks, the [model card](MODEL_CARD.md) for the file format, numerical tests and unedited samples, and the [negative results](NEGATIVE_RESULTS.md) for setbacks and the next proposed experiment. [Lineage](docs/LINEAGE.md) describes related methods and exactly which upstream files were examined. [Third-party notices](THIRD_PARTY_NOTICES.md) separate code and data terms.

## Check the release

Run these commands from the project root or an extracted source ZIP with Python 3.11 or 3.12. They use only the standard library. The first checks the included checksums, protocol identities, HTML consistency and public evidence. The second rebuilds the complete lab from the portable assets.

```sh
python tools/verify_source.py
python tools/build.py --from-demo
```

In the working directory you can also recompute the source decisions, score totals and paired contrasts from the aggregate receipts.

```sh
python tools/recheck.py demo/smoke.commons.json demo/pilot.commons.json demo/confirm.commons.json
```

These checks cannot reconstruct the underlying text or retrain a model from the public measurements. With the full private journals, `python -m commons_lab verify --run runs/confirm` also checks the training-window IDs, FIFO draws, final checkpoints and scores. Keep the local `runs/` and `local/three/` directories together.

## Install and run

On the tested Windows configuration, from PowerShell in this project directory, use

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -c requirements.lock -e ".[test]"
& ".\.venv\Scripts\python.exe" tools/offline.py --html dist/Fixture-Lab.html
```

On Linux, use a compatible CPU wheel before installing the package.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
.venv/bin/python -m pip install -c requirements.lock -e ".[test]"
.venv/bin/python tools/offline.py --html dist/Fixture-Lab.html
```

[Full commands](REPRODUCE.md) cover Python 3.11, the explicit acceptance sequence, pinned acquisition or local archive import, training, branching, export, generation, retrieval, verification, recovery and cleanup. Run `python -m commons_lab --help` in the environment for individual commands. The optional browser checks use a separate Playwright installation.

### Laptop resources

Use **two CPU threads, one job at a time**. Training defaults to a 30-minute session and 2 GiB of working data excluding the Python environment. The working-data check includes staging and a per-run allowance. Keep extra free space for the environment, SQLite, browser files and backups. There is no GPU requirement. The measured sources total 23,656,071 compressed bytes. The separate training index occupies 77,340,672 bytes. The four standard portable model files occupy 46,405 to 322,969 bytes each.

On Windows 11 with CPython 3.12.10 and PyTorch 2.11.0+cpu, the recorded fixture took 122.8 seconds, the development pilot 694.3 seconds, and the 40-run confirmation 3,207.3 seconds, including worker startup. The scoring pass took another 161.3 seconds. Median throughput across the 40 training intervals was 12,685 predicted bytes/s. Peak working set among the training processes was 377.5 MiB. Allow additional memory for the OS and browser.

The [results](RESULTS.md) separate measured cost from preflight projections. Confirmation used a four-hour session ceiling. Interrupt once with Ctrl+C to stop at a safe block boundary. Reopen the same environment and use `python -m commons_lab resume --run runs/confirm` only for an incomplete run.

### Where things live

| Location | Contents |
|---|---|
| `commons_lab/` | CPU experiment, readers, policies, evaluator, compression, retrieval, CLI and reports |
| `configs/` | Recipe, typed contract, source revisions, fixture questions and release allowlist |
| `web/` | Maintained HTML, styles and dependency-free JavaScript |
| `tests/` and `tools/` | Regressions, offline guard, cost checks, browser automation, receipt verification and builds |
| `demo/` | Text-free study receipts, protocol records, synthetic weights, Python reference traces and fixture passages |
| `docs/` | Run tables, browser screenshots, [machine-readable checks](docs/checks.json) and source lineage |
| `.cache/` and `local/` | Ignored archives, staged data, training index and private QA files |
| `runs/` | Ignored full states, live checkpoints, journals, evidence and real models |
| `dist/` | Offline HTML and local source archive |

The public release uses the same allowlist on GitHub, GitLab and in the Hugging Face source package. The archive excludes raw corpora, real search passages, private checkpoints, real weights and virtual environments. The five seeds share a single split. Independent replication, a real judged retrieval benchmark and an ordered retention experiment remain separate work.
