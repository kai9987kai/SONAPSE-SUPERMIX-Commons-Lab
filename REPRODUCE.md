# Reproduce and recover

Run commands from the project root. A release extraction already contains an HTML lab and aggregate receipts. For a new experiment use a fresh extraction and separate study registration. The reference test material has already been used. A repeated run on this split is a reproducibility check, even after cache deletion.

## Quick inspection without training

1. Open `dist/Commons-Lab.html` from disk in Chrome or Edge. Select the fixture, the pilot or the confirmation. The combined page opens the sealed study first. The URL fragment `#smoke` opens the fixture directly. The standalone build from just the smoke command contains only the fixture.
2. The per-study inputs in `demo/*.commons.json` or `runs/*/import.commons.json` can be used with **Import run**. The internal `bundle.json` is bare JSON for analysis. Import the checksummed envelope for the browser. Switching receipt clears active weights, search material and playback. Choose the original fixture entry again to restore its embedded assets.
3. In the extracted source archive, run `python tools/verify_source.py` before modifying it. This checks file hashes and recomputes all public contrasts from counters using the standard library. From a development checkout run `python tools/recheck.py demo/smoke.commons.json demo/pilot.commons.json demo/confirm.commons.json`.

## Environment

Use CPython 3.11 or 3.12 on a 64-bit Windows or Linux CPU machine. The measured environment was Windows 11 on Snapdragon X Plus, using x64 CPython 3.12 and the x64 CPU wheel. It supports deterministic operations for this model. Different kernels and Python builds may differ in floating-point details. Do not resume an existing study under a changed stack.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -c requirements-py311.lock -e ".[test]"
python -m pip check
```

The tested 3.12 setup can be used without activation. Substitute the full interpreter path for every later `python` command, or activate the environment.

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -c requirements.lock -e ".[test]"
& ".\.venv\Scripts\python.exe" -m commons_lab doctor
```

The standard Windows torch 2.11.0 distribution used here reports `2.11.0+cpu`. The clean install was tested with `python -m pip install -e ".[test]"`. The 3.12 constraint file records the resulting versions. The final Windows run checked all 18 applicable pins and reinstalled the editable package with `python -m pip install --no-index --no-build-isolation -c requirements.lock -e ".[test]"` in that existing environment. This offline reinstall requires the original packages and build backend to be present. NetworkX 3.7 requires Python 3.12, so the supplied 3.11 compatibility constraints select 3.6.1. The latter await CI.

### Linux shell

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -c requirements-py311.lock -e ".[test]"
python -m pip check
```

For activation-free 3.12 use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu` and `.venv/bin/python -m pip install -c requirements.lock -e ".[test]"`. Use `.venv/bin/python` for all later steps. The Linux path requires a compatible CPU wheel. Linux execution remains pending. No GPU, external model or remote inference service is required.

## Live training

From the installed checkout, run `python -m commons_lab live --fixture --open` for a local CPU run, or open `dist/Commons-Lab.html` and select **Live training** for a smaller in-browser session. The [training guide](docs/LIVE.md) explains how to select a prepared pack, compare to equal sampling, pause and restore. Training is separate from all three frozen studies. The browser and native defaults intentionally differ in model size, source data and RNG.

## Offline acceptance

Run `python tools/offline.py` for the network-denied sequence in a fresh working directory. This command uses the fixture-only HTML destination below. To preserve the combined page, use `python tools/offline.py --html dist/Fixture-Lab.html`. Restore the complete delivered page at any time with `python tools/build.py --from-demo`. The launcher inserts an opt-in Python audit hook, self-tests that it blocks name resolution and passes it to every Python child. Browser tests use Playwright's offline context and verify that no remote requests occur. This is application-level testing, not a system-wide firewall change.

```sh
python -m commons_lab doctor
python -m pytest -q
python -m commons_lab smoke --offline --out runs/smoke
python -m commons_lab verify --run runs/smoke
python -m commons_lab workbench --run runs/smoke --out dist/Commons-Lab.html
```

The smoke path runs all eight arms, checks train-only bigrams, builds the fixture index and matched withdrawal controls, exports four versions of C, compares numerical traces in a fresh interpreter and writes a browser receipt. A repeat against a completed smoke folder verifies it. Choose another output to retrain. The kernel-independent Node test runs when Node is on PATH. The local checks used Node 24.

### Optional local browser tests

Install Playwright via `python -m pip install -e ".[browser]"` or use a separate Python with Playwright installed. The script first checks the installed Windows Chrome and Edge binaries. On a host with neither, install Chromium once with `python -m playwright install chromium`. The tests open only the local lab. The default check uses the four synthetic Python traces packaged in `demo/` and saves results under `local/browser-fixture/`. A matching locally trained fixture is also supported. For the combined page the default check also covers the portable pilot diagnostic and confirmation. It works in an extracted ZIP without any private run files.

```sh
python tools/check_browser.py
python tools/check_browser.py --real
```

Use the second command only with the real pilot models, SQLite companion files and completed confirmation available. It defaults to `local/browser/`. Both commands accept `--out` for separate logs and screenshots. To check a separately generated fixture-only page use `python tools/check_browser.py --html dist/Fixture-Lab.html`. `--engine chrome`, `--engine edge` and `--engine chromium` select one engine.

For training controls and real optimizer steps, run `python tools/check_live.py` using a Python environment with both Playwright and the training dependencies. It creates a disposable synthetic pack and tests a temporary loopback server plus the offline worker. Use `--data local/three` to exercise an existing real pack. Use `--file-only` for just the browser worker. The checks verify pause, stepping, reloading the local session, historical inspection, paired training, tested viewport widths, JSON and CSV exports, server access boundaries and INT8 snapshots. Each downloaded trace is checked against its seed. The default logs go to `local/live-browser/`.

## Acquire and audit

```sh
python -m commons_lab fetch --sources configs/sources.json --cache .cache/commons
python -m commons_lab prepare --cache .cache/commons --out local/three
python -m commons_lab audit --data local/three
```

To use verified local files, replace the first step with

```sh
python -m commons_lab fetch --from-dir local/archives --offline --sources configs/sources.json --cache .cache/commons
```

Do not unpack or rename the three archives. A mismatch produces a quarantine file. Inspect the failed receipt, keep valid inputs and retry. With some inputs missing, use `fetch --reduced` and `prepare --reduced --out local/reduced` for a separately labelled diagnostic only. Real profiles reject incomplete packs. Preparation will not overwrite an existing partition. Keep the original archive directory and the prepared pack separate.

## Development

```sh
python -m commons_lab estimate --data local/three --profile pilot
python -m commons_lab run --profile pilot --data local/three --out runs/pilot
python -m commons_lab branch --run runs/pilot --arm C --seed 19 --block 32
python -m commons_lab export --run runs/pilot --arm C --seed 19 --formats all
python -m commons_lab export --run runs/pilot --arm B --seed 19 --formats all
python -m commons_lab generate --model runs/pilot/exports/C-19-int8.commons --seed 19 --prompt "A small machine"
python -m commons_lab index --data local/three --out local/reference.sqlite
python -m commons_lab search --index local/reference.sqlite --query "Python syntax"
python -m commons_lab report --run runs/pilot
python -m commons_lab verify --run runs/pilot
```

Add `--temperature 0.75 --top-k 16 --length 96` to sample. Greedy decoding is the CLI default. `--stop` takes a UTF-8 stop string. Each invocation resets the hidden state. To save a local attributed brief, add `--brief local/syntax-brief.json` to search. Output paths for indices and briefs must be unused.

The following optional checks were run separately after the frozen comparison. The first uses one process and alternates which condition comes first. It expects an unused output file. The large estimate uses disposable models. The final command uses an isolated fixture block, reloads the three temporary larger formats and saves the measurements. None enter the primary comparison.

```sh
python tools/probe_cost.py --data local/three --out local/probe-cost.json
python -m commons_lab estimate --data local/three --profile pilot --large
python tools/scale_check.py
```

## Frozen comparison

Run estimate first. If the measured time exceeds 30 minutes, either use repeated resume sessions or set a longer `--minutes` value on both estimate and lock before launching. The run reads the locked limit. Override the working-data estimate with `--working-mib` if necessary. The environment, other checkouts and unrelated caches are outside the data estimate.

```sh
python -m commons_lab estimate --data local/three --profile confirm
python -m commons_lab lock --profile confirm --data local/three --out runs/confirm/protocol.lock.json
python -m commons_lab run --protocol runs/confirm/protocol.lock.json --out runs/confirm
python -m commons_lab verify --run runs/confirm --before-test
python -m commons_lab evaluate --run runs/confirm --sealed
python -m commons_lab report --run runs/confirm
python -m commons_lab verify --run runs/confirm
```

For the delivered confirmation replace the first two commands above with these exact limit settings before running. The default budget is still available for other sessions.

```sh
python -m commons_lab estimate --data local/three --profile confirm --minutes 240
python -m commons_lab lock --profile confirm --data local/three --out runs/confirm/protocol.lock.json --minutes 240
```

A complete pre-evaluation run can be reported with a pending score using `python -m commons_lab report --run runs/confirm` between verification and evaluation. The evaluator archives that report and preserves the full cohort of 40 final checkpoint digests before scoring. Scores are committed per arm. A retry on a partial evaluation checks and reuses committed scores. After completion, another evaluation command only verifies the completed phase. Inspect `runs/confirm/sealed/reads.jsonl` to count reads. Keep `local/three/sealed-use.json` and the lock with the study. Never transfer that panel into further policy tuning.

## Recovery

Use Ctrl+C once to request a safe boundary. Exit status 75 indicates a timed session pause. Re-run only one worker suite at a time. These commands are read-only for progress and stateful for resume.

```sh
python tools/progress.py runs/pilot
python -m commons_lab resume --run runs/pilot
python tools/progress.py runs/confirm
python -m commons_lab resume --run runs/confirm
```

Each journal append is flushed before the new checkpoint pointer becomes current. A crash after an append can leave an uncommitted tail. Resume validates the durable prefix, truncates the tail, reconstructs source permutations from seed, domain and epoch, verifies each permutation digest, and restores cursor, model, optimizer, CPU RNG, selector, matrix, prior probe, FIFO order, losses and replay RNG. Only complete block boundaries are committed, so partial accumulators at a checkpoint are empty. Corruption, changed inputs, different code or mismatched settings are errors. Recover a damaged state only from a known matching backup, or start a separate run in an unused directory. Completed arms are immutable.

## Build and cleanup

- `python -m commons_lab workbench --run runs/smoke --out dist/Commons-Lab.html --also runs/pilot --also runs/confirm` embeds the three sanitized receipts, fixture models and synthetic library. It excludes real source text, indices and trained real weights.
- With full local runs, `python tools/results.py` regenerates numerical tables. `python tools/build.py` verifies the runs, builds the lab, prepares demo assets and writes the allowlisted ZIP with internal and external SHA-256 checks. `python tools/build.py --from-demo` rebuilds HTML from the existing public files using only the standard library. `--pack-only` uses the already reviewed files. These paths check source digests, protocol identities, the reviewed synthetic passages, model hashes, receipt arithmetic and HTML parity. The allowlist is `configs/release-files.txt`.
- `tools/record_checks.py` compiles this handover's private test logs into the portable `docs/checks.json`. It needs the original `local/` QA logs and repeated run. The independent ZIP verifier, offline acceptance tests and public HTML rebuild do not require those private inputs.
- `tools/record_live.py --solo SOLO_FOLDER --pair PAIRED_FOLDER` compiles `docs/live-checks.json` and `demo/live-cpu.json` from private live journals, checkpoints and browser QA exports. Use the recorded 64-block solo and 160-block paired plans at G seed 19. The public verifier checks both exported traces and the pilot prefixes without these inputs.
- To check the downloaded ZIP before extracting, compare `Get-FileHash -Algorithm SHA256 -LiteralPath .\SONAPSE-SUPERMIX-COMMONS-source.zip` with its sibling `.sha256` file in PowerShell. On Linux use `sha256sum -c SONAPSE-SUPERMIX-COMMONS-source.zip.sha256` from that folder. `python tools/verify_source.py` checks the internal files. Both packing modes also write the same `SHA256SUMS` to the source root so that the working copy can be checked too. A local checksum detects accidental changes without certifying authorship.
- To free space after verified preparation, move the exact three named compressed archives to backed-up storage. To restore, use the offline fetch command. The runtime uses the prepared pack. For full attribution and repeat preparation retain the original bytes somewhere private.
- The derived `local/reference.sqlite`, `.review.json`, `.index.json` and `.passages.json` companions may be backed up and then removed individually if no review work depends on them. Rebuild from the same frozen training partition. Never clear `runs`, the prepared partitions, lock, test-use marker or journals as a cache-cleanup step.
- Avoid opening arbitrary SQLite or training checkpoint files. Treat public JSON and model imports as untrusted. The browser rejects incompatible schemas, unexpected shapes, unsafe links, checksum mismatches and oversized files. A checksum does not prove origin.
