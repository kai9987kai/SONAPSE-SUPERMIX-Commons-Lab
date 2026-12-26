# Third-party notices and scope

No runtime dependency, browser library, remote font, external script, sibling model or externally sourced corpus is vendored in the source archive. The self-contained page uses browser-native APIs. The fixture model and synthetic examples were created for this project. No general redistribution grant for upstream material is implied.

| Dependency or tool | Purpose | Upstream notices |
|---|---|---|
| Python, including sqlite3 | Runtime and SQLite bindings | [Python](https://docs.python.org/3/license.html) · [SQLite](https://sqlite.org/copyright.html) |
| PyTorch CPU | GRU training and reference inference | [PyTorch licence](https://github.com/pytorch/pytorch/blob/v2.11.0/LICENSE) |
| NumPy | Windows, queues, quantization and score reductions | [NumPy licence](https://github.com/numpy/numpy/blob/v2.4.3/LICENSE.txt) |
| psutil | RAM and process counters | [psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE) |
| pytest | Regression tests | [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| Playwright for Python | Optional local browser checks | [Playwright](https://github.com/microsoft/playwright-python/blob/main/LICENSE) |
| Node.js | Optional numerical reference check in pytest | [Node.js](https://github.com/nodejs/node/blob/main/LICENSE) |

The installed dependency distributions include their own licences and additional notices. Exact runtime pins and transitive packages used for the clean Windows run are in `requirements.lock`. Browser binaries, build environments and CI runner software are external.

The filtered Common Pile archives are separately obtained under their source-specific terms. Keep their accompanying metadata and the local attribution ledger. See [DATA_CARD](DATA_CARD.md) and [LINEAGE](docs/LINEAGE.md) for original sources and inspected code. The compiler, corpus, individual texts, excerpts, index, public aggregate receipts and research weights are separate artefact classes. No warranty of rights or fitness is made.
