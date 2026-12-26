# Data card · three pinned sources

## Intended use and provenance

This experiment studies byte prediction over three filtered English-language sources. It does not represent the Common Pile as a whole, the Comma training mixture or a representative sample of writing. Published counts are descriptions on [OER Commons](https://huggingface.co/datasets/common-pile/oercommons_filtered), [Python Enhancement Proposals](https://huggingface.co/datasets/common-pile/python_enhancement_proposals_filtered) and [Public Domain Review](https://huggingface.co/datasets/common-pile/public_domain_review_filtered). The project uses the exact repository revisions, filenames and compressed hashes in [sources.json](configs/sources.json). The local counts below come from the preparation receipt.

| Source | Compressed bytes | Rows read | Excluded | Retained |
|---|---:|---:|---:|---:|
| OER | 17,028,282 | 5,249 | 1,083 | 4,166 |
| PEP | 3,723,467 | 655 | 69 | 586 |
| PDR | 2,904,322 | 1,406 | 757 | 649 |
| Total | 23,656,071 | 7,310 | 1,909 | 5,401 |

All three compressed SHA-256 digests matched. The decoded JSONL occupied 74,725,700 bytes. Eligible text occupied 42,459,909 UTF-8 bytes. The eligible full-window training pool has 32,878,976 target positions. Actual exposure is a separate measurement in each run.

## Acquisition and attribution

Only `fetch` needs a network connection. Its 45-second request timeout, three-attempt bound and 64 MiB compressed transfer counter include cache hits and partial responses. Validation failures are quarantined. Preparation rechecks the archives and streams up to 512 MiB decoded total, with an 8 MiB line limit including the terminator. Oversized rows are drained and recorded. JSONL is data only. Neither the code nor the browser executes a document as instructions.

Each partition has a concatenated byte file and a line-oriented metadata ledger. Original bytes remain in the pinned gzip files. The ledger records the archive, one-based decompressed line, digest of the original line, source, revision, padded upstream identifier, content digest, title if provided, URL, nested and top-level authors, licence strings and versioned links, provenance, quality flags, group, split, offsets, lengths and transformation. Stable identifiers combine the domain and a digest of the upstream ID and normalized content. Only line endings are transformed to LF for prediction. Case, punctuation, indentation and spacing remain intact. Names, IDs and metadata are never prepended to the input.

The local eligibility policy recognizes explicit public domain, CC0, CC BY and CC BY-SA terms. For attribution-bearing records require a credited author and an HTTP(S) source URL. Preserve the upstream licence value. Quarantine missing, unfamiliar, conflicting, ambiguous or uncredited terms. A collection name conveys no licence to this project. All retained Review articles carry CC BY-SA 4.0 metadata. See the [attribution](https://creativecommons.org/licenses/by/4.0/) and [attribution-sharealike](https://creativecommons.org/licenses/by-sa/4.0/) source terms. Metadata can be mistaken or incomplete. The filter is a local research decision and provides no rights clearance.

The exclusion ledger records the first disqualifying condition. OER had 5 empty texts, 887 missing required attribution and 191 possible personal-detail matches. PEP had 68 possible personal-detail matches and 1 commercial or link-spam flag. PDR had 754 missing required attribution and 3 possible personal-detail matches. Filtering changes the population substantially. The included Review subset is especially selective.

## Quality checks and leakage

- Reject malformed UTF-8, invalid JSON or schema, empty and markup-only records. Flag suspected contact details using email or phone-like numeric patterns. These conservative patterns also catch some numeric technical examples. Exclude matches. Exclude fixed commercial phrases, at least 10 links at a density above one per 100 characters and navigation-only snippets under 300 characters. The exact regular expressions are versioned in `commons_lab/rights.py`.
- Retain flags for repeated lines (at least five nonblank lines and duplicate fraction ≥0.40), code-like prefixes, NUL or replacement characters. These are proxies at document level. They cannot determine whether a particular hard window is broken or factual. Keep the first three eligible training excerpts per source for local audit and keep the metadata of excluded rows out of public bundles.
- Globally connect identical content digests and normalized URLs (host case, www, trailing slash, fragment and tracking parameters normalized). Retain one exact copy. Separately NFKC-normalize and casefold for word five-grams. Use the bottom 24 distinct CRC32 shingle hashes to retrieve candidates with compatible sizes. Check up to 64 recent postings per key and up to 64 candidates ranked by shared keys. Compare actual shingle sets at Jaccard ≥0.85. Short documents use the whole normalized sequence as one shingle. Join connected components. Candidate bounds, templating, rearrangement and paraphrase can hide overlaps.
- A preliminary aligned scan found 54 cross-split occurrences of repeated 512-byte spans. **Before any real training**, the grouping pass was extended to cover displaced spans. Compute overlapping little-endian 8-byte keys multiplied by a fixed odd integer modulo 2⁶⁴. Find all sliding 128-position minima, including ties. At each qualifying position fingerprint the next 384 bytes with BLAKE2b-128. An identical 512-byte stretch necessarily has a common minimum among its first 128 positions with room for that fingerprint. Equal fingerprints join components conservatively, including some shorter matches. This can group independent works with common boilerplate.
- The final preparation made 4,777 exact candidate checks and joined 12 near-duplicate edges, 1 URL edge and 524 additional shared-passage edges. The separate aligned audit found zero residual 512-byte matches between groups or splits at stride 128. This does not rule out shorter similarities or all leakage. The split seed and eligibility rules did not change. The preliminary audit is retained locally at `local/pre-span-audit/audit.json`.
- Use the lexicographically earliest stable ID as the global component ID. SHA-256 of the compact JSON pair [commons-global-v1, group ID], taking its first 16 hex digits modulo 100, assigns buckets 0–79 to train, 80–84 to probe, 85–89 to development and 90–99 to test. There are 4,864 global components. Group count by source can overlap if a group contains multiple domains. The fractions apply to groups in expectation, never to exact byte totals.

## Frozen counts

| Domain | Partition | Groups | Documents | Valid target bytes | PD | CC BY 4.0 | CC BY-SA 4.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| OER | Train | 2,912 | 3,327 | 20,285,312 | 171 | 2,833 | 323 |
| OER | Probe | 213 | 230 | 1,114,126 | 13 | 197 | 20 |
| OER | Dev | 183 | 212 | 1,628,147 | 4 | 189 | 19 |
| OER | Test | 347 | 397 | 3,616,992 | 16 | 342 | 39 |
| PEP | Train | 446 | 465 | 7,945,216 | 465 | 0 | 0 |
| PEP | Probe | 28 | 30 | 384,836 | 30 | 0 | 0 |
| PEP | Dev | 25 | 25 | 338,200 | 25 | 0 | 0 |
| PEP | Test | 61 | 66 | 1,147,399 | 66 | 0 | 0 |
| PDR | Train | 523 | 523 | 4,648,448 | 0 | 0 | 523 |
| PDR | Probe | 26 | 26 | 255,097 | 0 | 0 | 26 |
| PDR | Dev | 35 | 35 | 213,927 | 0 | 0 | 35 |
| PDR | Test | 65 | 65 | 607,314 | 0 | 0 | 65 |

Training dropped 212,749 / 29,294 / 32,852 tail bytes respectively. No eligible real training document was shorter than one full window. The scoring panels are much smaller than the available totals. See [PROTOCOL](PROTOCOL.md). Every probe contains eight distinct groups. The sealed partition is prepared once and opened for scoring only through the frozen evaluation command.

| Identity | SHA-256 |
|---|---|
| Data | `93a8e47d233e431672381f2ded6774e483af76850407673b8a7f381de132746b` |
| Sorted split | `5d750de0981409639f5c31047329b686f5981fe9aa1135361843faadca52623b` |
| Frozen panels | `d64c93ae23d4cd800fd8d1b88796166bbdd283254b4c19393c2acf12522632d8` |

## Retrieval and distribution

SQLite stores training passages of 560 Unicode code points with stride 440. It requires all query terms, quotes terms in parameterized FTS5 matches and ranks by BM25, keeping one result per document and at most three. The fallback scores matching word counts divided by length after the same all-term requirement. The browser uses the latter ranking and a ≤4 MiB JSON subset of first passages distributed across domains. Its tokenization and tie breaking differ from SQLite. Absence in a subset cannot demonstrate absence in the full corpus. A brief contains local excerpts and original terms. No passage is supplied to the predictor for scoring.

Eight authored synthetic lookup labels in `configs/questions.json` test evidence identifiers when present and withheld. Each identifier must occur in only its supporting document. These are easy, exact-key queries. There is no independent real judgement set. Reviewers can start with the local `reference.review.json` queue and investigate alternative support before scoring real negatives. Keep search threshold selection separate from any future evaluation set.

| Class | Local inventory | Source archive |
|---|---|---|
| Code and generated synthetic fixtures | Package, configs and smoke run | Source, generator and sanitized demonstration included |
| Original text and bylines | Cache, local binary and JSONL ledgers | Excluded |
| Real excerpts and indices | Audit sample, SQLite, passages, briefs and review queue | Excluded |
| Model weights and training states | Run folders and portable exports | Synthetic demonstration weights only |
| Observations | Per-block logs, checksums and score totals | Selected aggregate receipts and numerical tables only |

The public release excludes the real source material, real search indices and unreviewed real weights. The live receipts contain numerical metrics and source decisions. The original terms for each source still apply. Rebuilding an index requires unused destinations for the database and its review, metadata and passage files. Keep edited review files separately before rebuilding.
