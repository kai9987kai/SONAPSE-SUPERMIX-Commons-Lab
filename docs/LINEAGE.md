# Research lineage

## What the experiment asks

Can the change on three small probes after a single block guide the next source under a fixed byte budget? The observation is a noisy association. The controller adapts on the training model itself. No proxy training, source-specific reference language model, gradient alignment or bi-level optimization enters this implementation.

- [Common Pile paper, arXiv v1](https://arxiv.org/html/2506.05209v1), especially sections 4 and 5, and [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/52acc050138d6f40dad6f12f91a4ce22-Abstract-Datasets_and_Benchmarks_Track.html) describe a broader source collection and experiments training much larger models. The [Comma mixture card](https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset) describes the consolidated filtered training material. Its stage-dependent rates and repeated exposures motivate separate counters for unique targets and total presentations. COMMONS samples only three individually pinned filtered archives. The Comma scores do not serve as baselines.
- [DoReMi](https://arxiv.org/abs/2305.10429) derives domain weights with proxy-model robust optimization and excess losses. Here the controller repeatedly changes the sampling probabilities using the same small model, without a reference model.
- [Efficient Online Data Mixing](https://arxiv.org/abs/2312.02406) uses bandit-inspired online selection. COMMONS fixes one source per eight optimizer updates, smooths a full row of held-out changes and penalizes adverse domain movement. This incurs repeated probe compute.
- [DoGE](https://arxiv.org/abs/2310.15393) estimates generalization using a bi-level proxy procedure and transfers weights to a larger model. Here rows summarize realized, clipped changes. No claims of reproducing those algorithms, novelty of adaptive mixing or causal transfer follow.

## Code reading

Each revision below is the immutable **Git blob object ID of the inspected file**. File contents were read from the GitHub connector, including the three upstream preparation scripts. The repository link identifies the origin. Branches may change. All implementation and training fixtures in this project were written independently. No upstream source lines, model parameters, archives from sibling projects or benchmark scores were incorporated. The licences below refer to repository code as indicated by its root licence file. Individual data terms remain separate.

| Origin and file | Blob revision | Code licence | Observation and local decision |
|---|---|---|---|
| [r-three/common-pile](https://github.com/r-three/common-pile) · `sources/oercommons/to_dolma.py` | `ab055f35aba391d25bbf54adc5c53e2ba8bc73b6` | MIT | Maps educational metadata to text records. Read nested credit and title independently. |
| [r-three/common-pile](https://github.com/r-three/common-pile) · `sources/pep/to_dolma.py` | `6bbb677559d11fb7b3473b936157ff3ce3afafda` | MIT | PEP numbers and URLs. Keep IDs as strings, accept author arrays. |
| [r-three/common-pile](https://github.com/r-three/common-pile) · `sources/public_domain_review/scrape.py` | `45b53b5c69386fe718c0f3feea56bead02834677` | MIT | Review bylines and versioned share-alike metadata. Check both top-level and nested fields. |
| [kai9987kai/SONAPSE-MICROLEX](https://github.com/kai9987kai/SONAPSE-MICROLEX) · `train.py` | `7fa77a8663c29dc5747928d2704fe90e6ea8e44a` | MIT | Tied recurrent embedding. New byte vocabulary, native two-bias GRU and all-byte targets. |
| [kai9987kai/SONAPSE-MICROLEX](https://github.com/kai9987kai/SONAPSE-MICROLEX) · `campaign.py` | `612ac910b6979ec1f5d5141489862aff475bc346` | MIT | Matched weight comparisons. New train-only greedy tensor upgrade and packed format. |
| [kai9987kai/supermix-dataproject](https://github.com/kai9987kai/supermix-dataproject) · `README.md` | `e7434c9cce2a3f8fd76d5af0b6eaa1e5237877e8` | MIT | Staging and separate fixture purposes. No repository data imported. |
| [kai9987kai/supermix-dataproject](https://github.com/kai9987kai/supermix-dataproject) · `data/training-modes/README.md` | `dada4f8f5165c57d60a8ea6fc29ed3766a160ee5` | MIT | Evidence identifiers and abstention. Independently authored lookup pairs and withdrawal controls. |
| [kai9987kai/SUPERMIX-ANTIPODE](https://github.com/kai9987kai/SUPERMIX-ANTIPODE) · `README.md` | `dffb30c773e545412a282b780f566b8b26ff8ed7` | Apache-2.0 | Verified failure records inspired difficulty logging. Language-model loss supplies no factual verification. |
| [kai9987kai/SONAPSE-SUPERMIX-LANTERN](https://github.com/kai9987kai/SONAPSE-SUPERMIX-LANTERN) · `v2/README.md` | `683ad3311a31f946d459580c7b7c173e049d26fe` | MIT | Delayed credit and inspectable edits motivated per-domain FIFO records and isolated next-block branches. |
| [kai9987kai/SONAPSE-SUPERMIX-PARALLAX](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PARALLAX) · `README.md` | `c89f9688614023041501506a919e77cb273005ec` | MIT | Paired decisions and acceptance failures informed the shifted-row control and fixed comparator. |
| [kai9987kai/SONAPSE-SUPERMIX-Pipeline](https://github.com/kai9987kai/SONAPSE-SUPERMIX-Pipeline) · `README.md` | `d7b43872202d89e9f1267199d5f233c0e4999af7` | MIT | Retain distinct evidence cohorts. Local checksummed receipts have their own schema. |
| [kai9987kai/SUPERMIZ-Muse](https://github.com/kai9987kai/SUPERMIZ-Muse) · `README.md` | `61b6ad04304f78dff4979aa1455b865173d1d716` | MIT | Creative reference use motivates an attributed brief export. No tagged Muse assets bundled. |
| [kai9987kai/SONAPSE-SUPERMIX-ARBOR](https://github.com/kai9987kai/SONAPSE-SUPERMIX-ARBOR) · `README.md` | `fec76979cc04c4a47207b01105669d6386815919` | Unverified | Intervention and controller observations inspired small policy interfaces. No navigation signal mapping. |
| [kai9987kai/Supermix-Expanse-v2](https://github.com/kai9987kai/Supermix-Expanse-v2) · `README.md` | `d87860fbe86569109676282a2d9afdbf4c27ba8a` | MIT | Specialist comparisons motivate the optional larger configuration. No model format support or donor import. |

### Licence file revisions

- r-three/common-pile · `LICENSE` · `ed61d962f7e4346b0da1e1981a457ce8229ecbc2` · MIT
- kai9987kai/SONAPSE-MICROLEX · `LICENSE` · `8c1cd98aab360c0fd3b86408d75e9490437b00dd` · MIT
- kai9987kai/supermix-dataproject · `LICENSE` · `1f579f6902becc180a06cb94e6421796e9c78e79` · MIT
- kai9987kai/SUPERMIX-ANTIPODE · `LICENSE` · `a6a5ff7c7ed1b6602ce3b1fb9b13e27f9b813aff` · Apache-2.0
- kai9987kai/SONAPSE-SUPERMIX-LANTERN · `LICENSE` · `a2e9aa4762e09829c3b53da0f56217ff4c5cd1f7` · MIT
- kai9987kai/SONAPSE-SUPERMIX-PARALLAX · `LICENSE` · `1f579f6902becc180a06cb94e6421796e9c78e79` · MIT
- kai9987kai/SONAPSE-SUPERMIX-Pipeline · `LICENSE` · `1f579f6902becc180a06cb94e6421796e9c78e79` · MIT
- kai9987kai/SUPERMIZ-Muse · `LICENSE` · `1f579f6902becc180a06cb94e6421796e9c78e79` · MIT
- kai9987kai/SONAPSE-SUPERMIX-ARBOR · No root LICENSE obtained. Terms unverified.
- kai9987kai/Supermix-Expanse-v2 · `LICENSE` · `c63083c947b008fc533cb0e3279b54f48db81831` · MIT

## Interfaces and limits

- `retrieval.adapt_example(query, evidence_ids, available)` accepts an already staged training-only passage collection with stable IDs. Map a local grounded-lookup record to its query and list of supporting IDs. An empty list preserves abstention. Missing or held-out IDs raise an error. The function carries the original terms through. Only the local contract was tested.
- `commons.references/1` is a local JSON reference brief with query, evidence list, original provenance and an abstention flag. It is intended for manual review for creative use. Direct import into Muse or the research pipeline is unverified.
- `policy.SourcePolicy` and `policy.MemoryPolicy` define selection and memory hooks. Alternative controllers would require separate protocols. The scale estimate exercises the two-layer model separately. ARBOR, Expanse and other external checkpoint formats have no loader here.
