# MedOps Copilot

MedOps Copilot is a local evidence review desk for CT device recalls and adverse event reports. Search a snapshot of 235 public FDA records, open the original source, and turn a selected record into a cited internal note. A reviewer must approve the draft before it is saved to SQLite.

![MedOps Copilot showing the cited draft for FDA recall Z-0037-2025 with Approve and save and Reject draft buttons](docs/medops-copilot-review.png)

## Run locally

Install uv, then run these commands in a terminal. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/Frederick-tharun/medops-copilot.git
cd medops-copilot
uv python install 3.12
uv sync --frozen
MEDOPS_PORT=5051 uv run --frozen python app.py
```

Open [the evidence desk](http://127.0.0.1:5051). The default keyword search uses the bundled snapshot and works offline after setup. It requires no API key.

## Try a complete review

1. Enter **Z-0037-2025**, choose **Device recalls**, and click **Search records**. The result is **Corrosion of central axis in needle guide**.
2. Open **FDA record** or **Source JSON** to inspect the evidence, then click **Review Z-0037-2025**. The desk displays a cited draft under **Awaiting review**.
3. Click **Approve and save**. The desk displays **Saved** and writes the note to `review-notes.sqlite`. Choosing **Reject draft** instead ends the review without adding a note.
4. Search the same ID with **MAUDE reports** selected. The desk displays **No matching evidence**.

To explore keyword search by topic, enter **image rotation** with **Both sources** selected.

## Tech stack

| Layer | Tools and role |
| --- | --- |
| Web app | Python 3.12 and Flask serve a browser UI built with Jinja, HTML, and CSS. |
| Evidence and drafting | LangChain Core carries source metadata and fills a deterministic note template from the selected record. |
| Review workflow | LangGraph pauses for evidence selection and the approval decision. Its in-memory checkpoints let a review survive a browser refresh while the server is running. |
| Search | Exact lookup precedes keyword, BM25, Model2Vec, hybrid RRF or hybrid with MiniLM reranking. |
| Data and storage | A bundled JSON snapshot comes from openFDA. SQLite stores approved notes locally. |
| Tooling | uv locks dependencies, Docker can run the app in a container, and GitHub Actions runs the Python `unittest` suite. |

The desk is a single-user demo. Drafting uses a template filled from the selected source. The reviewer determines whether the evidence is relevant to a local device.

## FDA data and provenance

The snapshot covers FDA product code **JAK**. It contains **23 device recalls** initiated in 2024 and **212 MAUDE reports** received in 2024. The dates describe when the recall began or when the FDA received the report. Some recall IDs end in 2025.

Every result links to the FDA record and its source JSON. The fixture records the retrieval timestamp, query filters, paginated source URLs, and a SHA-256 digest of the normalized records. The importer excludes patient records, contact fields, and free-text MAUDE narratives. Report counts alone cannot establish causation or failure rates.

Fetch a fresh snapshot for comparison with this command.

```sh
uv run --frozen python ingest.py --output snapshot.new.json
```

[Device recall API](https://open.fda.gov/apis/device/recall/) · [Device event API](https://open.fda.gov/apis/device/event/) · [FDA product code JAK](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpcd/classification.cfm?id=JAK) · [openFDA licensing](https://open.fda.gov/license/)

## Retrieval and human review

Reviewers may have a precise report key, a device model or a description in different words from the FDA fields. A false match can put irrelevant evidence in a review note. The desk exposes the source and scoring evidence, allows abstention and leaves the decision with a human.

```mermaid
flowchart TD
    Q[Flask query + source and inclusive dates] --> F[Eligible records]
    F --> I{Exact ID syntax?}
    I -->|Yes| E[Matching eligible record or empty]
    I -->|No, hybrid| B[BM25 top 20]
    I -->|No, hybrid| S[Model2Vec top 20]
    I -->|No, standalone| A[Keyword, BM25 or cosine]
    B --> R[Deduplicate and fuse by source + ID]
    S --> R
    R --> H[Check retrieval support]
    H --> C[Optional MiniLM on first 10 fused pairs]
    C --> L[Keep supported hits above logit cutoff, up to 5]
    H -->|Hybrid only| L2[Up to 5 supported hits]
    E --> G{Any evidence?}
    A --> G
    L --> G
    L2 --> G
    G -->|No| N[Stop without draft]
    G -->|Yes| D[Select record and fill cited template]
    D --> V{Human review}
    V -->|Approve| DB[(SQLite)]
    V -->|Reject| X[End]
```

- **Keyword** retains IDF-weighted unique-token overlap with at least half the query terms present.
- **BM25Okapi** discounts repeated occurrences through saturation and adjusts for field length. The cached index uses title, maker, detail and category. Lowercase tokens retain repeated terms, numbers and compound codes plus their components. Corpus statistics are global. Filters apply before ranking and truncation.
- **Semantic** encodes these same fields once with Model2Vec potion-base-2M. Normalized dot products give cosine similarity. The original baseline uses a 0.45 floor. The desk also requires cosine ≥0.60 or at least half the keyword terms in common.
- **Hybrid** uses one-based reciprocal rank fusion, `RRF(d) = Σ 1/(k + rank(d))`, over lists containing d. Ranks 1 and 3 give 1/61 + 1/63 ≈ 0.03227 at k=60. A single rank 1 gives 0.01639. Ties use source then ID. Each source list contributes at most once per record.
- **Reranking** scores the query and each shortlisted document together with MS MARCO MiniLM L6 v2. Higher logits rank first, with fused order breaking ties. These uncalibrated scores appear in Technical details alongside available ranks and search time. First use includes lazy setup. An exact ID bypasses scoring, even if missing.

### Thresholds and fallback

Pass a `Settings` instance to `Search(DOCS, settings)` in workflow.py or benchmark.py to change k, depth, shortlist, limit or cutoffs. The 12 provisional [development cases](data/dev.json) supplied six positive and six negative examples. Before gating, maximum BM25 scores ranged up to 6.12 for negatives and started at 8.24 for positives. Cosine overlapped (negative maximum 0.590, positive minimum 0.579). Top reranker logits ranged up to about −5 for negatives and started at 2.74 for positives. These small-sample observations motivated conservative defaults.

BM25 accepts scores ≥6.5 or positive scoring full token coverage. Hybrid also accepts cosine ≥0.60. With any support, reranking takes the first ten fused candidates and requires both support and a logit ≥−1. If all fail, the graph ends before selection. Missing embeddings trigger BM25, and a missing reranker triggers hybrid. The UI displays the fallback. Full benchmarks raise on model errors.

## macOS setup with all five methods

From this checkout with Homebrew, run the following. The model download is explicit and needs network access once. The pinned revisions are in [download_models.py](download_models.py). Hugging Face resolves the requested MiniLM-L-6-v2 alias to MiniLM-L6-v2.

```sh
brew install uv
uv python install 3.12
uv sync --frozen --extra benchmark
.venv/bin/python download_models.py
export MEDOPS_MODEL_DIR="$PWD/.model" MEDOPS_RERANK_DIR="$PWD/.reranker"
MEDOPS_PORT=5051 .venv/bin/python app.py
```

CPU is the default. Set `MEDOPS_DEVICE=mps` for compatible Apple Silicon. The semantic and rerank extras omit plotting dependencies. The basic installation above supports offline lexical search. No hosted inference or API key is required.

## Reproduce the evaluation

After the setup above, run these from the repository root.

```sh
.venv/bin/python -m unittest -v
MEDOPS_INTEGRATION=1 .venv/bin/python -m unittest -v
.venv/bin/python benchmark.py --dataset dev
.venv/bin/python benchmark.py
.venv/bin/python benchmark.py --dataset expanded
CHROME_BIN="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" uv run --frozen --extra benchmark --with playwright python scripts/browser_smoke.py
```

The [frozen 20](data/queries.json) and [historical run](reports/benchmark.json) remain available. The [40 additions](data/expanded.json) cover IDs, synonyms, medical terms, abbreviations, misspellings, multiple keywords and hard negatives. All new labels are provisional and await independent review. Positive examples refer to snapshot IDs. An absent label concerns the bundled fields only. Development and evaluation have disjoint query strings but can share records.

### Frozen results on arm64 CPU, Python 3.12.16

All methods ranked 6/6 exact IDs first. Hit rates and MRR use the 14 positive queries. Abstention and false positives use the six absent queries. The extra semantic row measures the desk guard separately.

| Method | Paraphrase @1 | Hit@1 / @3 / @5 (%) | MRR | Abstain / FP | Median / p95 ms |
|---|---:|---:|---:|---:|---:|
| Keyword | 1/8 | 50 / 50 / 50 | .512 | 6 / 0 | .021 / .030 |
| BM25 | 2/8 | 57.1 / 57.1 / 57.1 | .583 | 6 / 0 | .059 / .252 |
| Semantic baseline | 7/8 | 92.9 / 92.9 / 92.9 | .929 | 5 / 1 | .134 / .177 |
| Hybrid | 3/8 | 64.3 / 71.4 / 71.4 | .667 | 6 / 0 | .192 / .252 |
| Hybrid + reranking | 4/8 | 71.4 / 71.4 / 71.4 | .714 | 6 / 0 | .241 / 13.627 |
| Semantic desk | 3/8 | 64.3 / 64.3 / 64.3 | .643 | 6 / 0 | .156 / .200 |

MRR uses the first judged match in the returned list, zero on a miss. Hybrid output is capped at five. Only exact IDs have exhaustive labels, giving precision@5 of 0.20 with five fixed slots and recall@5 of 1.0. Other queries may have additional relevant records. Five warm repetitions per query include filtering and result construction, excluding Flask and graph overhead. P95 uses nearest rank. One-time setup took 0.71 ms for keywords, 0.99 ms for BM25, 25.27 ms for Model2Vec, 8.44 ms for vectors and 716.72 ms for the cross-encoder including imports.

The semantic baseline led on paraphrases but returned evidence for the service invoice. All desk modes abstained there. Reranking improved hybrid top-one by one query and added substantial tail latency. Exact lookups and early abstentions hide that cost in the median. On the provisional 60, reranking reduced false positives from 3/14 to 1/14 versus hybrid while Hit@5 fell from 38/46 to 35/46. These samples are too small to establish general superiority.

[Grouped CSV](reports/hybrid/frozen/summary.csv) · [Query traces](reports/hybrid/frozen/results.json) · [Quality](reports/hybrid/frozen/quality.png) · [Abstention](reports/hybrid/frozen/abstention.png) · [Latency](reports/hybrid/frozen/latency.png) · [Expanded](reports/hybrid/expanded/summary.csv) · [Development](reports/hybrid/dev/summary.csv)

## Docker

```sh
docker build -t medops .
docker run --rm -p 127.0.0.1:5051:5050 -v medops-fda-notes:/records medops
```

For offline CPU inference after provisioning both model directories, stop the basic container and run the following.

```sh
docker build --build-arg EXTRA=rerank -t medops-ml .
docker run --rm -p 127.0.0.1:5051:5050 -v medops-fda-notes:/records \
  -v "$PWD/.model:/models/static:ro" -v "$PWD/.reranker:/models/cross:ro" \
  -e MEDOPS_MODEL_DIR=/models/static -e MEDOPS_RERANK_DIR=/models/cross medops-ml
```

Both images use one Waitress process so all requests share the same in-memory review state. They run as user `desk` (UID 10001). The health check calls `/healthz` without creating a review session. A named volume keeps approved notes across restarts. For an existing bind mount, make sure that UID can write to it. Model weights stay outside the image.

To exercise both running images with the network disabled and a temporary SQLite database, run the following after building them.

```sh
scripts/docker_smoke.sh medops
scripts/docker_smoke.sh medops-ml rerank
```

## CI and image releases

[GitHub Actions](.github/workflows/check.yml) checks the lockfile, lint and offline tests on Linux and macOS. A Linux job provisions the two pinned models, runs strict CPU inference and uploads all three benchmark reports as the `hybrid-benchmarks` artifact for 14 days. Separate container checks exercise BM25 and real reranking through HTTP, including approval and the SQLite write.

The frozen checks require all six exact IDs and zero false positives for keyword, BM25, hybrid and reranking. Their minimum first-place paraphrase counts are 1, 2, 3 and 4 out of 8 respectively. Both hybrid methods must retrieve at least four paraphrases in the top five. Timings are descriptive and vary with hardware.

Only a pushed numeric version tag such as `v0.2.0` can publish the tested Linux amd64 base image to `ghcr.io/frederick-tharun/medops-copilot` under that tag. All checks must pass. Only the publish job has package write access. Branch pushes and pull requests do not publish images. To roll back, run the previous image tag with the same notes volume.

## Limitations and next work

The desk scans a small in-memory snapshot under a single review lock. Checkpoints expire on restart. Repeated product fields and near-identical recalls can crowd out other candidates. The general-purpose reranker has no domain calibration. Priorities are independent relevance judgments, more development negatives, and testing larger corpora with inverted and approximate vector indexes before adopting them.

[Original walkthrough](COURSE.md)
