# MedOps Copilot · CT evidence desk

Search 235 public FDA records by topic, manufacturer, device brand, problem or source ID. Filter by source and date, open the original record, select evidence, and approve or reject a cited internal note. The default desk runs entirely locally after dependency installation. No paid key is required.

## Install alongside your current Mac practice branch

Download medops-copilot-v2.bundle to Downloads. Open a Terminal **inside your existing clone**. These commands create a detached sibling worktree at the verified release. Your current branch, changes, practice commits, virtual environment and SQLite file stay in their current directory. Use a new sibling path if the target already exists.

```sh
git bundle verify "$HOME/Downloads/medops-copilot-v2.bundle" &&
git fetch --no-tags "$HOME/Downloads/medops-copilot-v2.bundle" refs/heads/main &&
git merge-base --is-ancestor a31d70e FETCH_HEAD &&
git worktree add --detach ../medops-copilot-fda FETCH_HEAD &&
cd ../medops-copilot-fda
```

If you started from the v1 ZIP and have no Git history, clone the bundle into a fresh folder instead: `git clone "$HOME/Downloads/medops-copilot-v2.bundle" medops-copilot-fda`, then `cd medops-copilot-fda`. The v2 ZIP also works in an empty folder.

With uv available (v1 used 0.13.9), run:

```sh
uv python install 3.12
uv sync --frozen
uv run --frozen python -m unittest -v
MEDOPS_PORT=5051 uv run --frozen python app.py
```

Open http://127.0.0.1:5051. Start with **image rotation**, then try **Z-0037-2025**. Choose **Review Z-0037-2025**, read the note and choose **Approve and save**. Search the same ID under MAUDE to see abstention. Close the server with Ctrl+C. Use `git switch -c my-fda-exercises` inside the new worktree if you want to commit exercises.

## Optional semantic mode

Install the optional locked dependencies, download the model once, then run with its path. The model2vec snapshot is pinned to a commit. It takes about 8 MB for the files used here.

```sh
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark python -c 'from huggingface_hub import snapshot_download; from ranking import MODEL,REVISION; snapshot_download(MODEL,revision=REVISION,local_dir=".model",ignore_patterns=["onnx/*"])'
MEDOPS_MODEL_DIR="$PWD/.model" MEDOPS_PORT=5051 uv run --frozen --extra benchmark python app.py
```

Choose Semantic and search **rust on needle guide**. A retrieved record is a candidate for human inspection. Similarity cannot establish whether any particular scanner is affected.

## Data and provenance

The included snapshot covers JAK product-code device recalls **initiated** from 2024-01-01 through 2024-12-31 and MAUDE reports **received** over the same dates. Some recall identifiers end in 2025. Each card links to FDA's record and a record-specific openFDA query.

| Source | API total | Rows fetched | Unique IDs |
|---|---:|---:|---:|
| Device recall | 23 | 23 | 23 recall product numbers |
| MAUDE | 212 | 212 | 212 MDR report keys |

The checked-in fixture includes the retrieval timestamp, exact paginated URLs, query filters and a normalized-record SHA-256. Several distinct recall product numbers describe the same issue. Report counts cannot estimate incidence or prove causation. JAK membership may include accessories. There are no local asset or maintenance logs in the search index.

```sh
uv run --frozen python ingest.py --output snapshot.new.json
```

The importer limits each endpoint to ten pages of 100, checks raw and unique totals, and replaces the output only after validation. FDA can revise historic data. Compare the new records hash and coverage before adopting a refresh. Recall titles are concise author-written topics keyed by product recall number, derived from the source reason. Unmapped future recalls receive a generic title. MAUDE titles use the matching device brand and details use structured product problems. Patient records, contact fields, narratives, recall actions and GMDN content are excluded. Some FDA problem lists repeat terms.

[Device recalls](https://open.fda.gov/apis/device/recall/) · [MAUDE](https://open.fda.gov/apis/device/event/) · [JAK classification](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpcd/classification.cfm?id=JAK) · [openFDA licensing and exceptions](https://open.fda.gov/license/)

## Retrieval experiment

```sh
uv run --frozen --extra benchmark python benchmark.py --model-dir .model
```

The 20 author-labeled evaluation queries were frozen before measuring results. Neither ranker was trained on them. Both search the same 235 records and share exact-ID handling. Topic labels allow multiple relevant records. Five warm repetitions per query measure timing. Model loading and indexing are excluded. The keyword baseline ranks by inverse-document-frequency weighted overlap and requires half the query tokens to match. The embedding alternative ranks normalized vectors by cosine similarity and discards scores below 0.45. These thresholds are heuristics.

| Method | Exact ID first | Semantic first | Absent cases abstained | Median / p95 ms |
|---|---:|---:|---:|---:|
| Keyword | 6/6 | 1/8 | 6/6 | 0.055 / 0.109 |
| Embedding + ID lookup | 6/6 | 7/8 | 5/6 | 0.089 / 0.217 |

The embedding method returned public reports for a query about a hospital service invoice. No such invoices exist here. An exact ID demonstrates deterministic lookup. The paraphrase and absent-query groups expose the real tradeoff. The small, author-labeled sample supports a demo comparison. It cannot establish external validity. See [query-level measured results](reports/benchmark.json).

## Architecture and limits

LangChain Documents carry source metadata through retrieval. LangGraph routes search → evidence selection → extractive draft → explicit decision → SQLite save. No evidence ends the graph. Rejection ends it before persistence. SQLite uses a unique run ID. Process-local checkpoints support browser refresh and expire on restart. Only approved notes persist in review-notes.sqlite. There is no external messaging action, generative LLM or device-control integration. The app owner curates the fields and labels. The reviewer owns selection and approval. The system is a single-user local demo.

```sh
docker build -t medops-copilot:v2 .
docker run --rm -p 127.0.0.1:5051:5050 -v medops-fda-notes:/records medops-copilot:v2
```

[Two-day VS Code walkthrough](COURSE.md) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
