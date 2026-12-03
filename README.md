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
| Search | The default ranker uses exact ID lookup and weighted keyword matching. Optional semantic search uses Model2Vec embeddings and cosine similarity. |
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

## Optional semantic search and benchmark

Install the optional dependencies and download the pinned embedding model once.

```sh
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark python -c 'from huggingface_hub import snapshot_download; from ranking import MODEL,REVISION; snapshot_download(MODEL,revision=REVISION,local_dir=".model",ignore_patterns=["onnx/*"])'
MEDOPS_MODEL_DIR="$PWD/.model" MEDOPS_PORT=5051 uv run --frozen --extra benchmark python app.py
```

Select **Semantic** in the desk and search **rust on needle guide**. Reproduce the retrieval comparison with this command.

```sh
uv run --frozen --extra benchmark python benchmark.py --model-dir .model
```

The comparison uses 20 author-labeled queries against the same snapshot. Timing covers warm retrieval and excludes model loading and indexing.

| Method | Exact ID ranked first | Paraphrase match ranked first | Absent queries with no result | Median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Keyword | 6/6 | 1/8 | 6/6 | 0.055 / 0.109 ms |
| Embeddings + ID lookup | 6/6 | 7/8 | 5/6 | 0.089 / 0.217 ms |

Embeddings found more paraphrase matches and also returned an unrelated result for a hospital service invoice query. See the [query-level results](reports/benchmark.json).

## Tests and Docker

Run the test suite with Python's built-in test runner.

```sh
uv run --frozen python -m unittest -v
```

For a containerized setup, build and run the app with Docker, then open the same local URL.

```sh
docker build -t medops-copilot:v2 .
docker run --rm -p 127.0.0.1:5051:5050 -v medops-fda-notes:/records medops-copilot:v2
```

[Two-day VS Code walkthrough](COURSE.md)
