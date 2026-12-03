# MedOps Copilot

A local review desk for a fictional CT-03 equipment register. Select a service event, inspect its draft and cited document, then approve or reject it. Approval saves the reviewed text to SQLite. All records are invented. The app has no connection to equipment, patients or service systems.

## Launch from a clean clone

Use Python 3.12 and Git. From the folder containing the downloaded bundle:

```sh
git clone medops-copilot.bundle medops-copilot
cd medops-copilot
python -m pip install uv==0.13.9
uv sync --frozen
uv run --frozen python app.py
```

The ZIP contains the same tracked source. Extract it and start at the pip command. On Windows, use `py -3.12 -m pip install uv==0.13.9` if needed. Open http://127.0.0.1:5050. Dependencies download once. The desk itself requires no network, API account or model download. Stop with Ctrl+C.

Try E02 and inspect D1. Choose Reject draft. Prepare E02 again and approve. E03 demonstrates missing evidence. Review survives browser refresh while the same server runs. Pending reviews expire on process restart. Saved requests persist in `requests.sqlite`. Inspect them after an approval:

```sh
uv run --frozen python -c "import sqlite3; print(sqlite3.connect('requests.sqlite').execute('select id,draft from requests').fetchall())"
uv run --frozen python -m unittest -v
```

## Implementation and ownership

Each short fictional policy is one LangChain Document with a stable ID. A BaseRetriever ranks by unique token overlap and discards zero-overlap documents. The selected event must corroborate one of the first two candidates via its curated document link. A LangChain prompt template produces a deterministic, extractive draft with event and document citations. This bounded generation choice lets a reviewer trace every routing statement. There is no generative language model in the default demo.

LangGraph owns the typed workflow: history → retrieve → draft → interrupt → decision → save. Missing evidence and rejection terminate without creating a database. The app binds the reviewed draft to a signed session and run ID, checks form tokens, serializes decisions within the local process and makes repeated database writes idempotent. The human owns the decision. The author owns synthetic labels, document links and evaluation assumptions. A production owner would need authenticated roles, durable checkpoints, versioned evidence and an audit policy. Scope is a single-process local demo.

## Retrieval evaluation

```sh
uv sync --frozen --extra benchmark
uv run --frozen --extra benchmark python benchmark.py
```

The first embedding run downloads the public, revision-pinned [potion-base-2M model](https://huggingface.co/minishlab/potion-base-2M). To run offline, pass `--model-dir PATH` pointing to the unpacked snapshot at the revision in benchmark.py. The benchmark encodes four passages once and ranks by cosine similarity. Both methods use identical document text, fixed corpus-order tie breaks and 16 frozen, single-label queries. Each query runs ten times after one warm-up. Timings include query encoding or tokenization and ranking. They exclude model loading and indexing.

| Method | Hit@1 | Recall@2 | MRR | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Keyword | 9/16 | 9/16 | 0.563 | 0.023 | 0.056 |
| Pretrained embedding | 16/16 | 16/16 | 1.000 | 0.053 | 0.109 |

See [measured query-level output](reports/benchmark.json). With one relevant passage, Recall@2 is the fraction for which it appears in the first two. MRR averages reciprocal rank, assigning zero to omissions. Lexical matching misses “timetable conflict” for calendar mismatch. Dense ranking can return a nearest neighbor even for an irrelevant query. These tiny, author-labeled data favor simple topics. They cannot establish generalization or safety. A stronger evaluation would hold out new event types, add negatives and measure false acceptance and citation accuracy separately. The desk keeps the cheaper keyword method because events use controlled vocabulary and have curated links. The benchmark deliberately excludes that link from both rankers.

## Docker

```sh
docker build -t medops-copilot .
docker run --rm -p 127.0.0.1:5050:5050 -v medops-records:/records medops-copilot
```

## Publish a new private repository

From a bundle clone, the origin initially points to the local bundle. The following POSIX shell commands check the login, create a **new private** repository and push only if creation succeeds. Run from the cloned project. The separate remote name preserves the bundle origin.

```sh
gh auth login --hostname github.com
test "$(gh api user --jq .login)" = "Frederick-tharun" &&
  gh auth setup-git &&
  gh repo create Frederick-tharun/medops-copilot --private --source=. --remote=portfolio --push
```

[Beginner VS Code course](COURSE.md) · [Official LangGraph interrupt guide](https://docs.langchain.com/oss/python/langgraph/interrupts) · [LangChain retrieval guide](https://docs.langchain.com/oss/python/langchain/retrieval)
