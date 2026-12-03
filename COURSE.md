# Two days in VS Code · from one line to a reviewed FDA note

## Day 1 — read the evidence and build search

1. Create an empty medops-lab folder and open it with VS Code. In Explorer create first.py. Type just `print("JAK")`, save, open Terminal → New Terminal, and run `python3 first.py`. Checkpoint: JAK appears. Find that code on the FDA classification page linked in the README.
2. Keep the release open in a second window. Copy pyproject.toml, uv.lock and data/public.json into the same relative paths in the lab. Run `uv sync --frozen`. Choose Python: Select Interpreter and select .venv. Replace the one-line program with:

   ```python
   import json
   from pathlib import Path
   snapshot = json.loads(Path("data/public.json").read_text())
   for source, counts in snapshot["coverage"].items():
       print(source, counts["raw"], counts["unique"])
   ```

   Run `uv run python first.py`. Expect 23/23 and 212/212. Exercise: print the first record's source URL. Explain why the raw count and unique count can differ and why a unique report is not a unique failure.
3. Copy ranking.py and workflow.py. Create probe.py:

   ```python
   from workflow import EvidenceRetriever
   for doc in EvidenceRetriever(kind="recall").invoke("image rotation")[:3]:
       print(doc.metadata["id"], doc.metadata["date"], doc.page_content)
   ```

   Compare this result with a nonexistent ID. Change kind to event. Checkpoint: each result must satisfy its source filter. Explain why two distinct recall IDs can have identical topic descriptions.
4. Read normalize in ingest.py. Trace one field from API row to card. Exercise: identify two excluded fields and explain why neither is needed to review public evidence. Run the ingestion command to a new file. Compare hashes and totals with the shipped fixture.

## Day 2 — own the decision and measure retrieval

5. Copy app.py and templates/desk.html. Run the Mac launch command in the README. Inspect Z-0037-2025, reject it, then approve a new draft. Use the following command in the lab after approval:

   ```sh
   uv run python -c 'import sqlite3; print(sqlite3.connect("review-notes.sqlite").execute("select draft from notes").fetchall())'
   ```

   Checkpoint: exactly one note in a fresh lab. Explain why the database write follows the second LangGraph interrupt.
6. Copy test_app.py and run `uv run python -m unittest -v`. Read the stale-tab and source-filter tests. Exercise: add a test that a reversed date range returns HTTP 400. Verify the new test passes.
7. Copy benchmark.py and data/queries.json. Follow the semantic install and benchmark commands. Compare one missed paraphrase and one false match with their gold IDs. Exercise: write three additional untouched queries in a separate file before trying either ranker. Explain why exact-ID success and high paraphrase accuracy measure different capabilities.
8. Practice a 90-second interview demo. Open a source record, show a paraphrase search, reject one draft, approve another, and explain the invoice false positive. State who wrote the topic summaries, who reported the incidents and who decides which evidence belongs in an internal note. Explain what additional evaluation and access controls would be needed for multi-user deployment.
