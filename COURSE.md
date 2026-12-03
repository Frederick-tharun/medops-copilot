# Build the CT-03 review desk in two days

Keep a clone open as a reference. Do the exercises in a second, empty directory so you can compare each experiment with working code.

## Day 1 · From an empty folder to a cited draft

1. In VS Code choose File → Open Folder and create an empty folder called medops-lab. Choose Terminal → New Terminal. Create first.py with a single line:

   ```python
   print("CT-03")
   ```

   Save, then run `python first.py`. Checkpoint: the terminal prints CT-03. Change the string and predict the output. If Python is missing, install Python 3.12 and reopen the terminal.

2. Copy pyproject.toml and uv.lock from the reference into the lab. Run `python -m pip install uv==0.13.9` then `uv sync --frozen`. With the VS Code Python extension, select Python: Select Interpreter and choose the lab’s .venv. Run `uv run python -c "import langgraph; print('ready')"`. Explain why a lockfile includes indirect dependencies.

3. Create a data folder and copy the two fixture files history.json and documents.json. In first.py add these lines:

   ```python
   import json
   from pathlib import Path
   rows = json.loads(Path("data/history.json").read_text())
   for key, asset, date, note, source in rows:
       print(key, asset, note, source)
   ```

   Run the file. Identify the event with no linked source. Explain why an event ID and a document ID describe different evidence.

4. Rebuild workflow.py from the reference in sections. Start with imports through KeywordRetriever, then run `uv run python -c "from workflow import KeywordRetriever; print(KeywordRetriever().invoke('badge'))"`. Check metadata for D1. Try “identifier does not match” and explain what token overlap misses. Add State, history, retrieve, FORM and draft. Run the following as probe.py:

   ```python
   from workflow import history, retrieve, draft
   state = {"event_id": "E02"}
   state.update(history(state))
   state.update(retrieve(state))
   print(draft(state)["draft"])
   ```

   Checkpoint: both E02 and D1 appear in the text. Identify the exact sentence in the source.

## Day 2 · Approval, evaluation and a demo

5. Add review and build_graph from the reference. Trace the conditional edges with your finger. Add app.py and templates/desk.html. Run `uv run python app.py`, open the local address in the README, and reject E02. In a fresh lab there should be no requests.sqlite file. Repeat with E03. Approve E02 and inspect SQLite with the README command. Explain why placing a write before interrupt could duplicate a side effect on resume.

6. Copy test_app.py and run `uv run python -m unittest -v`. Read test_stale_tab. Predict the status if an older page approves a superseded draft. Add an assertion that approving E01 cites D2 and E01. Checkpoint: each test gets a temporary database and all tests pass.

7. Copy queries.json into data and benchmark.py into the lab. Run both evaluation commands from the README. Open the per-query rows. Pick one disagreement and explain the tokenization and label behind it. Add four new labeled paraphrases **before** running them. Keep their scores separate from the original 16. Explain why repeating a query ten times helps timing but does not increase the number of independent quality examples.

8. Open Source Control, initialize Git, copy .gitignore from the reference and stage only source, fixtures, lock and tests. Commit once for the workflow and once for your evaluation change. Review the diff before each commit. Compare .github/workflows/check.yml and Dockerfile with the commands you ran. Practice a 90-second demo: show the evidence, reject a draft, trigger a missing document, approve a new draft, then show one retrieval failure.

**Interview prompts.** What did you own? Explain the data contract, label choices and approval boundary. Why a graph? Show which edges make saving unreachable without approval. What does the benchmark measure? Separate ranking from the integrity check and human review. What breaks with two workers? The in-memory checkpoint and process lock are local, so production requires a shared transactional design.
