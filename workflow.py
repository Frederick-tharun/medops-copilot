"""A fictional records desk. All draft content is extractive and deterministic."""
import json
import re
import sqlite3
from pathlib import Path
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

DATA = Path(__file__).parent / "data"
HISTORY = json.loads((DATA / "history.json").read_text())
DOCS = [Document(page_content=f"{title}. {body}", metadata={"id": key})
        for key, title, body in json.loads((DATA / "documents.json").read_text())]


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - set("a an the in of to is for belongs queue review".split())


class KeywordRetriever(BaseRetriever):
    def _get_relevant_documents(self, query, *, run_manager):
        words = terms(query)
        hits = [(len(words & terms(doc.page_content)), doc) for doc in DOCS]
        return [doc for score, doc in sorted(hits, key=lambda hit: -hit[0]) if score]


class State(TypedDict, total=False):
    event_id: str
    request_id: str
    history: list
    event: list
    evidence: str
    source: str
    draft: str
    status: str


def history(state):
    rows = [row for row in HISTORY if row[1] == "CT-03"]
    event = next(row for row in rows if row[0] == state["event_id"])
    return {"history": rows, "event": event}


def retrieve(state):
    event = state["event"]
    hits = KeywordRetriever().invoke(event[3])
    # A curated event-to-policy link must corroborate the lexical candidate.
    doc = next((d for d in hits[:2] if d.metadata["id"] == event[4]), None)
    if doc is None:
        return {"status": "Missing evidence"}
    return {"evidence": doc.page_content, "source": doc.metadata["id"], "status": "Matched"}


FORM = PromptTemplate.from_template(
    "Maintenance request · CT-03\nReview the fictional record “{note}” from {date} [{event}]."
    "\nDocumented routing: {evidence} [{source}]"
)


def draft(state):
    key, _, date, note, _ = state["event"]
    return {"draft": FORM.format(note=note, date=date, event=key, evidence=state["evidence"],
                                 source=state["source"]), "status": "Awaiting review"}


def review(state):
    choice = interrupt({"draft": state["draft"]})
    return {"status": "Approved" if choice == "approve" else "Rejected"}


def build_graph(database):
    def save(state):
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, draft TEXT NOT NULL)")
            db.execute("INSERT INTO requests VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                       (state["request_id"], state["draft"]))
        return {"status": "Saved"}

    graph = StateGraph(State)
    for node in (history, retrieve, draft, review, save):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "history")
    graph.add_edge("history", "retrieve")
    graph.add_conditional_edges("retrieve", lambda s: "draft" if s["status"] == "Matched" else END)
    graph.add_edge("draft", "review")
    graph.add_conditional_edges("review", lambda s: "save" if s["status"] == "Approved" else END)
    graph.add_edge("save", END)
    return graph.compile(checkpointer=InMemorySaver())
