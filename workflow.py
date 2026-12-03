"""Search and review the bundled public CT evidence collection."""
import os
from functools import lru_cache
from ranking import exact_id, embedding_search
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

DATA = Path(__file__).parent / "data"
SNAPSHOT = json.loads((DATA / "public.json").read_text())
ROWS = SNAPSHOT["records"]
DOCS = [Document(page_content=" ".join(r[k] for k in ("title","maker","detail","category")), metadata=r) for r in ROWS]
STOP = set("a an the of in on to with for that this from and is reports report records recall find about".split())

def tokens(text):
    return set(re.findall(r"[a-z0-9]+",text.lower())) - STOP

WORDS = [tokens(d.page_content) for d in DOCS]
DF = Counter(t for words in WORDS for t in words)
IDF = {t: math.log(1 + len(DOCS)/n) for t,n in DF.items()}

@lru_cache(maxsize=1)
def semantic_rank(path):
    return embedding_search(path,DOCS)

class EvidenceRetriever(BaseRetriever):
    method: str = "keyword"
    kind: str = ""
    after: str = ""
    before: str = ""

    def _get_relevant_documents(self,query,*,run_manager):
        q = tokens(query)
        identity = exact_id(query)
        if self.method == "semantic":
            order = semantic_rank(os.environ["MEDOPS_MODEL_DIR"])(query)
            by_id = {d.metadata["id"]:d for d in DOCS}
            return [by_id[k] for k in order if self.includes(by_id[k].metadata)]
        hits = []
        for doc,words in zip(DOCS,WORDS):
            r = doc.metadata
            if not self.includes(r):
                continue
            if identity:
                if identity == r["id"]:
                    return [doc]
                continue
            common = q & words
            if common and len(common)/len(q) >= .5:
                hits.append((sum(IDF[t] for t in sorted(common)),doc))
        return [doc for _,doc in sorted(hits,key=lambda h:(-h[0],h[1].metadata["id"]))]

    def includes(self,r):
        return ((not self.kind or r["kind"]==self.kind)
                and (not self.after or r["date"]>=self.after)
                and (not self.before or r["date"]<=self.before))

class State(TypedDict,total=False):
    request_id: str
    method: str
    query: str
    kind: str
    after: str
    before: str
    selected: str
    hits: list
    draft: str
    status: str

def retrieve(state):
    retriever = EvidenceRetriever(method=state.get("method","keyword"),**{k:state.get(k,"") for k in ("kind","after","before")})
    hits = [d.metadata for d in retriever.invoke(state["query"])[:10]]
    return {"hits":hits,"status":"Select evidence" if hits else "No matching evidence"}

def select(state):
    choice = interrupt("Select one displayed public record")
    if choice not in [r["id"] for r in state["hits"]]:
        raise ValueError("Record outside search results")
    return {"selected":choice}

def draft(state):
    r = next(r for r in state["hits"] if r["id"] == state["selected"])
    template = PromptTemplate.from_template("Internal evidence note [{id}]\n{kind} record dated {date}: {title}.\nSource field: {detail}.\nSource: {url}\nLocal device applicability has not been assessed.")
    return {"draft":template.format(**r),"status":"Awaiting review"}

def review(state):
    return {"status":"Approved" if interrupt(state["draft"]) == "approve" else "Rejected"}

def build_graph(database):
    def save(state):
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE IF NOT EXISTS notes (id TEXT PRIMARY KEY, draft TEXT NOT NULL)")
            db.execute("INSERT INTO notes VALUES (?,?) ON CONFLICT(id) DO NOTHING",(state["request_id"],state["draft"]))
        return {"status":"Saved"}
    g = StateGraph(State)
    for fn in (retrieve,select,draft,review,save):
        g.add_node(fn.__name__,fn)
    g.add_edge(START,"retrieve")
    g.add_conditional_edges("retrieve",lambda s:"select" if s["hits"] else END)
    g.add_edge("select","draft")
    g.add_edge("draft","review")
    g.add_conditional_edges("review",lambda s:"save" if s["status"]=="Approved" else END)
    g.add_edge("save",END)
    return g.compile(checkpointer=InMemorySaver())
