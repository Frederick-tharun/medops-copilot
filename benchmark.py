"""Evaluate frozen queries on the public snapshot."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
from workflow import DOCS, DATA, EvidenceRetriever, SNAPSHOT

from ranking import MODEL, REVISION, embedding_search

def evaluate(rank, labels):
    rank(labels[0]["query"])
    rows, times = [], []
    for case in labels:
        for repeat in range(5):
            start = time.perf_counter_ns()
            ids = rank(case["query"])
            times.append((time.perf_counter_ns()-start)/1e6)
        relevant = set(case["gold"])
        first = next((i for i,k in enumerate(ids,1) if k in relevant),0)
        rows.append(dict(**case, first_rank=first, returned=len(ids), top3=ids[:3]))
    summary = {}
    for group in ("exact","semantic","absent"):
        subset = [r for r in rows if r["group"]==group]
        if group == "absent":
            summary[group] = {"abstained":sum(r["returned"]==0 for r in subset),"n":len(subset)}
        else:
            summary[group] = {"hit1":sum(r["first_rank"]==1 for r in subset),
                              "hit3":sum(0<r["first_rank"]<=3 for r in subset),"n":len(subset)}
    return dict(summary=summary, median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1],rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, help="Local snapshot at the documented revision")
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    labels = json.loads((DATA / "queries.json").read_text())
    retriever = EvidenceRetriever()
    results = {"python": platform.python_version(), "machine": platform.machine(), "snapshot_sha256": SNAPSHOT["records_sha256"],
               "keyword": evaluate(lambda q: [d.metadata["id"] for d in retriever.invoke(q)], labels)}
    if not args.keyword_only:
        results.update(model=MODEL, revision=REVISION, embedding=evaluate(embedding_search(args.model_dir, DOCS), labels))
    print(json.dumps(results, indent=2))
