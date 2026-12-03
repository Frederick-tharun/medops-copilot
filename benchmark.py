"""Evaluate the same four passages, with one relevant ID per query."""
import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
from workflow import DOCS, DATA, KeywordRetriever

MODEL = "minishlab/potion-base-2M"
REVISION = "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"


def embedding_search(local):
    import numpy as np
    from model2vec import StaticModel
    from huggingface_hub import snapshot_download
    path = local or snapshot_download(MODEL, revision=REVISION, ignore_patterns=["onnx/*"])
    model = StaticModel.from_pretrained(path)
    vectors = model.encode([d.page_content for d in DOCS])
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def rank(query):
        vector = model.encode([query])[0]
        scores = vectors @ vector / max(np.linalg.norm(vector), 1e-12)
        return [DOCS[i].metadata["id"] for i in np.argsort(-scores, kind="stable")]
    return rank


def evaluate(rank, labels):
    rank(labels[0][0])
    rows, times = [], []
    for query, gold in labels:
        for _ in range(10):
            start = time.perf_counter_ns()
            ids = rank(query)
            times.append((time.perf_counter_ns() - start) / 1e6)
        rows.append({"query": query, "gold": gold, "rank": ids.index(gold)+1 if gold in ids else 0})
    ranks = [row["rank"] for row in rows]
    return {"hit_at_1": statistics.mean(r == 1 for r in ranks),
            "recall_at_2": statistics.mean(0 < r <= 2 for r in ranks),
            "mrr": statistics.mean(1/r if r else 0 for r in ranks),
            "median_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(.95*len(times))-1], "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, help="Local snapshot at the documented revision")
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    labels = json.loads((DATA / "queries.json").read_text())
    retriever = KeywordRetriever()
    results = {"python": platform.python_version(), "machine": platform.machine(),
               "keyword": evaluate(lambda q: [d.metadata["id"] for d in retriever.invoke(q)], labels)}
    if not args.keyword_only:
        results.update(model=MODEL, revision=REVISION, embedding=evaluate(embedding_search(args.model_dir), labels))
    print(json.dumps(results, indent=2))
