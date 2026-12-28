"""Measure warm search and one-time setup separately. Never score a fallback."""

import argparse
import csv
import json
import math
import os
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from ranking import METHODS, Search
from workflow import DATA, DOCS, SNAPSHOT


def summarize(rows):
    times = [ms for row in rows for ms in row["times"]]
    result = {
        "n": len(rows),
        "median_ms": median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
    }
    positives = [row for row in rows if row["gold"]]
    absent = [row for row in rows if not row["gold"]]
    if positives:
        for cutoff in (1, 3, 5):
            result[f"hit{cutoff}"] = mean(0 < r["first"] <= cutoff for r in positives)
        result["mrr"] = mean(1 / r["first"] if r["first"] else 0 for r in positives)
    if absent:
        result["abstention"] = mean(not r["returned"] for r in absent)
        result["fpr"] = 1 - result["abstention"]
    if all(row["group"] == "exact" for row in rows):
        result.update(precision5=result["hit5"] / 5, recall5=result["hit5"])
    return result


def evaluate(engine, method, labels):
    def run(query):
        actual = "semantic" if method == "semantic_ui" else method
        return engine.search(query, actual, strict=True, baseline=method == "semantic")[
            0
        ]

    run(next(case["query"] for case in labels if case["group"] == "semantic"))
    rows = []
    for case in labels:
        times = []
        for _ in range(5):
            start = perf_counter()
            hits = run(case["query"])
            times.append((perf_counter() - start) * 1000)
        ids = [doc.metadata["id"] for doc in hits]
        first = next((i for i, key in enumerate(ids, 1) if key in case["gold"]), 0)
        rows.append(
            dict(**case, first=first, returned=len(ids), top5=ids[:5], times=times)
        )
    summary = {"all": summarize(rows)}
    for group in ("exact", "semantic", "absent"):
        subset = [r for r in rows if r["group"] == group]
        if subset:
            summary[group] = summarize(subset)
    return {"summary": summary, "rows": rows}


def charts(results, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, metrics, title in [
        ("quality", ["hit1", "hit3", "hit5", "mrr"], "Retrieval on present queries"),
        ("abstention", ["abstention", "fpr"], "Absent queries"),
        ("latency", ["median_ms", "p95_ms"], "Warm search (ms, log scale)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        width = 0.8 / len(metrics)
        for i, metric in enumerate(metrics):
            positions = [
                x + width * (i - (len(metrics) - 1) / 2) for x in range(len(results))
            ]
            ax.bar(
                positions,
                [r["summary"]["all"][metric] for r in results.values()],
                width,
                label=metric,
            )
        ax.set_xticks(range(len(results)), results.keys())
        ax.set_title(title)
        if name == "latency":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.05)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)


def load_labels(dataset):
    labels = json.loads(
        (DATA / ("dev.json" if dataset == "dev" else "queries.json")).read_text()
    )
    if dataset == "expanded":
        labels.extend(json.loads((DATA / "expanded.json").read_text()))
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.getenv("MEDOPS_MODEL_DIR", ".model"))
    parser.add_argument(
        "--rerank-dir", default=os.getenv("MEDOPS_RERANK_DIR", ".reranker")
    )
    parser.add_argument("--keyword-only", action="store_true")
    parser.add_argument(
        "--dataset", choices=["frozen", "expanded", "dev"], default="frozen"
    )
    parser.add_argument("--out", type=Path, default=Path("reports/hybrid"))
    args = parser.parse_args()
    os.environ.update(
        MEDOPS_MODEL_DIR=args.model_dir, MEDOPS_RERANK_DIR=args.rerank_dir
    )
    labels = load_labels(args.dataset)
    engine = Search(DOCS)
    methods = ["keyword"] if args.keyword_only else [*METHODS, "semantic_ui"]
    setup = {}
    for component in (
        ["keyword"]
        if args.keyword_only
        else ["keyword", "bm25", "encoder", "vectors", "cross"]
    ):
        start = perf_counter()
        getattr(engine, component)
        setup[component] = (perf_counter() - start) * 1000
    results = {method: evaluate(engine, method, labels) for method in methods}
    report = {
        "dataset": args.dataset,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "device": os.getenv("MEDOPS_DEVICE", "cpu"),
        "snapshot_sha256": SNAPSHOT["records_sha256"],
        "settings": asdict(engine.settings),
        "setup_ms": setup,
        "results": results,
    }
    if args.keyword_only:
        print(json.dumps(report))
        return
    from download_models import CROSS, CROSS_REVISION, MODEL, REVISION

    report["expected_models"] = {MODEL: REVISION, CROSS: CROSS_REVISION}
    folder = args.out / args.dataset
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (folder / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            lineterminator="\n",
            fieldnames=[
                "method",
                "group",
                "n",
                "hit1",
                "hit3",
                "hit5",
                "mrr",
                "precision5",
                "recall5",
                "abstention",
                "fpr",
                "median_ms",
                "p95_ms",
            ],
        )
        writer.writeheader()
        for method, result in results.items():
            for group, metrics in result["summary"].items():
                writer.writerow(dict(method=method, group=group, **metrics))
            print(method, result["summary"]["all"])
    charts(results, folder)


if __name__ == "__main__":
    main()
