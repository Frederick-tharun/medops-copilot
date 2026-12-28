import logging
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

METHODS = {
    "keyword": "Keyword Search",
    "bm25": "BM25 Search",
    "semantic": "Semantic Search",
    "hybrid": "Hybrid Search",
    "rerank": "Hybrid Search + Reranking",
}


def exact_id(query):
    q = query.strip().upper()
    if re.fullmatch(r"[0-9]{6,}", q):
        return "MDR-" + q
    if re.fullmatch(r"Z-[0-9]+-[0-9]+|MDR-[0-9]+", q):
        return q
    return None


STOP = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "to",
    "with",
    "for",
    "that",
    "this",
    "from",
    "and",
    "is",
    "reports",
    "report",
    "records",
    "recall",
    "find",
    "about",
}


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


@dataclass(frozen=True)
class Settings:
    k: int = 60
    depth: int = 20
    shortlist: int = 10
    limit: int = 5
    bm25_min: float = 6.5
    cosine_min: float = 0.60
    logit_min: float = -1.0


def tokenize(text):
    # Keep repeated terms, numbers and intact compound codes alongside their parts.
    parts = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    return [
        word
        for part in parts
        for word in (
            [part] + re.split("[-.]", part) if "-" in part or "." in part else [part]
        )
        if word not in STOP
    ]


def fuse(lists, k=60):
    scores = defaultdict(float)
    for ranking in lists:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))


class Search:
    def __init__(self, docs, settings=Settings()):
        self.docs = {(d.metadata["kind"], d.metadata["id"]): d for d in docs}
        self.keys = list(self.docs)
        self.texts = [d.page_content for d in self.docs.values()]
        self.settings = settings

    @cached_property
    def keyword(self):
        words = [tokens(text) for text in self.texts]
        counts = Counter(t for terms in words for t in terms)
        return words, {t: math.log(1 + len(words) / n) for t, n in counts.items()}

    @cached_property
    def bm25(self):
        return BM25Okapi([tokenize(text) for text in self.texts])

    @cached_property
    def encoder(self):
        from model2vec import StaticModel

        path = Path(os.environ["MEDOPS_MODEL_DIR"]).resolve(strict=True)
        return StaticModel.from_pretrained(str(path))

    @cached_property
    def vectors(self):
        vectors = self.encoder.encode(self.texts)
        return vectors / np.maximum(
            np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
        )

    @cached_property
    def cross(self):
        import torch
        from sentence_transformers import CrossEncoder

        path = Path(os.environ["MEDOPS_RERANK_DIR"]).resolve(strict=True)
        return CrossEncoder(
            str(path),
            device=os.getenv("MEDOPS_DEVICE", "cpu"),
            activation_fn=torch.nn.Identity(),
            local_files_only=True,
        )

    def cosine(self, query):
        vector = self.encoder.encode([query])[0]
        return self.vectors @ vector / max(np.linalg.norm(vector), 1e-12)

    def search(
        self, query, method, includes=lambda row: True, *, strict=False, baseline=False
    ):
        start = perf_counter()
        if method not in METHODS:
            raise ValueError(method)
        eligible = [
            i for i, key in enumerate(self.keys) if includes(self.docs[key].metadata)
        ]
        identity = exact_id(query)
        details = defaultdict(dict)
        notice = ""
        if identity:
            order = [self.keys[i] for i in eligible if self.keys[i][1] == identity]
        elif not eligible or not tokenize(query):
            order = []
        elif method == "keyword":
            words, idf = self.keyword
            terms = tokens(query)
            scores = {}
            for i in eligible:
                common = terms & words[i]
                if common and len(common) >= 0.5 * len(terms):
                    scores[self.keys[i]] = sum(idf[t] for t in sorted(common))
            order = sorted(scores, key=lambda key: (-scores[key], key[1]))
        else:
            order, notice = self.rank(
                query, method, eligible, details, strict, baseline
            )

        latency = (perf_counter() - start) * 1000
        hits = []
        for rank, key in enumerate(order, 1):
            metadata = dict(
                self.docs[key].metadata, scores=details[key], rank=rank, ms=latency
            )
            hits.append(self.docs[key].model_copy(update={"metadata": metadata}))
        return hits, notice

    def rank(self, query, method, eligible, details, strict, baseline):
        cfg = self.settings
        notice = ""

        def record(scores, name, minimum):
            indices = sorted(
                (i for i in eligible if scores[i] >= minimum),
                key=lambda i: (-scores[i], i),
            )
            keys = [self.keys[i] for i in indices]
            for rank, i in enumerate(indices, 1):
                details[self.keys[i]][name] = float(scores[i])
                details[self.keys[i]][name + "_rank"] = rank
            return keys

        if method != "bm25":
            try:
                similarities = self.cosine(query)
                if not np.isfinite(similarities).all():
                    raise ValueError("Non-finite cosine similarity")
                dense = record(similarities, "cosine", -math.inf)
            except Exception:
                if strict:
                    raise
                logger.exception("Semantic search unavailable")
                method = "bm25"
                notice = "Embedding model unavailable. Using BM25 Search."
            if method == "semantic":
                terms = tokens(query)
                order = []
                for key in dense:
                    score = details[key]["cosine"]
                    if score < 0.45:
                        break
                    if (
                        baseline
                        or score >= cfg.cosine_min
                        or (
                            terms
                            and len(terms & tokens(self.docs[key].page_content))
                            >= 0.5 * len(terms)
                        )
                    ):
                        order.append(key)
                return order, notice

        sparse = record(self.bm25.get_scores(tokenize(query)), "bm25", 1e-12)
        # A complete lexical match can be strong even for one common device name.
        terms = set(tokenize(query))

        def supported(key):
            scores = details[key]
            return (
                scores.get("bm25", 0) >= cfg.bm25_min
                or scores.get("cosine", -1) >= cfg.cosine_min
                or (
                    scores.get("bm25", 0) > 0
                    and terms.issubset(tokenize(self.docs[key].page_content))
                )
            )

        if method == "bm25":
            return [key for key in sparse if supported(key)], notice

        merged = fuse([sparse[: cfg.depth], dense[: cfg.depth]], cfg.k)
        for key, score in merged.items():
            details[key]["rrf"] = score
        order = [key for key in merged if supported(key)]
        if method == "rerank" and order:
            candidates = list(merged)[: cfg.shortlist]
            pairs = [(query, self.docs[key].page_content) for key in candidates]
            try:
                logits = np.asarray(self.cross.predict(pairs, show_progress_bar=False))
                if logits.shape != (len(candidates),) or not np.isfinite(logits).all():
                    raise ValueError("Invalid cross-encoder scores")
                for key, score in zip(candidates, logits, strict=True):
                    details[key]["logit"] = float(score)
            except Exception:
                if strict:
                    raise
                logger.exception("Reranking unavailable")
                notice = "Cross-encoder unavailable. Using Hybrid Search."
            else:
                candidates.sort(key=lambda key: -details[key]["logit"])
                order = [
                    key
                    for key in candidates
                    if supported(key) and details[key]["logit"] >= cfg.logit_min
                ]
        return order[: cfg.limit], notice
