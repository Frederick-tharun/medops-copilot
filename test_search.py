import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from benchmark import evaluate, load_labels, summarize
from ranking import METHODS, Search, Settings, fuse, tokenize
from workflow import DOCS, EvidenceRetriever, retrieve


class SearchTest(unittest.TestCase):
    def test_metrics_use_separate_denominators(self):
        rows = [
            dict(group="semantic", gold=["a"], first=2, returned=2, times=[1, 2]),
            dict(group="semantic", gold=["b"], first=0, returned=1, times=[3, 4]),
            dict(group="absent", gold=[], first=0, returned=1, times=[5, 6]),
        ]
        result = summarize(rows)
        self.assertEqual(result["hit1"], 0)
        self.assertEqual(result["hit3"], 0.5)
        self.assertEqual(result["mrr"], 0.25)
        self.assertEqual(result["fpr"], 1)
        self.assertEqual(result["median_ms"], 3.5)
        self.assertEqual(result["p95_ms"], 6)

    def test_frozen_lexical(self):
        engine = Search(DOCS)
        for method, minimum in [("keyword", 1), ("bm25", 2)]:
            with self.subTest(method=method):
                metrics = evaluate(engine, method, load_labels("frozen"))["summary"]
                self.assertEqual(metrics["exact"]["hit1"], 1)
                self.assertEqual(metrics["absent"]["fpr"], 0)
                self.assertGreaterEqual(metrics["semantic"]["hit1"], minimum / 8)

    def test_invalid_model_output(self):
        engine = Search(DOCS)
        engine.cosine = Mock(return_value=np.full(len(DOCS), np.nan))
        with self.assertRaises(ValueError):
            engine.search("needle guide", "hybrid", strict=True)
        engine.cosine.return_value = np.ones(len(DOCS))
        engine.cross = Mock()
        for scores in ([1.0], [np.nan] * 10):
            engine.cross.predict.return_value = scores
            with self.assertRaises(ValueError):
                engine.search("needle guide", "rerank", strict=True)
            with self.assertLogs(level="ERROR"):
                hits, notice = engine.search("needle guide", "rerank")
            self.assertIn("Hybrid", notice)
            self.assertTrue(hits)
            self.assertTrue(all("logit" not in hit.metadata["scores"] for hit in hits))

    def test_splits(self):
        labels = load_labels("expanded")
        frozen = load_labels("frozen")
        dev = load_labels("dev")
        self.assertEqual(len(frozen), 20)
        self.assertEqual(labels[:20], frozen)
        self.assertGreaterEqual(len(labels), 60)
        self.assertEqual(len({r["query"] for r in labels + dev}), len(labels + dev))
        ids = {d.metadata["id"] for d in DOCS}
        for row in labels[20:] + dev:
            self.assertTrue(row["provisional"])
            self.assertTrue(set(row["gold"]) <= ids)
            self.assertEqual(bool(row["gold"]), row["group"] != "absent")

    def test_bm25(self):
        engine = Search(DOCS)
        index = engine.bm25
        hit = engine.search("needle guide corrosion", "bm25")[0][0]
        self.assertEqual(hit.metadata["id"], "Z-0037-2025")
        self.assertEqual(hit.metadata["scores"]["bm25_rank"], 1)
        self.assertIs(index, engine.bm25)
        self.assertIn("ct-03", tokenize("CT-03 120V"))
        self.assertIn("120v", tokenize("CT-03 120V"))

    def test_fusion(self):
        a, b = ("event", "1"), ("recall", "1")
        result = fuse([[b, b, a], [a, b]])
        self.assertEqual(list(result), [a, b])
        self.assertAlmostEqual(result[a], 1 / 61 + 1 / 62)
        self.assertEqual(fuse([[a, a]], 1)[a], 0.5)

    def test_lookup_and_empty(self):
        for method in METHODS:
            retriever = EvidenceRetriever(method=method, kind="event")
            self.assertEqual(
                retriever.invoke("18426408")[0].metadata["id"], "MDR-18426408"
            )
            self.assertFalse(retriever.invoke("Z-0037-2025"))
            self.assertFalse(retriever.invoke("   "))
            self.assertFalse(retriever.invoke("MDR-999999999"))

    def test_filtered_candidates(self):
        engine = Search(DOCS, Settings(depth=1))
        engine.cosine = Mock(return_value=np.linspace(1, 0.7, len(DOCS)))
        scope = EvidenceRetriever(
            kind="recall", after="2024-08-05", before="2024-08-05"
        )
        hits, _ = engine.search("needle guide", "hybrid", scope.includes)
        self.assertEqual(hits[0].metadata["scores"]["cosine_rank"], 1)
        self.assertTrue(all(scope.includes(d.metadata) for d in hits))

    def test_rerank_and_threshold(self):
        engine = Search(DOCS)
        engine.cosine = Mock(return_value=np.linspace(0.99, 0.7, len(DOCS)))
        engine.cross = Mock()
        engine.cross.predict.return_value = list(range(10))
        hits, _ = engine.search("unseen", "rerank")
        self.assertEqual(len(engine.cross.predict.call_args.args[0]), 10)
        self.assertEqual([d.metadata["scores"]["logit"] for d in hits], [9, 8, 7, 6, 5])
        engine.cross.predict.return_value = [-2] * 10
        self.assertFalse(engine.search("unseen", "rerank")[0])
        engine.cosine.return_value = np.full(len(DOCS), 0.51)
        self.assertFalse(engine.search("unseen", "hybrid")[0])

    def test_model_failures(self):
        engine = Search(DOCS)
        engine.cosine = Mock(side_effect=OSError)
        with self.assertLogs(level="ERROR"):
            hits, notice = engine.search("needle guide", "rerank")
        self.assertTrue(hits)
        self.assertIn("BM25", notice)
        engine.cosine = Mock(return_value=np.zeros(len(DOCS)))
        engine.cross = Mock()
        engine.cross.predict.side_effect = RuntimeError
        with self.assertLogs(level="ERROR"):
            hits, notice = engine.search("needle guide", "rerank")
        self.assertIn("Hybrid", notice)
        self.assertTrue(hits)
        with self.assertRaises(RuntimeError):
            engine.search("needle guide", "rerank", strict=True)

    def test_unsupported(self):
        with patch("workflow.SEARCH.cosine", return_value=np.full(len(DOCS), 0.48)):
            result = retrieve(
                {"query": "hospital CT-03 service invoice", "method": "hybrid"}
            )
            self.assertFalse(result["hits"])
            self.assertNotIn("draft", result)


@unittest.skipUnless(os.getenv("MEDOPS_INTEGRATION"), "requires both pinned snapshots")
class RealModels(unittest.TestCase):
    def test_frozen_hybrid(self):
        engine = Search(DOCS)
        for method, minimum in [("hybrid", 3), ("rerank", 4)]:
            with self.subTest(method=method):
                metrics = evaluate(engine, method, load_labels("frozen"))["summary"]
                self.assertEqual(metrics["exact"]["hit1"], 1)
                self.assertEqual(metrics["absent"]["fpr"], 0)
                self.assertGreaterEqual(metrics["semantic"]["hit1"], minimum / 8)
                self.assertGreaterEqual(metrics["semantic"]["hit5"], 4 / 8)

    def test_local_inference(self):
        engine = Search(DOCS)
        hits, notice = engine.search("needle guide corrosion", "rerank", strict=True)
        self.assertFalse(notice)
        self.assertEqual(hits[0].metadata["id"], "Z-0037-2025")
        self.assertIn("logit", hits[0].metadata["scores"])
        self.assertIs(engine.cross, engine.cross)
        for method in METHODS:
            self.assertFalse(
                engine.search("hospital CT-03 service invoice", method, strict=True)[0]
            )
