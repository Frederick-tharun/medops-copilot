import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app import create_app


class DeskTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "desk.sqlite"
        self.client = create_app(self.db).test_client()
        html = self.client.get("/").text
        self.csrf = re.search('name="csrf" value="([^"]+)"', html)[1]

    def submit(self, choice, **fields):
        return self.client.post(
            "/review",
            data={"csrf": self.csrf, "choice": choice, **fields},
            follow_redirects=True,
        )

    def pending(self):
        html = self.submit("search", query="Z-0037-2025").text
        run = re.search('name="run" value="([^"]+)"', html)[1]
        self.assertIn("FDA record", html)
        html = self.submit("select", run=run, selected="Z-0037-2025").text
        self.assertIn("Awaiting review", html)
        self.assertIn("Corrosion", html)
        self.assertFalse(self.db.exists())
        return run

    def test_approval_and_replay(self):
        run = self.pending()
        self.assertIn("Saved", self.submit("approve", run=run).text)
        self.assertEqual(self.submit("approve", run=run).status_code, 409)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM notes").fetchone(), (1,))

    def test_reject(self):
        run = self.pending()
        self.assertIn("Rejected", self.submit("reject", run=run).text)
        self.assertEqual(self.submit("approve", run=run).status_code, 409)
        self.assertFalse(self.db.exists())

    def test_missing(self):
        self.assertIn(
            "No matching evidence", self.submit("search", query="Z-9999-2099").text
        )
        self.assertFalse(self.db.exists())

    def test_health(self):
        response = create_app(self.db).test_client().get("/healthz")
        self.assertEqual(response.json, {"status": "ok"})
        self.assertNotIn("Set-Cookie", response.headers)
        self.assertFalse(self.db.exists())

    def test_date_boundaries(self):
        query = "Z-0037-2025"
        result = self.submit(
            "search", query=query, after="20240805", before="2024-08-05"
        )
        self.assertIn("Review " + query, result.text)
        for after in ("2024-08-06", "2024-13-01"):
            result = self.submit("search", query=query, after=after, before="20240805")
            self.assertEqual(result.status_code, 400)

    def test_bad_input(self):
        self.assertEqual(self.submit("draft", event="unknown").status_code, 400)
        self.assertEqual(self.client.post("/review").status_code, 403)
        self.assertEqual(self.submit("approve", run="no-such-run").status_code, 400)

    def test_stale_tab(self):
        stale = self.pending()
        self.submit("search", query="image rotation")
        self.assertEqual(self.submit("approve", run=stale).status_code, 400)
        self.assertFalse(self.db.exists())

    def test_filters_bind_selection(self):
        self.assertIn(
            "No matching evidence",
            self.submit("search", query="Z-0037-2025", kind="event").text,
        )
        self.assertIn(
            "No matching evidence",
            self.submit("search", query="Z-0037-2025", before="2024-01-01").text,
        )
        html = self.submit("search", query="MDR-18426408").text
        run = re.search('name="run" value="([^"]+)"', html)[1]
        self.assertEqual(
            self.submit("select", run=run, selected="Z-0037-2025").status_code, 400
        )

    def test_snapshot_integrity(self):
        import hashlib
        import json

        from workflow import ROWS, SNAPSHOT

        self.assertEqual(
            hashlib.sha256(json.dumps(ROWS, sort_keys=True).encode()).hexdigest(),
            SNAPSHOT["records_sha256"],
        )
        for source, c in SNAPSHOT["coverage"].items():
            self.assertEqual(c["raw"], c["api_total"])
            self.assertEqual(
                c["unique"], len({r["id"] for r in ROWS if r["kind"] == source})
            )

    def test_details_refresh_and_abstention(self):
        html = self.submit("search", query="needle guide corrosion", method="bm25").text
        self.assertIn("Technical details", html)
        self.assertIn("BM25 ", html)
        self.assertEqual(html, self.client.get("/").text)
        html = self.submit("search", query="garden hose fittings", method="bm25").text
        self.assertIn("No sufficiently relevant evidence found", html)
        self.assertNotIn('name="selected"', html)
        with self.client.session_transaction() as session:
            run = session["run"]
        self.assertEqual(
            self.submit("select", run=run, selected="Z-0037-2025").status_code, 409
        )
        self.assertFalse(self.db.exists())
