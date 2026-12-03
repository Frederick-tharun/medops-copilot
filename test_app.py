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
        return self.client.post("/review", data={"csrf": self.csrf, "choice": choice, **fields},
                                follow_redirects=True)

    def pending(self):
        html = self.submit("draft", event="E02").text
        self.assertIn("Awaiting review", html)
        self.assertIn("[D1]", html)
        self.assertIn("[E02]", html)
        self.assertFalse(self.db.exists())
        return re.search('name="run" value="([^"]+)"', html)[1]

    def test_approval_and_replay(self):
        run = self.pending()
        self.assertIn("Saved", self.submit("approve", run=run).text)
        self.assertEqual(self.submit("approve", run=run).status_code, 409)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM requests").fetchone(), (1,))

    def test_reject(self):
        run = self.pending()
        self.assertIn("Rejected", self.submit("reject", run=run).text)
        self.assertEqual(self.submit("approve", run=run).status_code, 409)
        self.assertFalse(self.db.exists())

    def test_missing(self):
        self.assertIn("Missing evidence", self.submit("draft", event="E03").text)
        self.assertFalse(self.db.exists())

    def test_bad_input(self):
        self.assertEqual(self.submit("draft", event="unknown").status_code, 400)
        self.assertEqual(self.client.post("/review").status_code, 403)
        self.assertEqual(self.submit("approve", run="no-such-run").status_code, 400)

    def test_stale_tab(self):
        stale = self.pending()
        self.submit("draft", event="E01")
        self.assertEqual(self.submit("approve", run=stale).status_code, 400)
        self.assertFalse(self.db.exists())
