"""Run with Playwright installed and a Chromium executable in CHROME_BIN."""

import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

url = "http://127.0.0.1:5063"
with tempfile.TemporaryDirectory() as folder:
    db = Path(folder) / "notes.sqlite"
    server = subprocess.Popen(
        [".venv/bin/python", "app.py"],
        env={**os.environ, "MEDOPS_PORT": "5063", "MEDOPS_DB": str(db)},
    )
    try:
        for _ in range(100):
            try:
                urlopen(url, timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.environ.get("CHROME_BIN"),
                args=["--disable-gpu", "--no-sandbox"],
            )
            page = browser.new_page()
            page.goto(url)

            def search(query, source=""):
                page.get_by_label("Search public evidence").fill(query)
                page.get_by_label("Source", exact=True).select_option(source)
                page.get_by_role("button", name="Search records").click()

            search("Z-0037-2025", "event")
            page.get_by_role("heading", name="No matching evidence").wait_for()
            for key, decision, status in [
                ("MDR-18426408", "Reject draft", "Rejected"),
                ("Z-0037-2025", "Approve and save", "Saved"),
            ]:
                search(key)
                assert (
                    page.get_by_role("link", name="FDA record")
                    .get_attribute("href")
                    .startswith("https://www.accessdata.fda.gov/")
                )
                page.get_by_role("button", name="Review " + key).click()
                assert not db.exists()
                page.get_by_role("button", name=decision).click()
                page.get_by_role("heading", name=status).wait_for()
            if os.environ.get("MEDOPS_MODEL_DIR"):
                page.get_by_label("Search method").select_option("semantic")
                search("rust on needle guide")
                page.get_by_role("button", name="Review Z-0037-2025").wait_for()
                for method, score in [
                    ("hybrid", "RRF "),
                    ("rerank", "Cross-encoder relevance (logit)"),
                ]:
                    if method == "rerank" and not os.environ.get("MEDOPS_RERANK_DIR"):
                        continue
                    page.get_by_label("Search method").select_option(method)
                    search("needle guide corrosion")
                    article = page.locator("article").filter(has_text="Z-0037-2025")
                    article.locator("summary").click()
                    assert score in article.inner_text()
                    search("hospital CT-03 service invoice")
                    page.get_by_role("heading", name="No matching evidence").wait_for()
            with sqlite3.connect(db) as con:
                rows = con.execute("select draft from notes").fetchall()
                assert len(rows) == 1 and "Z-0037-2025" in rows[0][0]
            print(
                "PASS: filter abstention, source link, rejection, approval, SQLite verification"
            )
            browser.close()
    finally:
        server.terminate()
        server.wait()
