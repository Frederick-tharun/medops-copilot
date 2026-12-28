#!/usr/bin/env bash
# Exercise the running server without opening a host port or touching user notes.
set -euo pipefail
image=${1:?Usage: docker_smoke.sh IMAGE [rerank]}
options=(--network none --read-only)
if [[ ${2:-} == rerank ]]; then
    options+=(-v "$PWD/.model:/models/static:ro" -v "$PWD/.reranker:/models/cross:ro"
             -e MEDOPS_MODEL_DIR=/models/static -e MEDOPS_RERANK_DIR=/models/cross)
fi
id=$(docker run -d --tmpfs /tmp --tmpfs /records:uid=10001 \
    "${options[@]}" "$image")
cleanup() {
    if [[ $? != 0 ]]; then docker logs "$id"; fi
    docker rm -f "$id" >/dev/null
}
trap cleanup EXIT
for i in {1..30}; do
    status=$(docker inspect -f '{{.State.Health.Status}}' "$id")
    if [[ $status == healthy ]]; then break; fi
    sleep 1
done
[[ $status == healthy ]]
docker exec -i "$id" python - <<'PY'
import os
import re
import sqlite3
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, build_opener

assert os.getuid() != 0
assert not Path("/app/.model").exists() and not Path("/app/.reranker").exists()
url = "http://127.0.0.1:5050"
client = build_opener(HTTPCookieProcessor(CookieJar()))
with client.open(url, timeout=5) as response:
    csrf = re.search('name="csrf" value="([^"]+)"', response.read().decode())[1]


def post(choice, **fields):
    body = urlencode(dict(choice=choice, csrf=csrf, **fields)).encode()
    with client.open(url + "/review", body, timeout=60) as response:
        return response.read().decode()


ml = "MEDOPS_RERANK_DIR" in os.environ
html = post("search", method="rerank" if ml else "bm25", query="needle guide corrosion")
assert ("Cross-encoder relevance (logit)" if ml else "BM25 ") in html
assert 'role="status"' not in html and "Review Z-0037-2025" in html
run = re.search('name="run" value="([^"]+)"', html)[1]
assert "Awaiting review" in post("select", run=run, selected="Z-0037-2025")
db = Path(os.environ["MEDOPS_DB"])
assert not db.exists()
assert "Saved" in post("approve", run=run)
with sqlite3.connect(db) as con:
    notes = con.execute("SELECT draft FROM notes").fetchall()
    assert len(notes) == 1 and "Z-0037-2025" in notes[0][0]
print("Passed offline search, evidence selection, approval and SQLite checks.")
PY
