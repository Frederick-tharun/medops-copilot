"""Rebuild the year-bounded public fixture. Raw FDA responses stay in memory."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

BASE = "https://api.fda.gov/device/"
DATA = Path(__file__).parent / "data"
CONFIG = {
    "recall": ("product_code", "event_date_initiated", "event_date_initiated"),
    "event": ("device.device_report_product_code", "date_received", "date_received"),
}
MAX_PAGES = 10
PAGE_SIZE = 100


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def normalize(kind, row, topics):
    if kind == "recall":
        key = row["product_res_number"]
        if row["product_code"] != "JAK":
            raise ValueError("Unexpected recall code")
        return dict(id=key, kind=kind, date=row["event_date_initiated"], maker=row["recalling_firm"],
                    title=topics.get(key, "CT product recall"), detail=row.get("root_cause_description", ""),
                    category=row.get("recall_status", ""), url="https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfres/res.cfm?id="+row["cfres_id"],
                    api=BASE+"recall.json?"+urlencode({"search":"cfres_id:"+row["cfres_id"]}))
    devices = [d for d in row["device"] if d.get("device_report_product_code") == "JAK"]
    if not devices:
        raise ValueError("Missing matching device")
    key = row["mdr_report_key"]
    brands = sorted({d["brand_name"] for d in devices if d.get("brand_name")})
    makers = sorted({d["manufacturer_d_name"] for d in devices if d.get("manufacturer_d_name")})
    date = datetime.strptime(row["date_received"], "%Y%m%d").date().isoformat()
    return dict(id="MDR-"+key, kind=kind, date=date, maker=" / ".join(makers), title=" / ".join(brands) or "CT device report",
                detail=" · ".join(row.get("product_problems") or []), category=row["event_type"],
                url="https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfmaude/detail.cfm?mdrfoi__id="+key,
                api=BASE+"event.json?"+urlencode({"search":"mdr_report_key:"+key}))


def snapshot(topics, inspect=False):
    records, coverage = {}, {}
    for kind, (code, date, sort) in CONFIG.items():
        query = f"{code}:JAK AND {date}:[20240101 TO 20241231]"
        raw, urls = 0, []
        for page in range(MAX_PAGES):
            url = BASE+kind+".json?"+urlencode(dict(search=query, sort=sort+":asc", skip=page*PAGE_SIZE, limit=PAGE_SIZE))
            payload = fetch(url)
            total = payload["meta"]["results"]["total"]
            urls.append(url)
            batch = payload["results"]
            for row in batch:
                record = normalize(kind, row, topics)
                if inspect and kind == "recall":
                    print(record["id"], row["reason_for_recall"][:500])
                records[record["id"]] = record
            raw += len(batch)
            if raw >= total:
                break
            if not batch:
                raise ValueError("Incomplete FDA page")
        unique = sum(r["kind"] == kind for r in records.values())
        if raw != total or unique != raw:
            raise ValueError(f"Incomplete or duplicated snapshot: {kind} {raw=} {unique=} {total=}")
        coverage[kind] = dict(api_total=total, raw=raw, unique=unique, query=query, urls=urls)
    rows = sorted(records.values(), key=lambda r:r["id"])
    return dict(fetched_utc=datetime.now(timezone.utc).isoformat(), coverage=coverage, records=rows,
                records_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("snapshot.new.json"))
    parser.add_argument("--inspect-recall-reasons", action="store_true")
    args = parser.parse_args()
    topics = json.loads((DATA/"topics.json").read_text())
    result = snapshot(topics, args.inspect_recall_reasons)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as target:
        json.dump(result, target, indent=2)
    os.replace(target.name,args.output)
    for kind, info in result["coverage"].items():
        print(kind, info["raw"], info["unique"], info["api_total"])
