"""Compact measure_workflows --json files, or print their paired observations as Markdown."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

BASE = "6439e768733058a52e22dc31956e342161cf8e50"


def compact(file):
    row = json.loads(file.read_text("utf-8"))
    if row["base"] != BASE:
        raise ValueError(f"{file}: expected the second-pass base")
    series = row.pop("results")
    for revision, pairs in series.items():
        check = pairs[0]["check"]
        if not all(p["check"] == check for p in pairs):
            raise ValueError(f"{file}: unstable output")
        digest = check if isinstance(check, str) else hashlib.sha256(
            json.dumps(check, sort_keys=True).encode()).hexdigest()
        row.setdefault("checks", {})[revision] = digest
        row.setdefault("metrics", {})[revision] = {
            field: [item["metrics"][field] for item in pairs] for field in pairs[0]["metrics"]
        }
    return row


def display(label, row):
    data = row["metrics"]
    if "head" not in data:
        return
    print(f"\n### {label}\n")
    print("|Metric|Reference|Before Q1 / median / Q3|After Q1 / median / Q3|Change|Lower|Timing gate|")
    print("|---|---|---:|---:|---:|---:|---|")

    def interval(xs):
        a, b, c = statistics.quantiles(xs, n=4, method="inclusive")
        return f"{a:g} / {b:g} / {c:g}", a, b, c

    for key in ("base", "previous"):
        for field, a in data.get(key, {}).items():
            b = data["head"][field]
            if len(a) < 2:
                continue
            left, lo, old, _ = interval(a)
            right, _, new, hi = interval(b)
            wins = sum(yy < xx for xx, yy in zip(a, b, strict=True))
            change = f"{100 * (new / old - 1):+.2f}%" if old else "n/a"
            gate = ""
            if field.endswith("_ms") and field != "cpu_ms" and len(a) >= 7:
                passed = new <= old * .85 and old - new >= 50 and hi < lo and wins * 7 >= len(a) * 6
                if len(a) == 13:
                    passed = new <= old * .85 and old - new >= 50 and hi < lo and wins >= 11
                gate = "pass" if passed else "no"
            print(f"|{field}|{key}|{left}|{right}|{change}|{wins}/{len(a)}|{gate}|")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Raw files, default to the recorded series")
    parser.add_argument("--out", type=Path, help="Save a compact record of new measurements")
    args = parser.parse_args()
    if args.files:
        rows = {file.stem: compact(file) for file in args.files}
    else:
        archive = Path(__file__).resolve().parents[1] / "benchmarks" / "session-results.json"
        rows = json.loads(archive.read_text("utf-8"))
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            # One line per metric, retaining pair order and every sample.
            formatted = json.dumps(rows, indent=2, allow_nan=False)
            out.write(re.sub(r"\[[\s,0-9.eE+-]+\]", lambda m: json.dumps(json.loads(m[0])), formatted) + "\n")
    for label, row in rows.items():
        display(label, row)
