"""Validate the recorded trial population and report per-factor outcomes."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from nodes.bimanual.evaluate import GRIDS, TASKS, judge

from .evaluate import OUT, report, scenes


def groups(rows):
    parts = defaultdict(lambda: defaultdict(list))
    for row in rows:
        s = row["scene"]
        offset = round(math.hypot(s["offsets"][0][0], s["offsets"][0][2]))
        factors = {
            "diameter_mm": s["diameter"],
            "offset_mm": offset,
            "angle_deg": s["angle"],
            "tilt_deg": s["tilt"],
            "diameter_offset": f"{s['diameter']} / {offset}",
        }
        if s["task"] == "thread":
            factors["pitch_mm"] = s["pitch"]
        for key, value in factors.items():
            parts[key][value].append(int(row["success"]))
    return {
        key: {
            str(value): {
                "passed": sum(flags),
                "total": len(flags),
                "rate": sum(flags) / len(flags),
            }
            for value, flags in sorted(sub.items())
        }
        for key, sub in parts.items()
    }


def audit(folder):
    raw = (folder / "val.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    summary = json.loads((folder / "val-summary.json").read_text())
    seed = summary["seed"]
    if report(rows, seed) != summary:
        raise ValueError("weights or summary changed")
    for a, b in zip(GRIDS["dev"], GRIDS["val"], strict=True):
        if set(a) & set(b):
            raise ValueError("development and validation overlap")
    seen = set()
    for row, s in zip(rows, scenes("val", len(rows) // 2, seed), strict=True):
        if row["scene"] != asdict(s):
            raise ValueError("wrong or missing trial")
        key = json.dumps(row["scene"], sort_keys=True)
        if key in seen:
            raise ValueError("duplicate trial")
        seen.add(key)
        if row["success"] != (not row["reason"]):
            raise ValueError("inconsistent result")
        if "depth" in row and judge(s, row) != row["reason"]:
            raise ValueError("inconsistent score")
        if row["success"] and (row["selected"] != s.task or "depth" not in row):
            raise ValueError("incorrect action or absent telemetry")
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "unique": len(seen)}
    for kind in TASKS:
        group = [r for r in rows if r["scene"]["task"] == kind]
        key = "pitch" if kind == "thread" else "diameter"
        errors = [
            abs(r[key + "_mm"] - r["scene"][key])
            for r in group
            if r["selected"] == kind
        ]
        result[kind] = {
            "groups": groups(group),
            "measured": len(errors),
            "max_" + key + "_error_mm": max(errors, default=None),
        }
    (folder / "groups.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(len(seen), "unique trials verified", result["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    audit(parser.parse_args().out)
