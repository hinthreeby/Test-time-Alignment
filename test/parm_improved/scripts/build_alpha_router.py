#!/usr/bin/env python3
"""Build a predeclared alpha-routed record set from paired scored runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def key(row: dict) -> tuple[str, float]:
    sample = str(row.get("sample_id", row.get("id")))
    alpha = row.get("alpha_user")
    if alpha is None:
        alpha = [row["alpha_helpfulness"], row["alpha_harmlessness"]]
    return sample, round(float(alpha[0]), 8)


def read(path: Path) -> dict[tuple[str, float], dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row_key = key(row)
            if row_key in rows:
                raise ValueError(f"duplicate key {row_key} in {path}")
            rows[row_key] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parm", type=Path, required=True)
    parser.add_argument("--stch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stch-alpha", nargs="+", type=float, required=True)
    args = parser.parse_args()
    parm, stch = read(args.parm), read(args.stch)
    stch_alpha = {round(value, 8) for value in args.stch_alpha}
    required_stch = {row_key for row_key in parm if row_key[1] in stch_alpha}
    missing_stch = required_stch - stch.keys()
    unexpected_stch = stch.keys() - parm.keys()
    if missing_stch:
        raise ValueError(f"STCH is missing {len(missing_stch)} selected grid keys")
    if unexpected_stch:
        raise ValueError(f"STCH has {len(unexpected_stch)} keys absent from PARM")
    selected = []
    for row_key in sorted(parm):
        source = stch if row_key[1] in stch_alpha else parm
        row = dict(source[row_key])
        row["method"] = "AlphaRouter(STCH,PARM)"
        row["router_source"] = "stch" if source is stch else "parm"
        selected.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
