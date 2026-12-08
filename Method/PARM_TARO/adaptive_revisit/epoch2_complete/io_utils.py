from __future__ import annotations
import csv, json, os
from pathlib import Path
from typing import Any

def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True);tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp");tmp.write_text(value);os.replace(tmp,path)

def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)+"\n"); os.replace(tmp,path)
def atomic_jsonl(path: Path, rows: list[dict[str,Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows));os.replace(tmp,path)
def read_jsonl(path: Path) -> list[dict[str,Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def atomic_csv(path: Path, rows: list[dict[str,Any]]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: atomic_json(path.with_suffix(path.suffix+".empty.json"),[]);return
    tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)
