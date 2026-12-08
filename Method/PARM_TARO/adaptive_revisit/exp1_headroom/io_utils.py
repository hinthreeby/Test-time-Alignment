from __future__ import annotations
import csv, hashlib, json, os, tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()
def atomic_text(path:Path,value:str)->None:
    path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix=f".{path.name}.",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as h:h.write(value);h.flush();os.fsync(h.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def atomic_json(path:Path,value:Any)->None:atomic_text(path,json.dumps(value,indent=2,sort_keys=True)+"\n")
def atomic_jsonl(path:Path,rows:Sequence[Mapping[str,Any]])->None:atomic_text(path,"".join(json.dumps(dict(r),sort_keys=True)+"\n" for r in rows))
def read_jsonl(path:Path)->list[dict[str,Any]]:
    if not path.is_file():return []
    with path.open(encoding="utf-8") as h:return [json.loads(x) for x in h if x.strip()]
def atomic_csv(path:Path,rows:Sequence[Mapping[str,Any]])->None:
    rows=list(rows)
    if not rows:raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix=f".{path.name}.",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="") as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);h.flush();os.fsync(h.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def read_csv(path:Path)->list[dict[str,str]]:
    with path.open(newline="",encoding="utf-8") as h:return list(csv.DictReader(h))
def response_key(prompt:str,response:str)->str:return hashlib.sha256((prompt+"\0"+response).encode()).hexdigest()

