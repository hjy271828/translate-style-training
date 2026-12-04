import hashlib
import json
import re
from typing import Iterable, Iterator

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏﻿]")
_SPACES = re.compile(r"[ \t　]+")
_MANY_NL = re.compile(r"\n{3,}")
_HAN = re.compile(r"[一-鿿]")


def normalize(text: str) -> str:
    text = _CTRL.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def han_ratio(text: str) -> float:
    return len(_HAN.findall(text)) / max(len(text), 1)


def dup_line_ratio(text: str) -> float:
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 3:
        return 0.0
    return 1 - len(set(lines)) / len(lines)


def text_hash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", "", text).encode()).hexdigest()


def read_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
