import os
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", "data"))


def read(split):
    """Returns sentences as lists of (word, tag)."""
    out, now = [], []
    for line in (DATA / f"ewt_{split}.conllu").read_text(encoding="utf-8").splitlines():
        if not line:
            if now:
                out.append(now)
            now = []
        elif line[0].isdigit():
            cols = line.split("\t")
            if cols[0].isdigit():  # skip lines such as "1-2 don't" that repeat the next two words
                now.append((cols[1], cols[3]))
    return out + ([now] if now else [])
