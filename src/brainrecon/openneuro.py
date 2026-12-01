"""Download BIDS files from the public OpenNeuro S3 bucket (no account needed).

Only the standard library is used. Files that already exist with the right
size are skipped, so an interrupted download can simply be restarted.
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"


def list_keys(prefix: str) -> list[tuple[str, int]]:
    """Return (key, size) for every object under ``prefix``."""
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(query)}", timeout=60) as r:
            xml = r.read().decode()
        keys += [(k, int(s)) for k, s in
                 re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", xml, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def select(keys: list[tuple[str, int]], max_runs: int | None, events_only: bool):
    """Keep the functional files (bold + json + events), optionally capped."""
    func = [(k, s) for k, s in keys if "/func/" in k and not k.endswith("/")]
    runs = sorted({re.sub(r"_(bold\.nii\.gz|bold\.json|events\.tsv)$", "", k) for k, _ in func})
    if max_runs is not None:
        runs = runs[:max_runs]
    keep = set(runs)
    out = []
    for k, s in func:
        run = re.sub(r"_(bold\.nii\.gz|bold\.json|events\.tsv)$", "", k)
        if run in keep and not (events_only and k.endswith(".nii.gz")):
            out.append((k, s))
    return out


def download(dataset: str, subject: str, session_prefix: str, out: str | Path,
             max_runs: int | None = None, events_only: bool = False) -> list[Path]:
    prefix = f"{dataset}/sub-{subject}/{session_prefix}"
    files = select(list_keys(prefix), max_runs, events_only)
    total = sum(s for _, s in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB from {BUCKET}/{prefix}*")
    paths = []
    for key, size in files:
        dest = Path(out) / key
        paths.append(dest)
        if dest.exists() and dest.stat().st_size == size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(f"{BUCKET}/{urllib.parse.quote(key)}", tmp)
        tmp.replace(dest)
        print(f"  {key} ({size / 1e6:.1f} MB)")
    return paths
