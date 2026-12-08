"""
Downloads model weights that are too large for the GitHub repo, during the Render build.

Set the environment variable UFORMER_WEIGHTS_URL on Render to a direct download link of best.pth,
for example a GitHub Release asset:
  https://github.com/<user>/<repo>/releases/download/v1/best.pth

Skipped if the file is already present (e.g. it was pushed with Git LFS).
"""

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILES = {
    # env var with the URL        -> where the file goes
    "UFORMER_WEIGHTS_URL": ROOT / "models" / "uformer" / "best.pth",
    "CUNET_WEIGHTS_URL": ROOT / "models" / "cunet" / "model.pkl",
    "STGAN_WEIGHTS_URL": ROOT / "models" / "stgan" / "generator_0350.pt",
}

MIN_REAL_SIZE = 1_000_000  # smaller than this = missing or only a Git LFS pointer


def download(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} from {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "render-build"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done % (20 << 20) < (1 << 20):
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
    if tmp.stat().st_size < MIN_REAL_SIZE:
        head = tmp.read_bytes()[:200]
        tmp.unlink()
        sys.exit(f"ERROR: {dest.name} download is only {len(head)} bytes; the link is not a direct "
                 f"file download (is the repo private, or is it a page instead of the file?)")
    tmp.replace(dest)
    print(f"  saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    for env, dest in FILES.items():
        if dest.exists() and dest.stat().st_size >= MIN_REAL_SIZE:
            print(f"{dest.relative_to(ROOT)} already present ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        url = os.environ.get(env, "").strip()
        if not url:
            print(f"WARNING: {dest.relative_to(ROOT)} is missing and {env} is not set")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        download(url, dest)


if __name__ == "__main__":
    main()
