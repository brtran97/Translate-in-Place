"""Fetch everything the pipeline needs that isn't in git.

- comic-text-detector code (GPL-3.0) -> third_party/comic-text-detector  (cloned, never vendored)
- comictextdetector.pt, big-lama.pt  -> checkpoints/                      (sha256-checked)
- anime-manga-big-lama.pt (community manga LaMa, Exp. 1 C2) -> checkpoints/community/  (sha256-checked)
- Comic Neue Bold (SIL OFL)          -> data/fonts/
- Noto Sans/Serif CJK JP Regular+Bold (SIL OFL, synthetic text rendering) -> data/fonts/  (sha256-checked)
- with --datasets: OpenMantra (CC BY-NC 4.0) -> data/openmantra
  (Manga109 needs its own academic license: download it yourself into data/manga109)

manga-ocr and NLLB download themselves into ~/.cache/huggingface on first use.

Usage:
    python scripts/download_models.py [--datasets]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import urllib.request
from pathlib import Path

CTD_REPO = "https://github.com/dmMaze/comic-text-detector.git"
OPENMANTRA_REPO = "https://github.com/mantra-inc/open-mantra-dataset.git"
FILES = [
    # (url, destination, sha256 or None)
    ("https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt",
     "checkpoints/comictextdetector.pt", "1f90fa60aeeb1eb82e2ac1167a66bf139a8a61b8780acd351ead55268540cccb"),
    ("https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
     "checkpoints/big-lama.pt", "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"),
    # dreMaz's manga/anime fine-tune of big-lama (MIT), TorchScript re-host by Sanster
    ("https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/anime-manga-big-lama.pt",
     "checkpoints/community/sanster_anime-manga-big-lama.pt",
     "479d3afdcb7ed2fd944ed4ebcc39ca45b33491f0f2e43eb1000bd623cfb41823"),
    ("https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-Bold.ttf",
     "data/fonts/ComicNeue-Bold.ttf", None),
    # Japanese fonts for the synthetic text-removal generator (src/data/synth/), tagged releases
    *[(f"https://github.com/notofonts/noto-cjk/raw/{tag}/{face}/OTF/Japanese/{name}",
       f"data/fonts/{name}", sha) for tag, face, name, sha in [
        ("Sans2.004", "Sans", "NotoSansCJKjp-Regular.otf",
         "68a3fc98800b2a27b371f2fb79991daf3633bd89309d4ffaa6946fd587f375b5"),
        ("Sans2.004", "Sans", "NotoSansCJKjp-Bold.otf",
         "e53dcb0dcb2922e45d01aae1ebd2f382bb81d4229b18b6b883bd170678af1f76"),
        ("Serif2.003", "Serif", "NotoSerifCJKjp-Regular.otf",
         "d9854c7a8ef170b5a7932558856fd64eb8de0b007cd823fed6f9f514ad2803d3"),
        ("Serif2.003", "Serif", "NotoSerifCJKjp-Bold.otf",
         "861a2b2c0e24b23745c262be8c3fdef63f12628f0492fb120ee51aa55c503af8"),
    ]],
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected: str | None) -> None:
    if dest.exists() and (expected is None or sha256(dest) == expected):
        print(f"ok       {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {dest}  <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if expected is not None and (got := sha256(tmp)) != expected:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {dest}: expected {expected}, got {got}")
    tmp.rename(dest)


def clone(repo: str, dest: Path) -> None:
    if dest.exists():
        print(f"ok       {dest}")
        return
    print(f"clone    {dest}  <- {repo}")
    subprocess.run(["git", "clone", "--depth", "1", repo, str(dest)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", action="store_true", help="also clone OpenMantra into data/openmantra")
    args = ap.parse_args()
    clone(CTD_REPO, Path("third_party/comic-text-detector"))
    for url, dest, expected in FILES:
        fetch(url, Path(dest), expected)
    if args.datasets:
        clone(OPENMANTRA_REPO, Path("data/openmantra"))


if __name__ == "__main__":
    main()
