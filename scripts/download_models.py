"""Fetch everything the pipeline needs that isn't in git.

- comic-text-detector code (GPL-3.0) pinned at CTD_SHA -> third_party/comic-text-detector  (cloned, never vendored)
- comictextdetector.pt, big-lama.pt  -> checkpoints/                      (sha256-checked)
- anime-manga-big-lama.pt (community manga LaMa, Exp. 1 C2) -> checkpoints/community/  (sha256-checked)
- Comic Neue Bold (SIL OFL)          -> data/fonts/                       (sha256-checked)
- Noto Sans/Serif CJK JP Regular+Bold (SIL OFL, synthetic text rendering) -> data/fonts/  (sha256-checked)
- with --datasets: OpenMantra (CC BY-NC 4.0) -> data/openmantra
  (Manga109 needs its own academic license: download it yourself into data/manga109)
- with --train (Exp. 1 stage 2 fine-tuning only, ~630 MB):
  - advimman/lama code (Apache-2.0) pinned at LAMA_SHA -> third_party/lama  (cloned, never vendored)
  - big-lama-with-discr best.ckpt + config.yaml (generator, discriminator, ResNetPL weights)
    -> checkpoints/big-lama-with-discr/  (sha256-checked; best.ckpt also CRC32-checked against the
    official LaMa_models.zip entry, which proves the HF mirror is byte-identical to the release)
  - ADE20k ResNet50 encoder for the perceptual loss -> checkpoints/lama_pl/ade20k/...  (sha256-checked;
    the path shape is what upstream's ModelBuilder.get_encoder builds from weights_path)

- with --finetuned: our fine-tuned LaMa models C3 and C4 (Exp. 1) from the Hugging Face Hub (HF_REPO)
  -> checkpoints/stage2/train_c{3,4}/export/  (sha256-checked against configs/inpainting/c{3,4}.yaml);
  --finetuned all adds the 4,000-step exports (export_step004000/, configs c{3,4}_step4000.yaml).
  The Hub repo is gated (academic use, trained on Manga109-derived crops): accept its terms on the model page
  once, and log in with `hf auth login`.

manga-ocr and NLLB download themselves into ~/.cache/huggingface on first use.

Usage:
    python scripts/download_models.py [--datasets] [--train] [--finetuned [final|all]]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import urllib.request
import zlib
from pathlib import Path

CTD_REPO = "https://github.com/dmMaze/comic-text-detector.git"
CTD_SHA = "440b978563c71b758e31aaa315d100faba1efa2f"   # upstream HEAD since 2023-08-13
OPENMANTRA_REPO = "https://github.com/mantra-inc/open-mantra-dataset.git"
LAMA_REPO = "https://github.com/advimman/lama.git"
LAMA_SHA = "786f5936b27fb3dacd2b1ad799e4de968ea697e7"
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
    ("https://github.com/google/fonts/raw/23bf052eb5d01205102d72cba29580df2a38c422/ofl/comicneue/ComicNeue-Bold.ttf",
     "data/fonts/ComicNeue-Bold.ttf", "3e7e5fccfd7e0788f317b43312151c1bd5cf058c9697a8d83eac3939050bd61e"),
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


_HF_LAMA = "https://huggingface.co/camenduru/big-lama/resolve/main/big-lama-with-discr"
TRAIN_FILES = [
    # (url, destination, sha256, crc32 or None)
    (f"{_HF_LAMA}/models/best.ckpt", "checkpoints/big-lama-with-discr/models/best.ckpt",
     "0806dc98a99c09561f5e45542ded1126a7ea9eeb91858a468d92c63a0054a550", 0x9F5770EF),
    (f"{_HF_LAMA}/config.yaml", "checkpoints/big-lama-with-discr/config.yaml",
     "bf5600ac09451abb30dce39d60d121c22391a819be7b15cc9ea2f1802c7d1b4b", None),
    ("http://sceneparsing.csail.mit.edu/model/pytorch/ade20k-resnet50dilated-ppm_deepsup/encoder_epoch_20.pth",
     "checkpoints/lama_pl/ade20k/ade20k-resnet50dilated-ppm_deepsup/encoder_epoch_20.pth",
     "d7dcb0234a2c1fd23d490d48c2c2fc5c39dc2b0ce39085b2f6f7e867fdd5d304", None),
]


HF_REPO = "brtran97/translate-in-place-lama"   # gated model repo with our C3/C4 exports
# (path in the Hub repo, local destination, config holding the SHA-256 pin); the sidecar JSON sits next to each .pt
FINETUNED = {
    "final": [(f"{c}/train_{c}.pt", f"checkpoints/stage2/train_{c}/export/train_{c}.pt",
               f"configs/inpainting/{c}.yaml") for c in ("c3", "c4")],
    "step4000": [(f"{c}/step004000/train_{c}.pt", f"checkpoints/stage2/train_{c}/export_step004000/train_{c}.pt",
                  f"configs/inpainting/{c}_step4000.yaml") for c in ("c3", "c4")],
}
REPO_ROOT = Path(__file__).resolve().parents[1]


def config_pin(config: str) -> str:
    """The SHA-256 pin of an Exp. 1 condition config (one source for the eval, the pipeline and this script)."""
    import yaml
    return str(yaml.safe_load((REPO_ROOT / config).read_text(encoding="utf-8"))["inpainter"]["sha256"]).lower()


def hub_file(repo_id: str, filename: str) -> Path:
    """One file of the (gated) Hub repo, via the HF cache. A gated or missing repo stops with what to do."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(repo_id, filename))
    except (GatedRepoError, RepositoryNotFoundError) as exc:  # gated repos answer 401/403 or "not found"
        raise SystemExit(
            f"cannot download {filename} from {repo_id}: the repo is gated. Accept its terms once at "
            f"https://huggingface.co/{repo_id}, then log in with `hf auth login` and re-run.\n({exc})") from exc


def _copy_in(src: Path, dest: Path) -> None:
    """Copy through a .part file; replace() also overwrites a stale dest on Windows."""
    import shutil
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def fetch_hub(repo_id: str, filename: str, dest: Path, expected: str) -> None:
    """Download one file of the Hub repo into the HF cache, check its SHA-256, copy it to dest."""
    if dest.exists() and _check(dest, expected, None) is None:
        print(f"ok       {dest}")
        return
    print(f"download {dest}  <- hf://{repo_id}/{filename}")
    cached = hub_file(repo_id, filename)
    if (err := _check(cached, expected, None)) is not None:
        raise SystemExit(f"checksum mismatch for hf://{repo_id}/{filename}: {err}")
    _copy_in(cached, dest)


def sidecar_names(path: Path, pin: str) -> bool:
    """True if the export sidecar JSON at path exists and names this SHA-256."""
    import json
    if not path.exists():
        return False
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("sha256", "")).lower() == pin
    except (ValueError, AttributeError):  # truncated/corrupt JSON (JSONDecodeError, UnicodeDecodeError) or not a dict
        return False


def fetch_finetuned(which: str, repo_id: str = HF_REPO) -> None:
    """C3/C4 exports (+ sidecar JSONs) from the Hub, each checked against its condition config's pin.
    Files already present and matching need no network (nor a Hub login)."""
    groups = ["final"] + (["step4000"] if which == "all" else [])
    for filename, dest, config in (f for g in groups for f in FINETUNED[g]):
        pin = config_pin(config)
        fetch_hub(repo_id, filename, Path(dest), pin)
        side_name, side_dest = filename[:-3] + ".json", Path(dest[:-3] + ".json")
        if sidecar_names(side_dest, pin):
            print(f"ok       {side_dest}")
            continue
        side = hub_file(repo_id, side_name)
        if not sidecar_names(side, pin):
            raise SystemExit(f"hf://{repo_id}/{side_name} names another SHA-256 than {config}")
        _copy_in(side, side_dest)


def digests(path: Path) -> tuple[str, int]:
    """SHA-256 hex digest and CRC32 of a file, in one pass."""
    h, crc = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return h.hexdigest(), crc


def sha256(path: Path) -> str:
    return digests(path)[0]


def _check(path: Path, sha: str | None, crc: int | None) -> str | None:
    """None if the file matches its pins, else a description of the mismatch."""
    if sha is None and crc is None:
        return None
    got_sha, got_crc = digests(path)
    if sha is not None and got_sha != sha:
        return f"sha256 expected {sha}, got {got_sha}"
    if crc is not None and got_crc != crc:
        return f"crc32 expected {crc:08x}, got {got_crc:08x}"
    return None


def fetch(url: str, dest: Path, expected: str | None, crc32: int | None = None) -> None:
    if dest.exists() and _check(dest, expected, crc32) is None:
        print(f"ok       {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {dest}  <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if (err := _check(tmp, expected, crc32)) is not None:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {dest}: {err}")
    tmp.replace(dest)  # replace() also overwrites a stale dest on Windows


def clone(repo: str, dest: Path) -> None:
    if dest.exists():
        print(f"ok       {dest}")
        return
    print(f"clone    {dest}  <- {repo}")
    subprocess.run(["git", "clone", "--depth", "1", repo, str(dest)], check=True)


def clone_pinned(repo: str, dest: Path, sha: str) -> None:
    """Shallow-fetch exactly one commit; verify HEAD and a clean tree even when the folder already exists.

    A fresh clone goes to `<dest>.part` and is renamed only after the checkout, so an interrupted fetch never
    leaves a half-made `dest`. An existing `dest` must be its own repository (`dest/.git`): otherwise git would
    walk up and report the parent repository's HEAD."""
    import shutil

    def git(where: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(where), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    if not dest.exists():
        print(f"clone    {dest}  <- {repo} @ {sha[:8]}")
        part = dest.with_name(dest.name + ".part")
        shutil.rmtree(part, ignore_errors=True)  # left over from an interrupted run
        part.mkdir(parents=True)
        try:
            git(part, "init", "-q")
            git(part, "remote", "add", "origin", repo)
            git(part, "fetch", "-q", "--depth", "1", "origin", sha)
            git(part, "checkout", "-q", "FETCH_HEAD")
        except BaseException:
            shutil.rmtree(part, ignore_errors=True)
            raise
        part.rename(dest)
    if not (dest / ".git").exists():
        raise SystemExit(f"{dest} exists but is not a git checkout: remove the folder and re-run")
    try:
        head = git(dest, "rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        raise SystemExit(f"{dest} has no commit checked out: remove the folder and re-run")
    if head != sha:
        raise SystemExit(f"{dest} is at {head}, expected {sha}: remove the folder and re-run")
    if git(dest, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{dest} has local changes to tracked files: remove the folder and re-run")
    print(f"ok       {dest} @ {sha[:8]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", action="store_true", help="also clone OpenMantra into data/openmantra")
    ap.add_argument("--train", action="store_true",
                    help="also fetch the LaMa training code and weights for Exp. 1 stage 2 (~630 MB)")
    ap.add_argument("--finetuned", nargs="?", const="final", choices=["final", "all"],
                    help=f"also fetch our fine-tuned LaMa models C3/C4 from hf://{HF_REPO} (gated; ~400 MB, "
                         "'all' adds the 4,000-step exports)")
    args = ap.parse_args()
    clone_pinned(CTD_REPO, Path("third_party/comic-text-detector"), CTD_SHA)
    for url, dest, expected in FILES:
        fetch(url, Path(dest), expected)
    if args.datasets:
        clone(OPENMANTRA_REPO, Path("data/openmantra"))
    if args.train:
        clone_pinned(LAMA_REPO, Path("third_party/lama"), LAMA_SHA)
        for url, dest, expected, crc in TRAIN_FILES:
            fetch(url, Path(dest), expected, crc)
    if args.finetuned:
        fetch_finetuned(args.finetuned)


if __name__ == "__main__":
    main()
