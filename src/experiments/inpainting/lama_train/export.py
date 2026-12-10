"""Export a LaMa generator to TorchScript with big-lama.pt's forward(img, mask), so LamaInpainter loads it unchanged.

The wrapper is upstream's `DefaultInpaintingTrainingModule.forward` as exported in big-lama.pt (read 2026-12-09):
`masked = img * (1 - mask)`, `cat([masked, mask])`, G, then `mask * G + (1 - mask) * img`. No binarization:
LamaInpainter binarizes (> 127) and pads to a multiple of 8 before calling it. The export is a CPU, eval, fp32
trace of a freshly built generator (no autocast or FFT-precision patch). After tracing it is checked against
the eager wrapper at the trace size, a non-square size and a page size, since a Python int in the trace could
freeze a shape.

A sidecar `<name>.json` records the source, step, git SHA, start-checkpoint SHA-256 and the .pt's own SHA-256,
ready to paste into configs/inpainting/c3.yaml / c4.yaml.

    python -m src.experiments.inpainting.lama_train.export --release --out checkpoints/stage2/release_export.pt
    python -m src.experiments.inpainting.lama_train.export --debug     # tiny random generator, CPU, seconds
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import torch
import torch.nn as nn

from src.experiments.inpainting.lama_train.upstream import (BIG_LAMA_GENERATOR, REPO, build_generator,
                                                            load_release, rel)
from src.pipeline.inpaint import build_inpainter, sha256_file

TRACE_SIZE = (512, 512)
# (H, W): the trace size, a non-square size and the padded OpenMantra page size
CHECK_SIZES = ((512, 512), (248, 320), (1176, 832))
DEBUG_GENERATOR = dict(BIG_LAMA_GENERATOR, ngf=8, n_blocks=1, n_downsampling=2)
DEBUG_CHECK_SIZES = ((64, 64), (40, 56), (96, 72))
CHECK_TOL = 1e-5


class InpaintWrapper(nn.Module):
    """big-lama.pt's forward(img, mask): img in [0, 1], mask in {0, 1}, both NCHW; outside pixels returned as is."""

    def __init__(self, generator: nn.Module):
        super().__init__()
        self.generator = generator

    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = img * (1 - mask)
        predicted = self.generator(torch.cat([masked, mask], dim=1))
        return mask * predicted + (1 - mask) * img


def _example(size: tuple[int, int], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h, w = size
    img = torch.rand(1, 3, h, w, generator=g)
    mask = torch.zeros(1, 1, h, w)
    mask[..., h // 4: h // 2, w // 3: (2 * w) // 3] = 1
    return img, mask


def trace_wrapper(state_dict: dict, generator_kwargs: dict, trace_size=TRACE_SIZE,
                  check_sizes=CHECK_SIZES) -> tuple[torch.jit.ScriptModule, dict]:
    """Traced wrapper around a fresh generator holding `state_dict`, plus the max |traced - eager| per check size."""
    gen = build_generator(generator_kwargs)
    gen.load_state_dict(state_dict, strict=True)
    wrapper = InpaintWrapper(gen).eval()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        traced = torch.jit.trace(wrapper, _example(trace_size), check_trace=False)
    diffs = {}
    with torch.no_grad():
        for size in check_sizes:
            img, mask = _example(size, seed=1)
            eager, out = wrapper(img, mask), traced(img, mask)
            diffs[f"{size[0]}x{size[1]}"] = {
                "max_abs_diff": (eager - out).abs().max().item(),
                "outside_hole_max_change": ((out - img).abs() * (1 - mask)).max().item(),
            }
    bad = {k: v for k, v in diffs.items() if v["max_abs_diff"] > CHECK_TOL or v["outside_hole_max_change"] != 0}
    if bad:
        raise RuntimeError(f"traced export differs from the eager wrapper: {bad}")
    return traced, diffs


def git_sha() -> str | None:
    """HEAD's SHA, with "-dirty" if tracked files have uncommitted changes (as run_eval records it)."""
    git = ["git", "-C", str(REPO)]
    try:
        sha = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], check=True,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def export_generator(state_dict: dict, out: str | Path, *, generator_kwargs: dict = BIG_LAMA_GENERATOR,
                     source: dict, trace_size=TRACE_SIZE, check_sizes=CHECK_SIZES) -> dict:
    """Write the TorchScript file and its sidecar JSON; return the sidecar.

    source: provenance, e.g. {"kind": "release"} or {"kind": "run", "run": ..., "step": ...,
    "start_checkpoint_sha256": ...}. The training loop's checkpoints call this."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    traced, diffs = trace_wrapper(state_dict, generator_kwargs, trace_size, check_sizes)
    tmp = out.with_suffix(out.suffix + ".part")
    torch.jit.save(traced, str(tmp))
    tmp.replace(out)
    sidecar = {
        "weights": rel(out),
        "sha256": sha256_file(out),
        "source": source,
        "git_sha": git_sha(),
        "torch": torch.__version__,
        "generator_kwargs": generator_kwargs,
        "trace_size": list(trace_size),
        "trace_checks": diffs,
    }
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--release", action="store_true",
                     help="export the unmodified big-lama-with-discr generator (equivalence check (c))")
    src.add_argument("--debug", action="store_true",
                     help="tiny random generator on CPU; checks build_inpainter accepts the file with its pin")
    ap.add_argument("--out", type=Path, help="output .pt (default: a temp folder for --debug)")
    args = ap.parse_args(argv)

    if args.release:
        if args.out is None:
            ap.error("--release needs --out")
        release = load_release()
        sidecar = export_generator(release["generator"], args.out, source={
            "kind": "release", "start_checkpoint_sha256": release["meta"]["sha256"],
            "epoch": release["meta"]["epoch"], "global_step": release["meta"]["global_step"]})
    else:
        torch.manual_seed(0)
        state = build_generator(DEBUG_GENERATOR).state_dict()
        out = args.out or Path(tempfile.mkdtemp(prefix="lama_export_debug_")) / "debug.pt"
        sidecar = export_generator(state, out, generator_kwargs=DEBUG_GENERATOR, source={"kind": "debug"},
                                   trace_size=DEBUG_CHECK_SIZES[0], check_sizes=DEBUG_CHECK_SIZES)
    weights = REPO / sidecar["weights"] if not Path(sidecar["weights"]).is_absolute() else sidecar["weights"]
    _, record = build_inpainter({"name": "lama", "weights": str(weights), "sha256": sidecar["sha256"]})
    print(json.dumps({"sidecar": sidecar, "build_inpainter": record}, indent=2))


if __name__ == "__main__":
    main()
