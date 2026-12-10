"""Equivalence checks of the big-lama-with-discr release against our big-lama.pt (stage 2 plan, step 4 (a)-(c)).

(a) The release generator's tensors equal big-lama.pt's, name by name and byte for byte.
(b) Upstream FFCResNetGenerator with the release weights, run eagerly in our env through big-lama.pt's wrapper,
    reproduces big-lama.pt's float output on test crops. Gate: max |diff| <= 1e-5, exactly 0 outside the hole.
    After LamaInpainter's uint8 rounding, +-1 flips inside the hole are counted and reported, not blocking.
(c) The release generator exported by export.py and loaded through build_inpainter / LamaInpainter matches
    big-lama.pt at 512x512 (test crops), at a non-square crop (248x320) and on an OpenMantra page
    (1170x830, padded to 1176x832 inside LamaInpainter), with 0 change outside the hole.
(d) Per-term gradient flow on a fixed C4-style batch (input != target, hybrid reference), real G, D and ResNetPL:
    L1's gradient is nonzero on known pixels and exactly 0 in the hole; ResNetPL, adversarial and feature
    matching reach the hole; the G step writes no D gradients; R1 and the D gradients are finite and nonzero.

Runs on CPU (both models on the same device). Writes results/inpainting/stage2_release_check/summary.json.

    python -m src.experiments.inpainting.lama_train.check_release [--n 20] [--debug]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data.synth.io import load_sample, sample_dirs
from src.experiments.inpainting.lama_train.export import InpaintWrapper, export_generator, git_sha
from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig, generator_input, hybrid_reference
from src.experiments.inpainting.lama_train.upstream import (BIG_LAMA_PT, REPO, build_discriminator, build_generator,
                                                            build_resnet_pl, load_release)
from src.experiments.inpainting.run_eval import inference_mask
from src.pipeline.inpaint import LamaInpainter, build_inpainter, sha256_file

FLOAT_TOL = 1e-5
BIG_LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"  # configs/inpainting/big_lama.yaml


def check_a(release_generator: dict, big_lama_pt: Path = BIG_LAMA_PT) -> dict:
    """Name-by-name tensor equality (dtype, shape, values) with big-lama.pt's `generator.*`."""
    ts = torch.jit.load(str(big_lama_pt), map_location="cpu").state_dict()
    ts = {k[len("generator."):]: v for k, v in ts.items() if k.startswith("generator.")}
    names_match = set(ts) == set(release_generator)
    equal = [k for k, v in release_generator.items()
             if k in ts and v.dtype == ts[k].dtype and v.shape == ts[k].shape and torch.equal(v, ts[k])]
    return {"n_release": len(release_generator), "n_big_lama_pt": len(ts), "names_match": names_match,
            "n_equal": len(equal), "pass": names_match and len(equal) == len(release_generator)}


def _to_tensors(img: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """LamaInpainter's preprocessing (sides here are already multiples of 8)."""
    img_t = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255)
    mask_t = torch.from_numpy(mask > 0).float()[None, None]
    return img_t, mask_t


def _uint8_compare(a: np.ndarray, b: np.ndarray, hole: np.ndarray) -> dict:
    """Differences after rounding to uint8; keys are prefixed so they can't overwrite float keys."""
    d = np.abs(a.astype(int) - b.astype(int))
    return {"uint8_max_abs_diff_in_hole": int(d[hole].max(initial=0)),
            "uint8_n_flipped_in_hole": int((d[hole] > 0).sum()),
            "n_hole_values": int(hole.sum() * 3), "uint8_max_abs_diff_outside": int(d[~hole].max(initial=0))}


def check_b(release_generator: dict, crops: list[tuple[str, np.ndarray, np.ndarray]],
            big_lama_pt: Path = BIG_LAMA_PT) -> dict:
    ts = torch.jit.load(str(big_lama_pt), map_location="cpu").eval()
    gen = build_generator()
    gen.load_state_dict(release_generator, strict=True)
    eager = InpaintWrapper(gen).eval()
    rows = []
    with torch.no_grad():
        for sid, img, mask in crops:
            img_t, mask_t = _to_tensors(img, mask)
            a, b = ts(img_t, mask_t), eager(img_t, mask_t)
            outside = (1 - mask_t).bool().expand_as(a)
            to_u8 = lambda t: (t[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).round().astype(np.uint8)
            rows.append({"sample": sid, "max_abs_diff": (a - b).abs().max().item(),
                         "max_abs_diff_outside": (a - b).abs()[outside].max().item(),  # float
                         **_uint8_compare(to_u8(a), to_u8(b), mask > 0)})
    worst = max(r["max_abs_diff"] for r in rows)
    worst_out = max(r["max_abs_diff_outside"] for r in rows)
    return {"n_crops": len(rows), "max_abs_diff": worst, "max_abs_diff_outside": worst_out,
            "uint8_n_flipped_in_hole": sum(r["uint8_n_flipped_in_hole"] for r in rows),
            "n_hole_values": sum(r["n_hole_values"] for r in rows),
            "pass": worst <= FLOAT_TOL and worst_out == 0, "rows": rows}


def check_c(release: dict, inputs: dict[str, list[tuple[str, np.ndarray, np.ndarray]]], export_path: Path,
            big_lama_pt: Path = BIG_LAMA_PT) -> dict:
    sidecar = export_generator(release["generator"], export_path, source={
        "kind": "release", "start_checkpoint_sha256": release["meta"]["sha256"],
        "epoch": release["meta"]["epoch"], "global_step": release["meta"]["global_step"]})
    ours, record = build_inpainter({"name": "lama", "weights": str(export_path), "sha256": sidecar["sha256"]})
    ref = LamaInpainter(big_lama_pt)
    out = {"export": {k: sidecar[k] for k in ("weights", "sha256", "trace_checks")}, "forward_args": record["forward_args"]}
    ok = True
    for group, items in inputs.items():
        rows = []
        for sid, img, mask in items:
            m = (mask > 0).astype(np.uint8) * 255
            rows.append({"sample": sid, "size": list(img.shape[:2]),
                         **_uint8_compare(ours.inpaint(img, m), ref.inpaint(img, m), mask > 0)})
        g = {"n": len(rows), "uint8_max_abs_diff_in_hole": max(r["uint8_max_abs_diff_in_hole"] for r in rows),
             "uint8_n_flipped_in_hole": sum(r["uint8_n_flipped_in_hole"] for r in rows),
             "n_hole_values": sum(r["n_hole_values"] for r in rows),
             "uint8_max_abs_diff_outside": max(r["uint8_max_abs_diff_outside"] for r in rows), "rows": rows}
        g["pass"] = g["uint8_max_abs_diff_outside"] == 0 and g["uint8_max_abs_diff_in_hole"] <= 1
        ok &= g["pass"]
        out[group] = g
    out["pass"] = ok
    return out


def check_d(generator: torch.nn.Module, losses: LamaLosses, inp: torch.Tensor, target: torch.Tensor,
            mask: torch.Tensor) -> dict:
    """Gradient of each G loss term with respect to G's raw output, split into hole / known pixels; then one D step.

    Batch tensors are NCHW in [0, 1], mask in {0, 1}. Mean |grad| per pixel region."""
    generator.zero_grad(set_to_none=True)  # so "D grads written by the G step" counts this call only
    losses.discriminator.zero_grad(set_to_none=True)
    ref = hybrid_reference(inp, target, mask)
    predicted = generator(generator_input(inp, mask))
    terms = losses.generator_terms(predicted, ref, mask)
    hole = mask.bool().expand_as(predicted)
    rows = {}
    for name, value in terms.items():
        (g,) = torch.autograd.grad(value, predicted, retain_graph=True)
        rows[name] = {"value": value.item(), "finite": bool(torch.isfinite(g).all()),
                      "grad_hole": g.abs()[hole].mean().item(), "grad_known": g.abs()[~hole].mean().item()}
    total = torch.stack(list(terms.values())).sum()
    total.backward()
    d_grads_after_g = [p.grad for p in losses.discriminator.parameters() if p.grad is not None]
    g_grad = sum(p.grad.abs().sum().item() for p in generator.parameters() if p.grad is not None)
    d_terms = losses.discriminator_terms(predicted, ref, mask)
    d_terms["total"].backward()
    d_grad = [p.grad for p in losses.discriminator.parameters() if p.grad is not None]
    r1 = d_terms["r1"]
    out = {"terms": rows, "g_param_grad_abs_sum": g_grad, "d_grads_written_by_g_step": len(d_grads_after_g),
           "r1": float(r1), "d_loss": d_terms["total"].item(),
           "d_grads_finite": all(bool(torch.isfinite(g).all()) for g in d_grad),
           "d_grad_abs_sum": sum(g.abs().sum().item() for g in d_grad),
           "ref_differs_from_input_outside_hole": bool(((ref - inp).abs() * (1 - mask)).max() > 0),
           "input_differs_from_target_outside_hole": bool(((target - inp).abs() * (1 - mask)).max() > 0)}
    t = rows
    checks = {
        "l1_zero_in_hole": t["l1"]["grad_hole"] == 0 and t["l1"]["grad_known"] > 0,
        "resnet_pl_reaches_hole": "resnet_pl" in t and t["resnet_pl"]["grad_hole"] > 0,
        "adv_reaches_hole": t["adv"]["grad_hole"] > 0,
        "fm_reaches_hole": "fm" in t and t["fm"]["grad_hole"] > 0,
        "all_finite": all(r["finite"] for r in t.values()) and out["d_grads_finite"],
        "g_step_leaves_d_untouched": out["d_grads_written_by_g_step"] == 0,
        "r1_finite_nonzero": bool(np.isfinite(out["r1"])) and out["r1"] > 0,
        "d_grads_nonzero": out["d_grad_abs_sum"] > 0,
        "ref_is_input_outside_hole": not out["ref_differs_from_input_outside_hole"],
    }
    out["checks"] = checks
    out["pass"] = all(checks.values())
    return out


def _c4_batch(root: Path, n: int, mask_mode: str):
    """The first n samples whose input differs from the target outside the inference mask (text halos)."""
    imgs, tgts, masks, ids = [], [], [], []
    for d in sample_dirs(root):
        s = load_sample(d)
        m = inference_mask(s, mask_mode)
        if (np.abs(s.input.astype(int) - s.target.astype(int)).max(axis=2)[~m] > 0).any():
            imgs.append(s.input), tgts.append(s.target), masks.append(m), ids.append(s.sample_id)
        if len(ids) == n:
            break
    if len(ids) < n:
        raise ValueError(f"check (d) needs {n} samples whose input differs from the target outside the "
                         f"{mask_mode!r} mask, found {len(ids)}; use a mask that leaves text halos outside "
                         "the hole (pixel or pixel_dil<N>), not box")
    t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float().div(255)
    return ids, t(imgs), t(tgts), torch.from_numpy(np.stack(masks)).float()[:, None]


def _crop_around_mask(img: np.ndarray, mask: np.ndarray, h: int, w: int):
    ys, xs = np.nonzero(mask)
    cy, cx = int(ys.mean()), int(xs.mean())
    y0 = min(max(cy - h // 2, 0), img.shape[0] - h)
    x0 = min(max(cx - w // 2, 0), img.shape[1] - w)
    return img[y0:y0 + h, x0:x0 + w].copy(), mask[y0:y0 + h, x0:x0 + w].copy()


def _test_crops(root: Path, n: int, mask_mode: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    dirs = sample_dirs(root)
    step = max(len(dirs) // n, 1)
    out = []
    for d in dirs[::step][:n]:
        s = load_sample(d)
        out.append((s.sample_id, s.input, inference_mask(s, mask_mode)))
    return out


def _openmantra_page(root: Path):
    from PIL import Image
    from src.data.openmantra import load_openmantra
    page = load_openmantra(root)[0]
    img = np.asarray(Image.open(page.image_path).convert("RGB"))
    mask = np.zeros(img.shape[:2], bool)
    for b in page.bubbles:
        mask[b.ymin:b.ymax, b.xmin:b.xmax] = True
    return f"{page.book}_{page.index:03d}", img, mask


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-root", type=Path, default=REPO / "data" / "synth" / "test")
    ap.add_argument("--openmantra-root", type=Path, default=REPO / "data" / "openmantra")
    ap.add_argument("--n", type=int, default=20, help="test crops, spread evenly over the split")
    ap.add_argument("--mask", default="pixel_dil5", help="inference mask for the test crops")
    ap.add_argument("--debug", action="store_true", help="2 crops, no page: a quick run")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "inpainting" / "stage2_release_check")
    ap.add_argument("--export-path", type=Path,
                    help="where (c) writes the exported release (default: checkpoints/stage2/release_export/"
                         "big_lama_release.pt, or release_export_debug/ with --debug)")
    args = ap.parse_args(argv)
    if args.export_path is None:
        folder = "release_export_debug" if args.debug else "release_export"
        args.export_path = REPO / "checkpoints" / "stage2" / folder / "big_lama_release.pt"
    torch.set_num_threads(max(torch.get_num_threads(), 1))

    t0 = time.time()
    if sha256_file(BIG_LAMA_PT) != BIG_LAMA_SHA256:
        raise SystemExit(f"{BIG_LAMA_PT} does not match its pin")
    release = load_release()
    n = 2 if args.debug else args.n
    crops = _test_crops(args.synth_root, n, args.mask)
    summary = {"release": release["meta"], "big_lama_pt_sha256": BIG_LAMA_SHA256, "mask": args.mask,
               "device": "cpu", "torch": torch.__version__, "python": sys.version.split()[0],
               "platform": platform.platform(), "git_sha": git_sha()}
    summary["a"] = check_a(release["generator"])
    print("(a)", {k: v for k, v in summary["a"].items()}, flush=True)
    summary["b"] = check_b(release["generator"], crops)
    print("(b)", {k: v for k, v in summary["b"].items() if k != "rows"}, flush=True)
    inputs = {"512x512": crops, "248x320": [(sid + "_crop", *_crop_around_mask(img, m, 248, 320))
                                            for sid, img, m in crops[:2]]}
    if not args.debug:
        inputs["page"] = [_openmantra_page(args.openmantra_root)]
    summary["c"] = check_c(release, inputs, args.export_path)
    print("(c)", {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v)
                  for k, v in summary["c"].items()}, flush=True)
    ids, inp, tgt, msk = _c4_batch(args.synth_root, 2, args.mask)
    gen = build_generator()
    gen.load_state_dict(release["generator"], strict=True)
    disc = build_discriminator()
    disc.load_state_dict(release["discriminator"], strict=True)
    cfg = LossConfig()
    pl, pl_report = build_resnet_pl(cfg.resnet_pl_weight, release_state=release["resnet_pl"])
    gen.train(), disc.train()
    summary["d"] = {"samples": ids, "resnet_pl": pl_report,
                    **check_d(gen, LamaLosses(disc, pl, cfg), inp, tgt, msk)}
    print("(d)", {k: v for k, v in summary["d"].items() if k != "resnet_pl"}, flush=True)
    summary["pass"] = all(summary[k]["pass"] for k in "abcd")
    summary["seconds"] = round(time.time() - t0, 1)
    out = args.out.with_name(args.out.name + "_debug") if args.debug else args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"pass={summary['pass']}  -> {out / 'summary.json'}")
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
