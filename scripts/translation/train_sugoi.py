"""Fine-tune Sugoi V4 (PyTorch port of MIT's CTranslate2 weights) and export it back to CTranslate2.

Training data: JSONL lines {"ctx": [previous Japanese bubbles, oldest first], "ja": target, "en": target English}.
Source format: each context bubble followed by the separator piece "<s>", then the target, then </s>.
With --no-context the context is dropped entirely (distillation-only control).

  python -m scripts.translation.train_sugoi --data data/distill/train.jsonl --out models/sugoi_ft/ctx --context 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from src.experiments.translation.sugoi_ct2 import Sugoi
from src.experiments.translation.sugoi_torch import EOS, PAD, SUGOI_DIR, SugoiTorch, Vocab

SEP = "<s>"
DEGENERATE = re.compile(r"(.)\1{9,}")


def source_pieces(sp_ja, ctx, ja, k):
    pieces = []
    for line in ctx[-k:] if k else []:
        pieces += sp_ja.encode(Sugoi.flat(line.strip()), out_type=str) + [SEP]
    return pieces + sp_ja.encode(Sugoi.flat(ja.strip()), out_type=str)


def build(rows, sp_ja, sp_en, voc, k, drop, rng, max_src=160, max_tgt=96):
    data = []
    for r in rows:
        if DEGENERATE.search(r["en"]):  # teacher repetition loops ("YIIIII...")
            continue
        kk = 0 if (k == 0 or rng.random() < drop) else k
        src = voc.src_ids(source_pieces(sp_ja, r["ctx"], r["ja"], kk))
        tgt = voc.tgt_ids(sp_en.encode(r["en"].strip(), out_type=str))
        if len(src) <= max_src and len(tgt) <= max_tgt:
            data.append((src, tgt))
    return data


def batches(data, max_tokens, rng, shuffle=True):
    order = sorted(range(len(data)), key=lambda i: (len(data[i][0]), rng.random()))
    out, cur, longest = [], [], 0
    for i in order:
        longest_new = max(longest, len(data[i][0]), len(data[i][1]) + 1)
        if cur and longest_new * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest_new = [], max(len(data[i][0]), len(data[i][1]) + 1)
        cur.append(i)
        longest = longest_new
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(data, idx, device):
    src = [data[i][0] for i in idx]
    tgt = [data[i][1] for i in idx]
    S, T = max(map(len, src)), max(map(len, tgt))
    s = torch.full((len(idx), S), PAD, dtype=torch.long)
    ti = torch.full((len(idx), T), PAD, dtype=torch.long)
    to = torch.full((len(idx), T), PAD, dtype=torch.long)
    for j, (a, b) in enumerate(zip(src, tgt)):
        s[j, :len(a)] = torch.tensor(a)
        ti[j, :len(b)] = torch.tensor([EOS] + b[:-1])
        to[j, :len(b)] = torch.tensor(b)
    return s.to(device), ti.to(device), to.to(device)


def loss_fn(logits, target, smoothing):
    return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), target.view(-1), ignore_index=PAD,
                           label_smoothing=smoothing)


@torch.no_grad()
def evaluate(model, data, device, max_tokens):
    model.eval()
    total, count = 0.0, 0
    for idx in batches(data, max_tokens, random.Random(0), shuffle=False):
        s, ti, to = collate(data, idx, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(s, ti)
        n = to.ne(PAD).sum().item()
        total += F.cross_entropy(logits.float().view(-1, logits.shape[-1]), to.view(-1), ignore_index=PAD,
                                 reduction="sum").item()
        count += n
    model.train()
    return total / count


def export(model, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "source_vocabulary.txt", "target_vocabulary.txt"):
        shutil.copy(SUGOI_DIR / "big-ja-en" / name, out_dir / name)
    model.to_ct2(out_dir / "model.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--val", type=Path, help="validation JSONL in the same format (e.g. OpenMantra dev refs)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=2, help="previous bubbles in the source (0 = none)")
    parser.add_argument("--drop", type=float, default=0.2, help="probability of dropping the context")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only the first N training rows")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device
    sp_ja = spm.SentencePieceProcessor(model_file=str(SUGOI_DIR / "spm.ja.nopretok.model"))
    sp_en = spm.SentencePieceProcessor(model_file=str(SUGOI_DIR / "spm.en.nopretok.model"))
    voc = Vocab()
    rows = [json.loads(l) for l in args.data.open(encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    val_rows = [json.loads(l) for l in args.val.open(encoding="utf-8")] if args.val else []
    val = build(val_rows, sp_ja, sp_en, voc, args.context, 0.0, rng) if val_rows else []
    model = SugoiTorch.from_ct2().to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
    steps_per_epoch = len(batches(build(rows, sp_ja, sp_en, voc, args.context, args.drop, rng), args.max_tokens, rng))
    total = int(steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / max(total, 1)))
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "train_rows": len(rows), "steps": total, "evals": []}
    if val:
        log["evals"].append({"step": 0, "val_loss": evaluate(model, val, device, args.max_tokens)})
        print(f"step 0 val loss {log['evals'][-1]['val_loss']:.4f}", flush=True)
    step, t0, running = 0, time.time(), []
    epoch = 0
    while step < total:
        data = build(rows, sp_ja, sp_en, voc, args.context, args.drop, rng)  # fresh context dropout per epoch
        for idx in batches(data, args.max_tokens, rng):
            s, ti, to = collate(data, idx, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(s, ti)
            loss = loss_fn(logits, to, args.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running.append(loss.item())
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{total} loss {sum(running) / len(running):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                running = []
            if val and step % 200 == 0:
                log["evals"].append({"step": step, "val_loss": evaluate(model, val, device, args.max_tokens)})
                print(f"step {step} val loss {log['evals'][-1]['val_loss']:.4f}", flush=True)
            if step >= total:
                break
        epoch += 1
    if val:
        log["evals"].append({"step": step, "val_loss": evaluate(model, val, device, args.max_tokens)})
        print(f"final val loss {log['evals'][-1]['val_loss']:.4f}", flush=True)
    model.eval()
    export(model, args.out)
    log["seconds"] = round(time.time() - t0)
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"exported -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
