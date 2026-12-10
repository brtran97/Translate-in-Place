"""Exp. 1 stage 2: fine-tuning LaMa (C3, C4) with our own loop around upstream LaMa modules.

upstream.py  imports advimman/lama (third_party/lama, pinned) and builds G, D and ResNetPL
losses.py    big-lama's loss composition (trainers/default.py), with an input/target split for C4
export.py    TorchScript export with big-lama.pt's forward(img, mask) wrapper
check_release.py  equivalence checks of the release checkpoint against big-lama.pt
masks.py     C4 text masks (dilated 0-8 px) and C3's area-matched LaMa-style random masks
data.py      SynthTrainSet ((epoch, idx) items) and the seeded StreamSampler / advance_cursor
mask_stats.py  area-match statistics and a contact sheet of the training masks
train.py     the training loop: accumulation, AMP/bf16, BN modes, validation like run_eval, self-timed stop, export
ckpt.py      checkpoints (atomic, rotating, weights_only-loadable), DONE marker, training-settings hash
bench.py     throughput and memory per precision x micro-batch on one GPU, plus the val-pass cost

Plans: plans/2026-12-09-stage2-training-code.md, plans/2026-12-09-stage2-train-split.md,
plans/2026-12-10-stage2-debug-finetune.md (local).
"""
