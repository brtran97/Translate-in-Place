"""Exp. 1 stage 2: fine-tuning LaMa (C3, C4) with our own loop around upstream LaMa modules.

upstream.py  imports advimman/lama (third_party/lama, pinned) and builds G, D and ResNetPL
losses.py    big-lama's loss composition (trainers/default.py), with an input/target split for C4
export.py    TorchScript export with big-lama.pt's forward(img, mask) wrapper
check_release.py  equivalence checks of the release checkpoint against big-lama.pt

Plan: plans/2026-12-09-stage2-training-code.md (local). The training loop, dataset and mask
samplers come with the debug fine-tune.
"""
