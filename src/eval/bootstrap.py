"""Paired cluster bootstrap for Experiment 1 (decided 2026-12-05).

The resampling unit is a cluster of samples, here a Manga109 page: a page gives up to two crops,
and crops from one page are correlated, so they are drawn together. Clusters are drawn with
replacement within each stratum (background type), as many as the stratum has, so each type keeps
its page count and the "all" group keeps its mix of types. Crop counts vary a little between
replicates, because a page can hold two crops of one type (6 of 276 pages in data/synth/test). Crops from one title are still correlated;
with 11 test titles that is a report caveat, not something to resample.

A replicate is stored as weights: W[b, i] = how often sample i's cluster was drawn in replicate b.
A group's statistic in replicate b is then a weighted mean over the group's samples. Every
condition and inference mask uses the same W, which makes comparisons paired.

PSNR follows the rule of `summarize()` in run_eval: it comes from the group's (weighted) mean MSE,
never from averaging per-sample PSNR. A PSNR difference B - A is therefore 10 * log10(MSE_A' / MSE_B'),
with the primes marking replicate means.

If one page holds crops of two background types, it forms one cluster in each stratum. That leaves
a little dependence across strata in "all"; it is ignored.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Sequence

import numpy as np

from src.eval.image_metrics import psnr_from_mse

LOWER_IS_BETTER = {"mae": True, "mse": True, "psnr": False, "ssim": False, "lpips": True}
CI_LEVEL = 0.95


def cluster_weights(clusters: Sequence[Hashable], strata: Sequence[Hashable], n_boot: int,
                    seed: int) -> np.ndarray:
    """(n_boot, n) array of counts: how often each sample's cluster is drawn in each replicate.

    Within every stratum, its clusters are drawn with replacement, as many as it has."""
    if len(clusters) != len(strata):
        raise ValueError("clusters and strata must have one entry per sample")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rng = np.random.default_rng(seed)
    n = len(clusters)
    W = np.zeros((n_boot, n), dtype=np.float64)
    by_stratum: dict[Hashable, dict[Hashable, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, (c, s) in enumerate(zip(clusters, strata)):
        by_stratum[s][c].append(i)
    for s in sorted(by_stratum, key=str):  # fixed order, so a seed always gives the same draws
        members = [np.array(v) for _, v in sorted(by_stratum[s].items(), key=lambda kv: str(kv[0]))]
        k = len(members)
        draws = rng.integers(0, k, size=(n_boot, k))
        counts = np.zeros((n_boot, k))
        np.add.at(counts, (np.repeat(np.arange(n_boot), k), draws.ravel()), 1)
        for j, idx in enumerate(members):
            W[:, idx] = counts[:, [j]]
    return W


def _weighted_means(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    tot = W.sum(axis=1)
    if (tot == 0).any():
        raise ValueError("a replicate drew no samples")
    return (W @ x) / tot


def _psnr(mse: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(255.0 ** 2 / mse)  # inf where the mean MSE is 0


def replicates(metric: str, values: np.ndarray, W: np.ndarray) -> tuple[float | None, np.ndarray]:
    """Point estimate on the original sample and the bootstrap replicates of a group statistic.

    `values` holds the per-sample metric (MSE for `psnr`). Returns (point, reps)."""
    x = np.asarray(values, dtype=np.float64)
    if metric == "psnr":
        point = psnr_from_mse(float(x.mean()))
        return point, _psnr(_weighted_means(x, W))
    return float(x.mean()), _weighted_means(x, W)


def interval(reps: np.ndarray, level: float = CI_LEVEL) -> tuple[float | None, float | None]:
    """Percentile interval. None if any replicate is not finite (e.g. PSNR of an all-exact group).

    Deliberately conservative: a single replicate with mean MSE 0 drops the PSNR interval. That
    can't happen in stage 1, but revisit it in stage 2 if a model is exact on almost every sample
    of a group (e.g. white bubbles)."""
    if not np.isfinite(reps).all():
        return None, None
    a = (1 - level) / 2
    lo, hi = np.percentile(reps, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def diff_replicates(metric: str, a: np.ndarray, b: np.ndarray, W: np.ndarray) -> tuple[float | None, np.ndarray]:
    """Paired difference B - A of a group statistic: point estimate and replicates.

    For PSNR, B - A = 10 * log10(MSE_A / MSE_B), from the group means (a, b hold per-sample MSE)."""
    pa, ra = replicates(metric, a, W)
    pb, rb = replicates(metric, b, W)
    point = None if pa is None or pb is None else pb - pa
    with np.errstate(invalid="ignore"):
        return point, rb - ra
