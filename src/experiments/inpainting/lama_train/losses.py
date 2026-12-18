# Parts of this file are adapted from LaMa (https://github.com/advimman/lama, commit 786f5936),
# Copyright 2021 Samsung Research, licensed under the Apache License, Version 2.0; modified for this project
# as described below. See NOTICE.
"""big-lama's loss composition, ported from upstream `saicinpainting/training/trainers/default.py` (786f5936).

The loss *modules* are upstream's, unchanged (adversarial.NonSaturatingWithR1, feature_matching, ResNetPL).
Only their composition is re-implemented, with references to default.py:
- generator input, L59-70: `masked = img * (1 - mask)`, `cat([masked, mask])`, `predicted = G(...)`
- generator_loss, L88-138: L1 on known pixels (weight_known 10, weight_missing 0); D(real) and D(fake) for the
  non-saturating adversarial loss and feature matching (no mask: `pass_mask` is unset); ResNetPL. Every term
  sees the raw prediction (`image_to_discriminator='predicted_image'`), not the composite.
- discriminator_loss, L140-157: D(real), D(predicted.detach()), NonSaturatingWithR1 with the mask
  (`mask_as_fake_target`: D learns to call the fake's known region real and only the hole fake), R1 on real.
  The D loss carries no weight (upstream applies `adversarial.weight` to the G term only).

Our changes (decision log, stage 2 training code):
- **Input vs. target (C4).** Upstream has one `image` for input and target. Here G gets `input * (1 - mask)`,
  and every loss compares against the hybrid reference `ref = mask * target + (1 - mask) * input` (decided
  2026-12-09): the clean scan inside the hole, the input (with any text halos) outside it, which is the best
  output reachable once inference pastes the outside pixels back. D(real) = ref. For C3, input == target and
  this is upstream exactly.
- **Precision.** D runs in fp32 in both steps (autocast off): the R1 penalty takes autograd.grad of D(real),
  which GradScaler doesn't scale. ResNetPL runs under the caller's autocast unless `resnet_pl_fp32`.
- **ResNetPL in eval mode** with the release's running statistics (E1-34); big-lama's own run used batch statistics.
- **D frozen in the G step** by turning off its parameters' requires_grad for the G forward (upstream does it
  per optimizer in base.py `_do_step`), so G-step backward never writes D gradients.
- **One G forward per batch** is the loop's choice (upstream re-runs G for the D step): `discriminator_terms`
  takes the G-step prediction and detaches it.
- **Logging only:** `discriminator_terms` also returns `fake_hole_out`, D's mean output on the fake over the hole
  (mask downsampled like the loss: upstream's `interpolate_mask`, mode 'nearest'), NaN for a sample whose hole has no
  cell on D's grid; `discriminator_loss` reports its batch mean and the empty count. It doesn't enter any loss.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from src.experiments.inpainting.lama_train.upstream import upstream


@dataclass(frozen=True)
class LossConfig:
    """big-lama's values (big-lama-with-discr/config.yaml, `losses`)."""
    l1_weight_known: float = 10.0
    l1_weight_missing: float = 0.0
    adversarial_weight: float = 10.0
    gp_coef: float = 0.001
    mask_as_fake_target: bool = True
    allow_scale_mask: bool = True
    feature_matching_weight: float = 100.0
    resnet_pl_weight: float = 30.0  # `segm_pl` in the release config; read by the module, kept here for the record
    resnet_pl_fp32: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def hybrid_reference(inp: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """ref = mask * target + (1 - mask) * input (section 7 of the plan)."""
    return mask * target + (1 - mask) * inp


def generator_input(inp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """default.py L59-70 with concat_mask=True and no noise: cat([input * (1 - mask), mask])."""
    return torch.cat([inp * (1 - mask), mask], dim=1)


@contextlib.contextmanager
def _fp32(t: torch.Tensor):
    with torch.autocast(device_type=t.device.type, enabled=False):
        yield


@contextlib.contextmanager
def _frozen(module: nn.Module):
    """requires_grad off for the forward pass only; the graph then holds no edges into the module's parameters."""
    flags = [p.requires_grad for p in module.parameters()]
    for p in module.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in zip(module.parameters(), flags):
            p.requires_grad_(f)


class LamaLosses(nn.Module):
    """G and D losses of big-lama. Holds D and ResNetPL; G stays with the caller."""

    def __init__(self, discriminator: nn.Module, resnet_pl: nn.Module, cfg: LossConfig = LossConfig()):
        super().__init__()
        U = upstream()
        self.discriminator = discriminator
        self.resnet_pl = resnet_pl
        self.cfg = cfg
        if getattr(getattr(resnet_pl, "pl", resnet_pl), "weight", cfg.resnet_pl_weight) != cfg.resnet_pl_weight:
            raise ValueError("ResNetPL was built with another weight than LossConfig.resnet_pl_weight")
        self.adversarial = U.NonSaturatingWithR1(
            gp_coef=cfg.gp_coef, weight=cfg.adversarial_weight,
            mask_as_fake_target=cfg.mask_as_fake_target, allow_scale_mask=cfg.allow_scale_mask)
        self._l1 = U.masked_l1_loss
        self._fm = U.feature_matching_loss

    def _d(self, x: torch.Tensor):
        with _fp32(x):
            return self.discriminator(x.float())

    def generator_terms(self, predicted: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Weighted G loss terms (each still in the graph). `predicted` is G's raw output."""
        cfg = self.cfg
        ref = ref.detach()
        terms = {"l1": self._l1(predicted.float(), ref.float(), mask.float(), cfg.l1_weight_known, cfg.l1_weight_missing)}
        with _frozen(self.discriminator):
            real_pred, real_feats = self._d(ref)
            fake_pred, fake_feats = self._d(predicted)
        adv, _ = self.adversarial.generator_loss(real_batch=ref, fake_batch=predicted, discr_real_pred=real_pred,
                                                 discr_fake_pred=fake_pred, mask=mask.float())
        terms["adv"] = adv
        if cfg.feature_matching_weight > 0:
            terms["fm"] = self._fm(fake_feats, real_feats, mask=None) * cfg.feature_matching_weight
        if cfg.resnet_pl_weight > 0:
            if cfg.resnet_pl_fp32:
                with _fp32(predicted):
                    terms["resnet_pl"] = self.resnet_pl(predicted.float(), ref.float())
            else:
                terms["resnet_pl"] = self.resnet_pl(predicted, ref)
        return {k: v.float() for k, v in terms.items()}

    def generator_loss(self, predicted, ref, mask) -> tuple[torch.Tensor, dict[str, float]]:
        terms = self.generator_terms(predicted, ref, mask)
        total = torch.stack(list(terms.values())).sum()
        return total, {f"gen_{k}": v.item() for k, v in terms.items()}

    def discriminator_terms(self, predicted: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """D loss with its R1 part split out for logging: total = mean(real + gp + fake) as upstream returns it."""
        # pre_discriminator_step: real.requires_grad = True. Contiguous: upstream's R1 .view()s a gradient that
        # has the input's strides, which fails for channels-last batches.
        real = ref.detach().float().clone(memory_format=torch.contiguous_format).requires_grad_(True)
        fake = predicted.detach().float()
        real_pred, _ = self._d(real)
        fake_pred, _ = self._d(fake)
        with _fp32(real):
            total, metrics = self.adversarial.discriminator_loss(real_batch=real, fake_batch=fake,
                                                                 discr_real_pred=real_pred, discr_fake_pred=fake_pred,
                                                                 mask=mask.float())
        gp = metrics["discr_real_gp"]  # already inside `total`; detached copy for logging
        hole_out, empty = self.fake_hole_out(fake_pred.detach(), mask)
        return {"total": total, "r1": gp.detach() if torch.is_tensor(gp) else torch.tensor(float(gp)),
                "real_out": metrics["discr_real_out"].detach(), "fake_out": metrics["discr_fake_out"].detach(),
                "fake_hole_out": hole_out, "empty_hole_grid": empty}

    def fake_hole_out(self, fake_pred: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
        """D's mean output on the fake over the hole only, per sample (N,), and the count of samples whose hole
        has no cell on D's output grid (their value is NaN).

        The mask is downsampled exactly as the loss does it: upstream's `interpolate_mask` with its default
        mode, 'nearest' (the release config sets no `mask_scale_mode`). Under `mask_as_fake_target` D is trained
        to call the fake's known region real, so the whole-image `discr_fake_out` is mostly known pixels and
        can't show D collapse; this value can (collapse: fake_hole_out ~ real_out)."""
        with torch.no_grad():
            mask_d = self.adversarial.interpolate_mask(mask.float(), fake_pred.shape[-2:])
            cells = mask_d.flatten(1).sum(1)
            hole_sum = (fake_pred.float() * mask_d).flatten(1).sum(1)
            out = torch.where(cells > 0, hole_sum / cells.clamp(min=1), torch.full_like(cells, float("nan")))
        return out, int((cells == 0).sum().item())

    def discriminator_loss(self, predicted, ref, mask) -> tuple[torch.Tensor, dict[str, float]]:
        t = self.discriminator_terms(predicted, ref, mask)
        hole = t["fake_hole_out"]
        return t["total"], {"discr_adv": t["total"].item(), "discr_r1": t["r1"].item(),
                            "discr_real_out": t["real_out"].item(), "discr_fake_out": t["fake_out"].item(),
                            "discr_fake_hole_out": hole.nanmean().item() if (~hole.isnan()).any() else float("nan"),
                            "empty_hole_grid": t["empty_hole_grid"]}
