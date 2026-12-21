"""Training losses: per-expert segmentation, per-expert CDR, range coverage, pinball."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .cdr import hard_vcdr


def dice_bce(p: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """p,y: (B,E,H,W); w: (B,E) valid-expert weights. Mean over valid (image, expert)."""
    p = p.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(p, y, reduction="none").mean(dim=(-1, -2))
    inter = (p * y).sum(dim=(-1, -2))
    dice = 1 - (2 * inter + eps) / (p.sum(dim=(-1, -2)) + y.sum(dim=(-1, -2)) + eps)
    return ((bce + dice) * w).sum() / w.sum().clamp(min=1)


def expert_targets(labels: torch.Tensor, valid: torch.Tensor):
    """labels (B,E,2,H,W) -> per-expert hard CDR (B,E) and the expert range (B,), (B,)."""
    y = hard_vcdr(labels[:, :, 0], labels[:, :, 1])
    ok = (valid > 0) & torch.isfinite(y)
    big = torch.full_like(y, 1e3)
    y_min = torch.where(ok, y, big).amin(1)
    y_max = torch.where(ok, y, -big).amax(1)
    has = ok.any(1)
    return torch.nan_to_num(y), ok.float(), y_min, y_max, has


def band(cdr_heads: torch.Tensor, margin: torch.Tensor | None):
    lo, hi = cdr_heads.amin(1), cdr_heads.amax(1)
    if margin is not None:
        lo, hi = lo - margin[:, 0], hi + margin[:, 1]
    return lo, hi


def coverage_loss(lo, hi, y_min, y_max, has, s: float = 0.02, width_w: float = 0.1):
    """Penalise the band when the experts' CDR range sticks out of it, plus a width cost."""
    out = s * F.softplus((lo - y_min) / s) + s * F.softplus((y_max - hi) / s)
    width = (hi - lo).clamp(min=0)
    m = has.float()
    return ((out + width_w * width) * m).sum() / m.sum().clamp(min=1)


def pinball(pred: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    d = target - pred
    return torch.maximum(tau * d, (tau - 1) * d)


def total_loss(out: dict, labels: torch.Tensor, valid: torch.Tensor, cfg) -> tuple[torch.Tensor, dict]:
    y_cdr, ok, y_min, y_max, has = expert_targets(labels, valid)
    seg = dice_bce(out["p_disc"], labels[:, :, 0], valid) + dice_bce(out["p_cup"], labels[:, :, 1], valid)
    logs = {"seg": seg.item()}
    loss = seg
    if cfg.cdr_loss:
        l = ((out["cdr"] - y_cdr).abs() * ok).sum() / ok.sum().clamp(min=1)
        loss = loss + cfg.w_cdr * l
        logs["cdr"] = l.item()
    if cfg.cov_loss:
        lo, hi = band(out["cdr"], out.get("margin"))
        l = coverage_loss(lo, hi, y_min, y_max, has, cfg.cov_s, cfg.w_width)
        loss = loss + cfg.w_cov * l
        logs["cov"] = l.item()
    if "quantiles" in out:
        q = out["quantiles"]
        m = has.float()
        l = ((pinball(q[:, 0], y_min, cfg.q_lo) + pinball(q[:, 1], y_max, cfg.q_hi)) * m).sum() / m.sum().clamp(min=1)
        loss = loss + cfg.w_q * l
        logs["q"] = l.item()
    with torch.no_grad():
        logs["cdr_mae"] = (((out["cdr"] - y_cdr).abs() * ok).sum() / ok.sum().clamp(min=1)).item()
    logs["loss"] = loss.item()
    return loss, logs
