"""Differentiable vertical cup-to-disc ratio.

For a soft mask p (B,H,W), the row profile is the largest probability in each row.
A sharpened step turns that into "this row is inside the structure", and the sum over
rows is a soft vertical height. CDR = cup height / disc height. With tau -> 0 this is
exactly the hard vertical CDR of the thresholded masks.
"""
import torch


def soft_height(p: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    row = p.amax(dim=-1)                       # (..., H)
    return torch.sigmoid((row - 0.5) / tau).sum(dim=-1)


def soft_vcdr(p_disc: torch.Tensor, p_cup: torch.Tensor, tau: float = 0.05, eps: float = 1.0) -> torch.Tensor:
    return soft_height(p_cup, tau) / (soft_height(p_disc, tau) + eps)


def hard_height(m: torch.Tensor) -> torch.Tensor:
    """Exact first-to-last row extent of a binary mask (..., H, W)."""
    rows = m.amax(dim=-1) > 0.5                # (..., H)
    H = rows.shape[-1]
    idx = torch.arange(H, device=m.device).expand_as(rows)
    big = torch.full_like(idx, H)
    first = torch.where(rows, idx, big).amin(dim=-1)
    last = torch.where(rows, idx, -torch.ones_like(idx)).amax(dim=-1)
    return (last - first + 1).clamp(min=0).float()


def hard_vcdr(m_disc: torch.Tensor, m_cup: torch.Tensor) -> torch.Tensor:
    d = hard_height(m_disc)
    return torch.where(d > 0, hard_height(m_cup) / d.clamp(min=1), torch.full_like(d, float("nan")))
