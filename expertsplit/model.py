"""Shared-encoder U-Net with one small head per expert, plus margin and quantile heads.

Encoder: ResNet-18/34 (ImageNet weights optional). Decoder: standard U-Net up to half
resolution. Heads:
  * expert heads ("multi"): one 3x3+1x1 block per expert, 2 logits each (disc, cup-in-disc)
    or "film": one block whose features are scaled/shifted by a learned expert embedding.
  * cup nesting: p_disc = sigmoid(a), p_cup = p_disc * sigmoid(b), so the cup never
    leaves the disc and CDR <= 1 (engineering, from prior work).
  * margin head: from pooled bottleneck features, two non-negative widenings of the
    band [min head CDR, max head CDR] (variant C/D).
  * quantile head: predicts the lowest and highest expert CDR directly (variant E).
Sized for a 4 GB GPU at 512 px with mixed precision and batch 4.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .cdr import soft_vcdr


def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = nn.Sequential(conv_bn(cin + cskip, cout), conv_bn(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))


class ExpertSplitNet(nn.Module):
    def __init__(self, n_experts: int = 5, encoder: str = "resnet34", pretrained: bool = False,
                 head_type: str = "multi", nest_cup: bool = True, margin_head: bool = False,
                 quantile_head: bool = False, dropout: float = 0.1, tau: float = 0.05):
        super().__init__()
        self.n_experts, self.head_type, self.nest_cup, self.tau = n_experts, head_type, nest_cup, tau
        weights = "DEFAULT" if pretrained else None
        enc = getattr(torchvision.models, encoder)(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)          # /2, 64
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        c = [64, 64, 128, 256, 512]
        self.up4 = Up(c[4], c[3], 256)
        self.up3 = Up(256, c[2], 128)
        self.up2 = Up(128, c[1], 64)
        self.up1 = Up(64, c[0], 32)
        self.drop = nn.Dropout2d(dropout)
        if head_type == "multi":
            self.heads = nn.ModuleList([nn.Sequential(conv_bn(32, 16), nn.Conv2d(16, 2, 1)) for _ in range(n_experts)])
        elif head_type == "film":
            self.embed = nn.Embedding(n_experts, 2 * 32)
            nn.init.zeros_(self.embed.weight)
            self.head = nn.Sequential(conv_bn(32, 16), nn.Conv2d(16, 2, 1))
        else:
            raise ValueError(head_type)
        self.margin = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 2)) if margin_head else None
        self.quant = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 2)) if quantile_head else None

    def forward(self, x, mc_dropout: bool = False):
        H, W = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        feat = s4.mean(dim=(2, 3))
        d = self.up1(self.up2(self.up3(self.up4(s4, s3), s2), s1), s0)
        d = F.dropout2d(d, self.drop.p, training=self.training or mc_dropout)
        if self.head_type == "multi":
            logits = torch.stack([h(d) for h in self.heads], 1)                       # B,E,2,h,w
        else:
            outs = []
            for e in range(self.n_experts):
                g, b = self.embed.weight[e].view(2, 32, 1, 1)
                outs.append(self.head(d * (1 + g) + b))
            logits = torch.stack(outs, 1)
        B, E = logits.shape[:2]
        logits = F.interpolate(logits.flatten(0, 1), size=(H, W), mode="bilinear", align_corners=False)
        logits = logits.view(B, E, 2, H, W).float()
        p_disc = torch.sigmoid(logits[:, :, 0])
        p_cup = p_disc * torch.sigmoid(logits[:, :, 1]) if self.nest_cup else torch.sigmoid(logits[:, :, 1])
        out = {"p_disc": p_disc, "p_cup": p_cup, "feat": feat.float(),
               "cdr": soft_vcdr(p_disc, p_cup, self.tau)}                                   # B,E
        if self.margin is not None:
            out["margin"] = F.softplus(self.margin(feat.float()))                            # B,2 (lo, hi)
        if self.quant is not None:
            q = self.quant(feat.float())
            lo = torch.sigmoid(q[:, 0])
            out["quantiles"] = torch.stack([lo, lo + F.softplus(q[:, 1])], 1)               # B,2
        return out


VARIANTS = {
    # name: (cdr_loss, coverage_loss + margin head, quantile head)
    "A": (False, False, False),   # five heads, Dice/BCE only
    "B": (True, False, False),    # + per-expert CDR loss through the CDR layer
    "C": (False, True, False),    # + range-coverage loss with margin head
    "D": (True, True, False),     # full method
    "E": (False, False, True),    # quantile-head alternative
}


def build_model(variant: str = "D", **kw) -> ExpertSplitNet:
    _, cov, q = VARIANTS[variant]
    return ExpertSplitNet(margin_head=cov, quantile_head=q, **kw)
