"""Minimal query/value LoRA on the installed OpenAI Whisper model."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.weight.shape[1], device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.weight.shape[0], rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.a), self.b).to(x.dtype)
        return self.base(x) + self.scale * update


def attach(model, rank=8, alpha=16):
    model.requires_grad_(False)
    for block in model.decoder.blocks:
        for attention in [block.attn, block.cross_attn]:
            for name in ["query", "value"]:
                setattr(attention, name, LowRankLinear(getattr(attention, name), rank, alpha))
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def merge(model):
    """Restore native Linear modules and KV-cache hooks for generation."""
    with torch.no_grad():
        for block in model.decoder.blocks:
            for attention in [block.attn, block.cross_attn]:
                for name in ["query", "value"]:
                    adapter = getattr(attention, name)
                    adapter.base.weight.add_((adapter.b @ adapter.a * adapter.scale).to(adapter.base.weight.dtype))
                    setattr(attention, name, adapter.base)
