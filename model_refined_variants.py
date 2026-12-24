import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from model_refined import (
    CausalSelfAttention as BaseAttention,
    MLP as BaseMLP,
    Block as BaseBlock,
    GPT as BaseGPT,
    train_step,
    generate,
)
from model_refined_config import GPTConfig as BaseConfig


@dataclass
class GPTConfig(BaseConfig):
    dropout: float = 0.0
    pre_norm: bool = True
    use_rope: bool = False
    use_swiglu: bool = False
    swiglu_hidden: int = 682


class RotaryAttention(BaseAttention):

    def __init__(self, config):
        super().__init__(config)
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension.")
        pair_indices = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        inv_freq = 10000.0 ** (-pair_indices / self.head_dim)
        positions = torch.arange(config.block_size, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", angles.cos()[None, None], persistent=False)
        self.register_buffer("rope_sin", angles.sin()[None, None], persistent=False)

    def rotate(self, x):
        t = x.shape[-2]
        cos = self.rope_cos[:, :, :t, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :t, :].to(dtype=x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin,
                            even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q, k, v = [
            a.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
            for a in (q, k, v)
        ]
        q, k = self.rotate(q), self.rotate(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :t, :t], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.resid_dropout(self.c_proj(out))


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.swiglu_hidden
        self.gate = nn.Linear(config.n_embd, hidden)
        self.value = nn.Linear(config.n_embd, hidden)
        self.c_proj = nn.Linear(hidden, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.silu(self.gate(x)) * self.value(x)))


class Block(BaseBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.pre_norm = config.pre_norm
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = RotaryAttention(config) if config.use_rope else BaseAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = SwiGLU(config) if config.use_swiglu else BaseMLP(config)


class GPT(BaseGPT):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        # RoPE replaces learned absolute position embeddings.
        self.wpe = None if config.use_rope else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.final_norm = (
            nn.LayerNorm(config.n_embd, eps=1e-5) if config.pre_norm else nn.Identity()
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0,
                                std=0.02 / math.sqrt(2 * config.n_layer))

    def forward(self, idx):
        x = self.wte(idx)
        if self.wpe is not None:
            positions = torch.arange(idx.shape[1], device=idx.device)
            x = x + self.wpe(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))
