"""Attention head count ablation; same embedding width and parameter budget."""
from dataclasses import dataclass
from model_refined import GPT, train_step, generate
from model_refined_config import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    n_head: int = 16
    dropout: float = 0.0
    pre_norm: bool = True
