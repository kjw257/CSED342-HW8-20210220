"""Experiment 12: RoPE instead of learned positional embeddings."""
from dataclasses import dataclass
from model_refined_variants import GPT, train_step, generate
from model_refined_variants import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    use_rope: bool = True
