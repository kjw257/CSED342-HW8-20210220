"""Problem 3: Pre-Norm blocks with a final LayerNorm."""
from dataclasses import dataclass
from model_refined import GPT, train_step, generate
from model_refined_config import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    pre_norm: bool = True
