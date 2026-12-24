"""Problem 3: same baseline architecture with dropout disabled."""
from dataclasses import dataclass
from model_refined import GPT, train_step, generate
from model_refined_config import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    dropout: float = 0.0
