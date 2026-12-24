"""Experiment 13: SwiGLU feedforward with matched parameter budget."""
from dataclasses import dataclass
from model_refined_variants import GPT, train_step, generate
from model_refined_variants import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    use_swiglu: bool = True
