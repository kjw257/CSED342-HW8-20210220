from dataclasses import dataclass
from model_refined_variants import GPT, train_step, generate
from model_refined_variants import GPTConfig as BaseConfig

@dataclass
class GPTConfig(BaseConfig):
    pre_norm: bool = True
    dropout: float = 0.0
    use_rope: bool = True
    use_swiglu: bool = True
    n_head: int = 8