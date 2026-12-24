# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

Measured baseline results (Problem 2); the same table is included in the report.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1587 | 8.0291 | 4,902,400 |

**Report:** [Final report PDF](report/final_report.pdf).

**Baseline checkpoint:** [best.pt](runs/baseline/best.pt)  
**Best refined checkpoint (Exp 16):** [best.pt](runs/exp16_final/best.pt) — validation PPL 5.0080.

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

This repository was created from the [course template](https://github.com/CSED342-Postech/HW8). To reproduce the results, clone this submission:

```bash
git clone https://github.com/YOUR_USERNAME/CSED342-HW8-STUDENT_ID.git
cd CSED342-HW8-STUDENT_ID
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

```bash
python train.py --out runs/baseline --device auto
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

`--device auto` selects an available CUDA, or CPU device. Use `--device cuda:0` for a specific GPU. Default training uses batch size 16, 5,000 steps, and the provided model and training settings.

Training saves `best.pt`, `last.pt`, and `summary.json` in the output directory. The best checkpoint is selected using the validation loss. Evaluation saves `val_metrics.json` or `test_metrics.json` next to the checkpoint. The sample command prints generated text. Record your full-run results in the table above and include a generated example and a short discussion in your report. Use the provided settings for Problem 2. A separate experiment log is not required.

## 4. Further improvements (Problem 3 — optional, up to 20 points)

Explore ways to improve model performance. You may try different model architectures or training methods, including ideas from the lecture (e.g., activation functions, positional encoding, attention heads, learning rate, or dropout). You may focus on one idea or try several; there is no required method or minimum number of experiments. Problems 1 and 2 alone are worth 100 points.

For Problem 3, use `model_refined.py` to implement your improved model and `model_refined_config.py` to change model settings. You may reuse, modify, or replace your implementations from `model.py` and add new functions or classes. Use `GPTConfig` from `model_refined_config.py`. For training changes, use a custom training configuration (`--config`) or command-line arguments such as `--lr`.

Keep your completed Problem 2 implementation in `model.py` unchanged so that you can compare it with your improved model.

```bash
python train.py --module model_refined --out runs/refinement --device auto
python evaluate.py --module model_refined --checkpoint runs/refinement/best.pt --split val
```

Keep the optional model within 5M parameters and use the same dataset and evaluation procedure, including the fixed BPE tokenizer with vocabulary size 512 and context length 128. If you attempt Problem 3, briefly explain each method you tried, why you chose it, and what the results show. Compare measured validation PPL and parameter counts with the baseline model (Problem 2), and cite any resources used. Optional results do not replace the required result table.

**Evaluation:** Up to 20 additional points will be awarded based on a qualitative assessment of your work, considering the improvement in validation PPL, the variety and depth of the methods attempted, the quality of implementation, and the explanation and analysis of results. A lower PPL alone does not guarantee full credit. Meaningful attempts that do not improve PPL will also be considered.

| Run | Method / change | Peak LR | Dropout | Norm | Position | MLP | Heads | Validation PPL ↓ | Parameters |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: |
| Baseline | Baseline | 0.0003 | 0.1 | Post | Learned | GELU | 8 | 8.1587 | 4,902,400 |
| 1 | Higher LR | 0.001 | 0.1 | Post | Learned | GELU | 8 | 184.0357 | 4,902,400 |
| 2 | No dropout | 0.0003 | 0 | Post | Learned | GELU | 8 | 7.5180 | 4,902,400 |
| 3 | Pre-Norm | 0.0003 | 0.1 | Pre | Learned | GELU | 8 | 6.8717 | 4,902,912 |
| 4 | Pre-Norm + no dropout | 0.0003 | 0 | Pre | Learned | GELU | 8 | 6.1280 | 4,902,912 |
| 5 | Combined, low LR | 0.00015 | 0 | Pre | Learned | GELU | 8 | 7.0995 | 4,902,912 |
| 6 | Combined, mid LR | 0.0005 | 0 | Pre | Learned | GELU | 8 | 5.6090 | 4,902,912 |
| 7 | Combined, higher LR | 0.0007 | 0 | Pre | Learned | GELU | 8 | 5.4005 | 4,902,912 |
| 8 | Combined, LR 0.001 | 0.001 | 0 | Pre | Learned | GELU | 8 | 5.2878 | 4,902,912 |
| 9 | Combined, LR 0.0015 | 0.0015 | 0 | Pre | Learned | GELU | 8 | 5.1495 | 4,902,912 |
| 10 | Combined, LR 0.002 | 0.002 | 0 | Pre | Learned | GELU | 8 | 5.1244 | 4,902,912 |
| 11 | Pre-Norm, LR 0.001 | 0.001 | 0.1 | Pre | Learned | GELU | 8 | 5.6231 | 4,902,912 |
| 12 | RoPE | 0.002 | 0 | Pre | RoPE | GELU | 8 | 5.0207 | 4,870,144 |
| 13 | SwiGLU | 0.002 | 0 | Pre | Learned | SwiGLU | 8 | 5.0918 | 4,901,880 |
| 14 | 4 heads | 0.002 | 0 | Pre | Learned | GELU | 4 | 5.2043 | 4,902,912 |
| 15 | 16 heads | 0.002 | 0 | Pre | Learned | GELU | 16 | 5.1762 | 4,902,912 |
| 16 | All selected changes | 0.002 | 0 | Pre | RoPE | SwiGLU | 8 | 5.0080 | 4,869,112 |

All runs used the official BPE-512 TinyStories data, 128-token context, seed 2026, batch size 16, 5,000 steps, AdamW, and the supplied warmup/cosine schedule. The highest learning rate reported is the peak LR. The best refined model reduced validation PPL by 38.62% relative to the baseline while using 0.68% fewer parameters. Optional model selection is based on validation PPL; no final-model test score is reported here. The baseline test score is reported above.

### Reproduction commands for Problem 3

Each command below uses the module and output directory from the reported run. Training refuses nonempty output directories: to reproduce after cloning a repository containing saved checkpoints, replace the `--out` path with a fresh directory (e.g. `runs/repro/exp1_lr`). Run from the repository root with the CUDA-enabled Python environment. On the RTX 4060 Laptop GPU, the installed versions were PyTorch 2.6.0+cu118 and NumPy 1.26.4.

```bash
python train.py --module model_refined --out runs/exp1_lr --device cuda:0 --lr 0.001
python train.py --module model_refined_dropout --out runs/exp2_dropout --device cuda:0 --lr 0.0003
python train.py --module model_refined_prenorm --out runs/exp3_prenorm --device cuda:0 --lr 0.0003
python train.py --module model_refined_combined --out runs/exp4_combined --device cuda:0 --lr 0.0003
python train.py --module model_refined_combined --out runs/exp5_low_lr --device cuda:0 --lr 0.00015
python train.py --module model_refined_combined --out runs/exp6_mid_lr --device cuda:0 --lr 0.0005
python train.py --module model_refined_combined --out runs/exp7_high_lr --device cuda:0 --lr 0.0007
python train.py --module model_refined_combined --out runs/exp8_max_lr --device cuda:0 --lr 0.001
python train.py --module model_refined_combined --out runs/exp9_lr_15 --device cuda:0 --lr 0.0015
python train.py --module model_refined_combined --out runs/exp10_lr_20 --device cuda:0 --lr 0.002
python train.py --module model_refined_prenorm --out runs/exp11_prenorm_high_lr --device cuda:0 --lr 0.001
python train.py --module model_refined_rope --out runs/exp12_rope --device cuda:0 --lr 0.002
python train.py --module model_refined_swiglu --out runs/exp13_swiglu --device cuda:0 --lr 0.002
python train.py --module model_refined_heads4 --out runs/exp14_heads4 --device cuda:0 --lr 0.002
python train.py --module model_refined_heads16 --out runs/exp15_heads16 --device cuda:0 --lr 0.002
python train.py --module model_refined_final --out runs/exp16_final --device cuda:0 --lr 0.002
python evaluate.py --checkpoint runs/exp16_final/best.pt --split val
python sample.py --checkpoint runs/exp16_final/best.pt --prompt "Once upon a time"
python sample.py --checkpoint runs/exp16_final/best.pt --prompt "Once upon a time" --temperature 0.5
```

For the baseline training command above, likewise use a fresh output directory when reproducing a saved run. The official tests passed 8/8. See the report for methods, observations, and references.

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
