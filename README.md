# SimReg for LLaMA Pretraining

This repository builds on Megatron-LLaMA to pretrain 350M, 1.3B, 3B, and 7B LLaMA models with SimReg.

The four SimReg launchers demonstrate standard data-parallel pretraining with one full model replica per GPU. This demo does not yet support large-scale training with expert parallelism (EP), pipeline parallelism (PP), or tensor parallelism (TP).

## 1. Environment setup

Use Linux with BF16-capable NVIDIA GPUs, Python 3.10, CUDA 12.8 (including `nvcc`), a compatible C++ compiler, and Make. Run the following commands from the repository root to install PyTorch 2.7.1 and build NVIDIA Apex and the Megatron data helpers.

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

git clone https://github.com/NVIDIA/apex.git ../apex
APEX_CPP_EXT=1 APEX_CUDA_EXT=1 python -m pip install -v --no-build-isolation ../apex

make -C megatron/data
```

The launchers enable FlashAttention by default and require its 1.x API. Keep `USE_FLASH_ATTN=0` as shown below if you have FlashAttention 2.x or no FlashAttention installation. When resuming training, PyTorch 2.7.1 may reject full Megatron checkpoints in its default weights-only mode.

## 2. Data paths

Replace the three example paths and set the GPU count for your machine.

```bash
export TOKENIZER_PATH="pathtotokenizer"
export DATA_PATH="pathtodataset/train_text_document"
export OUTPUT_DIR="pathtooutput"
export GPUS_PER_NODE=8
export USE_FLASH_ATTN=0
```

| Variable | Value |
|---|---|
| `TOKENIZER_PATH` | Local directory containing the Hugging Face tokenizer used to encode the data. |
| `DATA_PATH` | Shared filename prefix of the Megatron mmap files. Omit the `.bin` and `.idx` extensions. |
| `OUTPUT_DIR` | Parent directory for checkpoints and logs. |
| `GPUS_PER_NODE` | Number of GPUs to use on each node. |

## 3. Pretraining

Run one of the following commands from the repository root. The first argument sets the temperature $\tau$ (`--sim-temperature`) and the second sets the regularization weight $\lambda$ (`--sim-regcoef`). Set $\lambda=0$ for a cross-entropy-only objective.

### LLaMA-350M

```bash
bash examples/LLaMA/train_simreg_350m.sh 0.01 10
```

### LLaMA-1.3B

```bash
bash examples/LLaMA/train_simreg_1.3b.sh 0.01 10
```

### LLaMA-3B

```bash
bash examples/LLaMA/train_simreg_3b.sh 0.01 20
```

### LLaMA-7B

```bash
bash examples/LLaMA/train_simreg_7b.sh 0.01 20
```

| Model | Layers | Hidden size | Heads | Global batch size | Peak learning rate | τ | λ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 350M | 24 | 1024 | 16 | 512 | 4e-4 | 0.01 | 10 |
| 1.3B | 24 | 2048 | 32 | 2048 | 3e-4 | 0.01 | 10 |
| 3B | 26 | 3072 | 32 | 2048 | 3e-4 | 0.01 | 20 |
| 7B | 32 | 4096 | 32 | 2048 | 3e-4 | 0.01 | 20 |

All four presets use a sequence length of 2,048 and train for 12,500 steps with AdamW and AdaGC. The learning rate increases linearly for 2,000 steps, then follows a cosine decay schedule.

**Other entry points.** The original GPT, BERT, T5, RETRO, ICT, and vision scripts are included for reference. Their `forward_step` functions accept only `data_iterator` and `model`. The shared training loop also passes [`reg_coef`](megatron/training.py#L114) and [`token_idx`](megatron/core/pipeline_parallel/schedules.py#L221), so these scripts require an interface change before they can run.

## 4. SimReg

SimReg uses the final hidden states after RMSNorm and before the language modeling head. It splits each sequence into two contiguous chunks and compares positions within each chunk. For an anchor $i$, the positive set $P_i$ contains all positions with the same next-token target, including $i$ itself.

For hidden states $\mathbf{e}_i$ and $\mathbf{e}_j$, the temperature-scaled cosine similarity is

```math
s_{ij} = \frac{\cos(\mathbf{e}_i, \mathbf{e}_j)}{\tau}.
```

For a chunk $c$ with $n$ positions, the loss is the mean negative log probability assigned to the positive set.

```math
\mathcal{L}_{\mathrm{SR}}^{(c)}
= -\frac{1}{n}\sum_{i=1}^{n}
\log \frac{\sum_{j \in P_i} \exp(s_{ij})}
          {\sum_{j=1}^{n} \exp(s_{ij})}.
```

The implementation averages the two chunk losses equally across the batch to obtain $\mathcal{L}_{\mathrm{SR}}$. The training objective is

```math
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda \mathcal{L}_{\mathrm{SR}}.
```

With 2,048 input tokens, both losses use 2,047 aligned positions. Cross-entropy ignores target ID 0 and averages only nonzero token losses, so BF16 rounding can reduce the denominator. SimReg includes target ID 0.

### Quick guide to understanding and porting SimReg

To port SimReg, pass the final hidden states and aligned next-token labels to [`supcon_batched` in `megatron/model/llama_model.py` (line 157)](megatron/model/llama_model.py#L157) as shown on [line 200](megatron/model/llama_model.py#L200). The model returns cross-entropy and SimReg together on [line 220](megatron/model/llama_model.py#L220). [`megatron/training.py` (line 114)](megatron/training.py#L114) passes the weight $\lambda$ to the training step, and [`pretrain_llama.py` (line 111)](pretrain_llama.py#L111) adds the weighted SimReg loss to cross-entropy.
