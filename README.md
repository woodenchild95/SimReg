# SimReg for LLaMA Pretraining

This repository was streamlined from our original Megatron-LLaMA-based codebase with the assistance of GPT-6.3, retaining only the components necessary for LLaMA pretraining with SimReg. If you encounter any issues while reproducing our results, please feel free to contact me.

The four launchers use `torchrun` for data-parallel training on one or more nodes. Each GPU holds a full model replica. This demo does not yet support tensor parallelism (TP), pipeline parallelism (PP), or expert parallelism (EP).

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

Replace the three paths. On each node, set `GPUS_PER_NODE` to the number of visible GPUs. Use the same GPU count on every node.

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
| `DATA_PATH` | Common filename prefix of the Megatron mmap files. Omit the `.bin` and `.idx` extensions. |
| `OUTPUT_DIR` | Parent directory for checkpoints and logs. |
| `GPUS_PER_NODE` | Number of GPUs to use on each node. |

## 3. Pretraining

For a single node, run one command from the repository root. The first argument sets the temperature $\tau$ (`--sim-temperature`) and the second sets the regularization weight $\lambda$ (`--sim-regcoef`). Set $\lambda=0$ for a cross-entropy-only objective.

The presets share `examples/LLaMA/_launch.bash`. By default, each run starts from scratch with W&B disabled. Set `RESUME=1` to load an existing checkpoint for the same run. For instance,

### LLaMA-350M

```bash
# Usage: bash <training_script> [temperature] [lambda]
bash examples/LLaMA/train_simreg_350m.sh 0.01 10
```

All four presets use a sequence length of 2,048 and train for 12,500 steps with AdamW and AdaGC. The learning rate increases linearly for 2,000 steps, then follows a cosine decay schedule.

### Multi-node training

Configure the paths on every node. Use identical tokenizers and data. Each node's local rank 0 creates index maps next to `DATA_PATH`. Use a writable local directory on each node. If the data is shared, symlink the `.bin` and `.idx` files into separate local directories and point `DATA_PATH` at the local prefix. For checkpoint recovery, all nodes need access to the same checkpoint files.

Run the same model once on each node. For two nodes with eight GPUs each, replace `node0.example.com` with a reachable address for node 0 and use the same port on both.

```bash
# Run on both nodes
export NNODES=2 GPUS_PER_NODE=8
export MASTER_ADDR=node0.example.com MASTER_PORT=29500

# Run on node 0 only
NODE_RANK=0 bash examples/LLaMA/train_simreg_1.3b.sh 0.01 10

# Run on node 1 only
NODE_RANK=1 bash examples/LLaMA/train_simreg_1.3b.sh 0.01 10
```

For 1.3B, 3B, or 7B on 32 nodes, set `NNODES=32` and assign ranks 0 through 31. The global batch must be divisible by `NNODES × GPUS_PER_NODE × MICRO_BATCH_SIZE`. For 350M on 32 eight-GPU nodes, set `MICRO_BATCH_SIZE=2` to keep the global batch at 512. Use `DRY_RUN=1` to print the command without launching workers.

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

### Quick guide to understanding and porting SimReg

To integrate SimReg into another language model, pass the final hidden states immediately before the LM head, together with the aligned next-token labels, to [`supcon_batched` in `megatron/model/llama_model.py` (line 157)](https://github.com/woodenchild95/SimReg/blob/main/megatron/model/llama_model.py#L157), as demonstrated on [line 200](https://github.com/woodenchild95/SimReg/blob/main/megatron/model/llama_model.py#L200). SimReg uses these labels to construct positive and negative token pairs within each sequence and regularizes their embedding similarities accordingly. The model returns both the cross-entropy loss and the SimReg loss on [line 220](https://github.com/woodenchild95/SimReg/blob/main/megatron/model/llama_model.py#L220). The regularization coefficient `λ` is passed to the training step through [`megatron/training.py` (line 114)](https://github.com/woodenchild95/SimReg/blob/main/megatron/training.py#L114), and the two loss components are combined in [`pretrain_llama.py` (line 111)](https://github.com/woodenchild95/SimReg/blob/main/pretrain_llama.py#L111) to form the final training objective, `loss = cross_entropy_loss + λ * simreg_loss`. SimReg requires only minor modifications to the forward pass and training objective, without introducing additional model parameters or inference overhead.
