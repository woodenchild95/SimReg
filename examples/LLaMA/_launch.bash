# Sourced by the four train_simreg_*.sh presets. Paths are relative to the
# directory where the launcher is invoked, even when the repo is elsewhere.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

fail() { printf 'SimReg: %s\n' "$*" >&2; exit 2; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: bash %s [temperature [coefficient]]\n' "$0"
    printf 'Set TOKENIZER_PATH, DATA_PATH (mmap prefix), OUTPUT_DIR. Use DRY_RUN=1 to preview.\n'
    exit 0
fi
(( $# <= 2 )) || fail 'Expected [temperature [coefficient]]. See README.md.'
tau=${1:-${SIM_TEMPERATURE:-0.01}}
coef=${2:-${SIM_REGCOEF:-$DEFAULT_COEF}}
TOKENIZER_PATH=${TOKENIZER_PATH:-pathtotokenizer}
DATA_PATH=${DATA_PATH:-pathtodataset/train_text_document}
OUTPUT_DIR=${OUTPUT_DIR:-pathtooutput}

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
MASTER_PORT=${MASTER_PORT:-29500}
if [[ $NNODES != 1 ]]; then
    [[ -n ${MASTER_ADDR:-} && -n ${NODE_RANK:-} ]] || fail 'Multi-node runs require MASTER_ADDR and NODE_RANK on each node.'
fi
MASTER_ADDR=${MASTER_ADDR:-localhost}
NODE_RANK=${NODE_RANK:-0}
TRAIN_ITERS=${TRAIN_ITERS:-12500}
WARMUP_ITERS=${WARMUP_ITERS:-2000}
EVAL_ITERS=${EVAL_ITERS:-10}
EVAL_INTERVAL=${EVAL_INTERVAL:-100}
LOG_INTERVAL=${LOG_INTERVAL:-1}
SEED=${SEED:-1234}
DRY_RUN=${DRY_RUN:-0}
RESUME=${RESUME:-0}
USE_FLASH_ATTN=${USE_FLASH_ATTN:-1}
USE_WANDB=${USE_WANDB:-0}

for name in GPUS_PER_NODE NNODES MASTER_PORT MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE \
            TRAIN_ITERS SAVE_INTERVAL EVAL_INTERVAL LOG_INTERVAL SEED; do
    [[ ${!name} =~ ^[1-9][0-9]{0,8}$ ]] || fail "$name must be a positive integer."
done
for name in NODE_RANK WARMUP_ITERS EVAL_ITERS; do
    [[ ${!name} =~ ^(0|[1-9][0-9]{0,8})$ ]] || fail "$name must be a nonnegative integer."
done
for name in DRY_RUN RESUME USE_FLASH_ATTN USE_WANDB; do
    [[ ${!name} == 0 || ${!name} == 1 ]] || fail "$name must be 0 or 1."
done
(( NODE_RANK < NNODES )) || fail 'NODE_RANK must be in [0, NNODES).'
(( MASTER_PORT <= 65535 )) || fail 'Invalid MASTER_PORT.'
(( WARMUP_ITERS < TRAIN_ITERS )) || fail 'WARMUP_ITERS must be smaller than TRAIN_ITERS.'
world_size=$((GPUS_PER_NODE * NNODES))
(( GLOBAL_BATCH_SIZE % (MICRO_BATCH_SIZE * world_size) == 0 )) ||
    fail "GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE × world size ($MICRO_BATCH_SIZE × $world_size)."
[[ $DATA_PATH != *.bin && $DATA_PATH != *.idx ]] || fail 'Use a DATA_PATH prefix without .bin or .idx.'
# Validate before using either parameter in a path or a launch command.
number='^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$'
[[ $tau =~ $number && $coef =~ $number ]] || fail 'Expected a positive temperature and nonnegative coefficient.'
awk -v t="$tau" -v c="$coef" 'BEGIN {exit !(t+0>0 && t+0<=3.4e38 && t+0>=1.18e-38 && c+0>=0 && c+0<=3.4e38)}' ||
    fail 'Temperature must be positive and both parameters must be in float32 range.'

RUN_NAME=${RUN_NAME:-simreg_${MODEL_SIZE}_tau${tau}_lambda${coef}_seed${SEED}}
[[ $RUN_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_.+-]*$ ]] || fail 'RUN_NAME must be a single safe directory name.'
run_dir="$OUTPUT_DIR/$RUN_NAME"
ckpt_dir="$run_dir/checkpoints"
tb_dir="$run_dir/tensorboard"
tracker="$ckpt_dir/latest_checkpointed_iteration.txt"

cmd=(torchrun --nproc_per_node "$GPUS_PER_NODE" --nnodes "$NNODES"
    --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT"
    "$repo_root/pretrain_llama.py"
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
    --num-layers "$NUM_LAYERS" --hidden-size "$HIDDEN_SIZE"
    --num-attention-heads "$NUM_HEADS" --ffn-hidden-size "$FFN_SIZE"
    --seq-length 2048 --max-position-embeddings 2048
    --no-position-embedding --use-rotary-position-embeddings
    --swiglu --disable-bias-linear --RMSNorm --layernorm-epsilon 1e-6
    --attention-dropout 0 --hidden-dropout 0 --causal-lm
    --tokenizer-type PretrainedFromHF --tokenizer-name-or-path "$TOKENIZER_PATH"
    --make-vocab-size-divisible-by 1
    --data-impl mmap --data-path "$DATA_PATH" --split "98,2,0" --dataloader-type cyclic
    --seed "$SEED" --init-method-std 0.01
    --micro-batch-size "$MICRO_BATCH_SIZE" --global-batch-size "$GLOBAL_BATCH_SIZE"
    --train-iters "$TRAIN_ITERS" --lr-warmup-iters "$WARMUP_ITERS"
    --lr "$LR" --min-lr "$MIN_LR" --lr-decay-style cosine
    --override-opt_param-scheduler --optimizer adam
    --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1
    --clip-grad 1.0 --clip-mode AdaGC --clip-ratio 1.04 --clip-beta 0.99
    --bf16 --no-gradient-accumulation-fusion --recompute-granularity selective
    --no-masked-softmax-fusion
    --sim-temperature "$tau" --sim-regcoef "$coef"
    --eval-interval "$EVAL_INTERVAL" --eval-iters "$EVAL_ITERS"
    --save "$ckpt_dir" --save-interval "$SAVE_INTERVAL"
    --log-interval "$LOG_INTERVAL" --job-name "$RUN_NAME"
    --tensorboard-dir "$tb_dir" --tensorboard-queue-size 1000
    --log-timers-to-tensorboard --log-batch-size-to-tensorboard --log-validation-ppl-to-tensorboard)
# Stop after the last scheduled validation and save, avoiding a duplicate final pass.
if (( TRAIN_ITERS % EVAL_INTERVAL == 0 && TRAIN_ITERS % SAVE_INTERVAL == 0 )); then
    cmd+=(--exit-interval "$TRAIN_ITERS")
fi
if (( DISTRIBUTED_OPTIMIZER )); then cmd+=(--use-distributed-optimizer --reduce-bucket-size 2e8); fi
if (( USE_FLASH_ATTN )); then cmd+=(--use-flash-attn); fi
if (( USE_WANDB )); then
    export WANDB_DISABLE_CODE=true WANDB_DISABLE_GIT=true WANDB_CONSOLE=off
    cmd+=(--use-wandb)
fi
if (( RESUME )); then cmd+=(--load "$ckpt_dir" --exit-on-missing-checkpoint); fi
if (( DRY_RUN )); then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

command -v torchrun >/dev/null || fail 'torchrun not found in the active environment.'
[[ -d $TOKENIZER_PATH && $TOKENIZER_PATH != pathtotokenizer ]] || fail 'Set TOKENIZER_PATH to your local Hugging Face tokenizer directory.'
[[ -r $DATA_PATH.bin && -s $DATA_PATH.bin && -r $DATA_PATH.idx && -s $DATA_PATH.idx ]] ||
    fail 'Set DATA_PATH to an existing, nonempty .bin/.idx pair without its suffix.'
[[ $OUTPUT_DIR != pathtooutput ]] || fail 'Set OUTPUT_DIR to your training output directory.'
if (( RESUME )); then
    [[ -s $tracker ]] || fail 'RESUME=1 requires an existing checkpoint tracker in this run.'
elif [[ -e $tracker ]]; then
    fail 'This run already has a checkpoint. Set RESUME=1 or choose a new RUN_NAME.'
fi
mkdir -p -- "$tb_dir" "$ckpt_dir"
export CUDA_DEVICE_MAX_CONNECTIONS=1 HF_HUB_OFFLINE=1
"${cmd[@]}" 2>&1 | tee -a "$run_dir/node_${NODE_RANK}.log"
