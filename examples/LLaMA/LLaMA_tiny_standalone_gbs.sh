#!/bin/bash

# Single-node launching
# follow the LLaMA_13_standalone.sh to build LLaMA_tiny_standalone.sh
# which is a tiny version of LLaMA with 341M params.

# Change for multinode configuration
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-6000}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TP_SIZE=1
PP_SIZE=1
MICRO_BATCH_SIZE=16
# The int is the number of micro steps of gradient accumulation
# GLOBAL_BATCH_SIZE=$((($WORLD_SIZE * $MICRO_BATCH_SIZE) / ($TP_SIZE * $PP_SIZE) * 128))

# clip_mode choices=['GlobalGC', 'ClipByValue', 'AdaGC-Shard', 'AdaGC-Global', 'AdaGC']

EXP_NAME=baseline_gbs_512_lr_3e-4
# EXP_NAME=baseline_gbs_512_lr_3e-4_grad_comp_max
# EXP_NAME=baseline_gbs_512_lr_3e-4_grad_comp_mean
# EXP_NAME=baseline_gbs_512_lr_3e-4_grad_comp_random_update_w_old_moment
# EXP_NAME=baseline_gbs_2048_lr_6e-4
# EXP_NAME=baseline_gbs_4096_lr_8.5e-4
# EXP_NAME=baseline_gbs_8192_lr_1.2e-3
# default: beta = 0.99, clip_ratio = 1.03
# EXP_NAME=adagc_1p03_gbs_512_lr_3e-4
# EXP_NAME=adagc_1p03_gbs_512_lr_3e-4_beta_0p9
# EXP_NAME=adagc_1p03_gbs_512_lr_3e-4_beta_0p95
# EXP_NAME=adagc_1p03_gbs_512_lr_3e-4_beta_0p98
# EXP_NAME=adagc_1p03_gbs_512_lr_3e-4_beta_0p999
# EXP_NAME=adagc_1p03_gbs_2048_lr_6e-4
# EXP_NAME=adagc_1p03_gbs_4096_lr_8.5e-4
# EXP_NAME=adagc_1p03_gbs_8192_lr_1.2e-3
# EXP_NAME=adagc_1p01_gbs_512_lr_3e-4
# EXP_NAME=adagc_1p05_gbs_512_lr_3e-4
# EXP_NAME=adagc_1p10_gbs_512_lr_3e-4


if [ "$EXP_NAME" = "baseline_gbs_512_lr_3e-4" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC 
    "
elif [ "$EXP_NAME" = "baseline_gbs_512_lr_3e-4_grad_comp_max" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC \
        --use-grad-compression \
        --grad-compression-mode max
    "
elif [ "$EXP_NAME" = "baseline_gbs_512_lr_3e-4_grad_comp_random_update_w_old_moment" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC \
        --use-grad-compression-v2 
    "
elif [ "$EXP_NAME" = "baseline_gbs_512_lr_3e-4_grad_comp_mean" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC \
        --use-grad-compression \
        --grad-compression-mode mean
    "
elif [ "$EXP_NAME" = "baseline_gbs_2048_lr_6e-4" ]; then
    EXP_ARGS="
        --global-batch-size 2048 \
        --train-iters 250000 \
        --exit-interval 9000 \
        --lr-warmup-iters 2000 \
        --lr 6.0e-4 \
        --min-lr 6.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC
    "
elif [ "$EXP_NAME" = "baseline_gbs_4096_lr_8.5e-4" ]; then
    EXP_ARGS="
        --global-batch-size 4096 \
        --train-iters 125000 \
        --exit-interval 4500 \
        --lr-warmup-iters 1000 \
        --lr 8.5e-4 \
        --min-lr 8.5e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC
    "
elif [ "$EXP_NAME" = "baseline_gbs_8192_lr_1.2e-3" ]; then
    EXP_ARGS="
        --global-batch-size 8192 \
        --train-iters 62500 \
        --exit-interval 2250 \
        --lr-warmup-iters 500 \
        --lr 1.2e-3 \
        --min-lr 1.2e-4 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode GlobalGC
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_512_lr_3e-4" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 60 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03 \
        --clip-beta 0.99
    "
elif [ "$EXP_NAME" = "adagc_1p01_gbs_512_lr_3e-4" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.01 \
        --clip-beta 0.99
    "
elif [ "$EXP_NAME" = "adagc_1p05_gbs_512_lr_3e-4" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.05 \
        --clip-beta 0.99
    "
elif [ "$EXP_NAME" = "adagc_1p10_gbs_512_lr_3e-4" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.10 \
        --clip-beta 0.99
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_512_lr_3e-4_beta_0p9" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03 \
        --clip-beta 0.9
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_512_lr_3e-4_beta_0p95" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03 \
        --clip-beta 0.95
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_512_lr_3e-4_beta_0p98" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03 \
        --clip-beta 0.98
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_512_lr_3e-4_beta_0p999" ]; then
    EXP_ARGS="
        --global-batch-size 512 \
        --train-iters 1000000 \
        --exit-interval 36000 \
        --lr-warmup-iters 2000 \
        --lr 3.0e-4 \
        --min-lr 3.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03 \
        --clip-beta 0.999
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_2048_lr_6e-4" ]; then
    EXP_ARGS="
        --global-batch-size 2048 \
        --train-iters 250000 \
        --exit-interval 9000 \
        --lr-warmup-iters 2000 \
        --lr 6.0e-4 \
        --min-lr 6.0e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_4096_lr_8.5e-4" ]; then
    EXP_ARGS="
        --global-batch-size 4096 \
        --train-iters 125000 \
        --exit-interval 4500 \
        --lr-warmup-iters 1000 \
        --lr 8.5e-4 \
        --min-lr 8.5e-5 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03
    "
elif [ "$EXP_NAME" = "adagc_1p03_gbs_8192_lr_1.2e-3" ]; then
    EXP_ARGS="
        --global-batch-size 8192 \
        --train-iters 62500 \
        --exit-interval 2250 \
        --lr-warmup-iters 500 \
        --lr 1.2e-3 \
        --min-lr 1.2e-4 \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --clip-mode AdaGC \
        --clip-ratio 1.03
    "
else
    echo "Unknown EXP_NAME: $EXP_NAME"
    exit 1
fi

ROOT_DIR=./
OUTPUT_DIR="${OUTPUT_DIR:-pathtooutput}"
RUN_DIR="$OUTPUT_DIR/llama_tiny_standalone_gbs_$EXP_NAME"
LOAD_CHECKPOINT_PATH="${LOAD_CHECKPOINT_PATH:-$RUN_DIR/checkpoints}"
SAVE_CHECKPOINT_PATH="${SAVE_CHECKPOINT_PATH:-$RUN_DIR/checkpoints}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-$RUN_DIR/tensorboard}"
TOKENIZER_PATH="${TOKENIZER_PATH:-pathtotokenizer}"
# DATASET="data/llama-7b/meg-llama-oscar-1GB_text_document"
# DATASET="data/llama-7b/meg-llama-7b-c4-en-train_text_document"
DATASET="${DATA_PATH:-pathtodataset/train_text_document}"

mkdir -p $TENSORBOARD_DIR

EVAL_ITERS=10
EVAL_INTERVAL=100
SAVE_INTERVAL=1000
LOG_INTERVAL=1

# Adjust the `--init-method-std` according to `--hidden-size` for scaled init in 'Spike no More'.
INIT_METHOD_STD=0.01   # default: 0.01

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# Setting --tensorboard-queue-size to 1 significantly slows down the training
options=" \
    --sequence-parallel \
        --tensor-model-parallel-size ${TP_SIZE} \
        --pipeline-model-parallel-size ${PP_SIZE} \
    --num-layers 24 \
        --hidden-size 1024 \
        --num-attention-heads 16 \
        --seq-length 2048 \
        --max-position-embeddings 2048 \
        --no-position-embedding \
        --use-rotary-position-embeddings \
        --swiglu \
        --ffn-hidden-size 2371 \
        --disable-bias-linear \
        --RMSNorm \
        --attention-dropout 0 \
        --hidden-dropout 0 \
        --layernorm-epsilon 1e-6 \
        --causal-lm \
    --tokenizer-type PretrainedFromHF \
        --tokenizer-name-or-path $TOKENIZER_PATH \
        --make-vocab-size-divisible-by 1 \
    --init-method-std $INIT_METHOD_STD \
    --micro-batch-size ${MICRO_BATCH_SIZE} \
    --override-opt_param-scheduler \
    --lr-decay-style cosine \
        --no-gradient-accumulation-fusion \
    --dataloader-type cyclic \
        --data-impl mmap \
        --data-path ${DATASET} \
        --split 98,2,0 \
    --eval-interval ${EVAL_INTERVAL} \
        --eval-iters ${EVAL_ITERS} \
    --save-interval ${SAVE_INTERVAL} \
        --save ${SAVE_CHECKPOINT_PATH} \
    --load ${LOAD_CHECKPOINT_PATH} \
    --log-interval ${LOG_INTERVAL} \
    --tensorboard-dir ${TENSORBOARD_DIR} \
        --tensorboard-queue-size 1000 \
        --log-timers-to-tensorboard \
        --log-batch-size-to-tensorboard \
        --log-validation-ppl-to-tensorboard \
    --bf16 \
    --use-flash-attn \
    "

torchrun $DISTRIBUTED_ARGS pretrain_llama.py ${EXP_ARGS} ${options} | tee -a ${TENSORBOARD_DIR}/output.log
