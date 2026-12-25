#!/bin/bash

# llama-2 70b pretraining script reference to 
# https://github.com/rioyokotalab/Megatron-Llama2/blob/main/scripts/abci/Llama-2-70b/32node/llama-2-70b-base-dp4-tp8-pp8.sh

# Change for multinode configuration
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-12345}"
NNODES="${NNODES:-64}"
NODE_RANK="${NODE_RANK:-0}"
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TP_SIZE=8
PP_SIZE=8
MICRO_BATCH_SIZE=1
# The int (e.g. 8) is the number of micro steps of gradient accumulation
# GLOBAL_BATCH_SIZE=$((($WORLD_SIZE * $MICRO_BATCH_SIZE) / ($TP_SIZE * $PP_SIZE) * 8))
GLOBAL_BATCH_SIZE=1024

JOB_NAME="LLaMA_tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gpus${WORLD_SIZE}"

# clip_mode choices=['GlobalGC', 'ClipByValue', 'AdaGC-Shard', 'AdaGC-Global', 'AdaGC']


EXP_NAME=baseline_70b
# EXP_NAME=adagc_70b
# NOTE:
# llama-2 70b baseline follows the official implementation: 
# lr=1.5e-4, min_lr=1.5e-5, adam-beta1=0.9, adam-beta2=0.95, adam-eps=1e-5, 
# cosine lr schedule, warmup_steps=2000, weight decay=0.1, clip-grad=1.0, 
# 4M tokens per batch, 2T tokens in total,
# Group Query Attention, 8 query groups

# Other model scales (e.g. tiny, 1.3b, 7b, 13b that without GQA):
# EXP_NAME=baseline
# EXP_NAME=adagc_shard
# EXP_NAME=adagc
# EXP_NAME=scaled_embed
# EXP_NAME=stableadamw
# EXP_NAME=adamw_agc
# EXP_NAME=lamb
# EXP_NAME=lion
# EXP_NAME=lion-w-gc
# EXP_NAME=adagc_w_scaled_embed
# EXP_NAME=spam
# Adjust the `--init-method-std` according to `--hidden-size` for scaled init in 'Spike no More'.
INIT_METHOD_STD=0.02   # default: 0.01. And 0.02 for llama-2 70b (HuggingFace)


if [ "$EXP_NAME" = "baseline" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode GlobalGC"
elif [ "$EXP_NAME" = "adagc_shard" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode AdaGC-Shard --clip-ratio 1.03"
elif [ "$EXP_NAME" = "adagc_w_scaled_embed" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode AdaGC --clip-ratio 1.03 --scaled_embed"
elif [ "$EXP_NAME" = "adagc" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode AdaGC --clip-ratio 1.03"
elif [ "$EXP_NAME" = "scaled_embed" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode GlobalGC --scaled_embed"
elif [ "$EXP_NAME" = "stableadamw" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 0 --optimizer stableadamw"
elif [ "$EXP_NAME" = "adamw_agc" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 0 --optimizer adamw_agc"
elif [ "$EXP_NAME" = "lamb" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 0 --optimizer lamb"
elif [ "$EXP_NAME" = "lion" ]; then
    EXP_ARGS="--lr 3.0e-5 --min-lr 3.0e-6 --adam-beta1 0.9 --adam-beta2 0.99 --weight-decay 1.0 --clip-grad 0 --optimizer lion"
elif [ "$EXP_NAME" = "lion-w-gc" ]; then
    EXP_ARGS="--lr 3.0e-5 --min-lr 3.0e-6 --adam-beta1 0.9 --adam-beta2 0.99 --weight-decay 1.0 --clip-grad 1.0 --clip-mode GlobalGC --optimizer lion"
elif [ "$EXP_NAME" = "spam" ]; then
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 0 --optimizer spam"
elif [ "$EXP_NAME" = "wesar" ]; then
    INIT_METHOD_STD=0.00632455532   # default: 0.01
    EXP_ARGS="--lr 3.0e-4 --min-lr 3.0e-5 --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode GlobalGC --use_wesar"
elif [ "$EXP_NAME" = "baseline_70b" ]; then
    EXP_ARGS="--lr 1.5e-4 --min-lr 1.5e-5 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-5 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode GlobalGC --group-query-attention --num-query-groups 8"
elif [ "$EXP_NAME" = "adagc_70b" ]; then
    EXP_ARGS="--lr 1.5e-4 --min-lr 1.5e-5 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-5 --weight-decay 0.1 --use-distributed-optimizer --clip-grad 1.0 --clip-mode AdaGC --group-query-attention --num-query-groups 8"
else
    echo "Unknown EXP_NAME: $EXP_NAME"
    exit 1
fi

ROOT_DIR=./
OUTPUT_DIR="${OUTPUT_DIR:-pathtooutput}"
RUN_DIR="$OUTPUT_DIR/llama_70b_dp8_tp8_pp8_$EXP_NAME"
LOAD_CHECKPOINT_PATH="${LOAD_CHECKPOINT_PATH:-$RUN_DIR/checkpoints}"
SAVE_CHECKPOINT_PATH="${SAVE_CHECKPOINT_PATH:-$RUN_DIR/checkpoints}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-$RUN_DIR/tensorboard}"
TOKENIZER_PATH="${TOKENIZER_PATH:-pathtotokenizer}"
DATASET="${DATA_PATH:-pathtodataset/train_text_document}"

mkdir -p $TENSORBOARD_DIR

# 9000 step stop

TRAIN_ITERS=500000     # e.g. llama-2: 2T tokens / 4M tokens_per_batch = 500000 steps
EXIT_ITERS=9000        # 4M tokens_per_batch * 9000 steps = 36B tokens
EVAL_ITERS=10
EVAL_INTERVAL=100
SAVE_INTERVAL=1000
LOG_INTERVAL=1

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
    --num-layers 80 \
        --hidden-size 8192 \
        --num-attention-heads 64 \
        --seq-length 4096 \
        --max-position-embeddings 4096 \
        --no-position-embedding \
        --use-rotary-position-embeddings \
        --swiglu \
        --ffn-hidden-size 28672 \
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
        --global-batch-size ${GLOBAL_BATCH_SIZE} \
    --train-iters ${TRAIN_ITERS} \
    --exit-interval ${EXIT_ITERS} \
    --lr-warmup-iters 2000 \
    --override-opt_param-scheduler \
    --lr-decay-style cosine \
        --reduce-bucket-size=2e8 \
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
    --job-name ${JOB_NAME} \
    --bf16 \
    --recompute-activations \
        --recompute-granularity selective \
    --use-flash-attn
    "

torchrun $DISTRIBUTED_ARGS pretrain_llama.py ${EXP_ARGS} ${options} | tee -a ${TENSORBOARD_DIR}/${JOB_NAME}.log
