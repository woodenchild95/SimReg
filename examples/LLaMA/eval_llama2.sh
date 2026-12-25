#!/bin/bash

# # WikiText

# # 单GPU评估
# # 加载本地模型
# lm_eval --model hf \
#     --model_args pretrained=./openbuddy-llama2-13b-v11.1-bf16 \
#     --tasks wikitext \
#     --batch_size 8 \
#     --output_path ./eval_out/openbuddy13b \
#     --use_cache ./eval_cache

# # 使用accelerate启动器，这支持多GPU
# accelerate launch -m lm_eval --model hf \
#     --model_args pretrained=./openbuddy-llama2-13b-v11.1-bf16 \
#     --tasks wikitext \
#     --batch_size auto:4 \
#     --output_path ./eval_out/openbuddy13b \
#     --use_cache ./eval_cache

# # Lambada

# # 单GPU评估
# # 加载本地模型
# lm_eval --model hf \
#     --model_args pretrained=./openbuddy-llama2-13b-v11.1-bf16 \
#     --tasks lambada_openai \
#     --batch_size 8 \
#     --output_path ./eval_out/openbuddy13b \
#     --use_cache ./eval_cache

# # 使用accelerate启动器，这支持多GPU
# accelerate launch -m lm_eval --model hf \
#     --model_args pretrained=./openbuddy-llama2-13b-v11.1-bf16 \
#     --tasks lambada_openai \
#     --batch_size auto:4 \
#     --output_path ./eval_out/openbuddy13b \
#     --use_cache ./eval_cache

# 使用 accelerate 启动器，支持多GPU
# 评价指标与数据集的设置与WeSaR方法相同
# model_args中指定HuggingFace格式的模型权重路径 e.g. pretrained=pathtocheckpoint

# Pass one or more local Hugging Face checkpoint directories as arguments.
CHECKPOINT_PATHS=("$@")
if (( ${#CHECKPOINT_PATHS[@]} == 0 )); then
    CHECKPOINT_PATHS=("${HF_CKPT_PATH:-pathtocheckpoint}")
fi
EVAL_ROOT="${OUTPUT_DIR:-pathtooutput}/eval"

export NCCL_P2P_DISABLE=1

DATASET=super_glue
#NUM_SHOTS="0"
NUM_SHOTS="2"
#TASK=boolq,cb,copa,multirc,record,rte,wic,wsc
TASK=arc_easy,arc_challenge,openbookqa,boolq,hellaswag,piqa,winogrande,mmlu,sciq
#TASK=arc_easy,arc_challenge,openbookqa,boolq,hellaswag,piqa,winogrande,mmlu,sciq,cb,copa,multirc,record,rte,wic,wsc
#        --batch_size auto \
#        --batch_size 4 \

# Iterate over the checkpoint paths
for HF_CKPT_PATH in "${CHECKPOINT_PATHS[@]}"; do
    CKPT_NAME=${HF_CKPT_PATH##*/}
    OUTPUT_DIR="${EVAL_ROOT}/${DATASET}/${CKPT_NAME}"

    mkdir -p "${OUTPUT_DIR}"

    for NUM_SHOT in ${NUM_SHOTS}; do
        #lm_eval --model sglang \
        #    --model_args pretrained=${HF_CKPT_PATH},dp_size=1,tp_size=1,dtype=auto \
        accelerate launch -m lm_eval --model hf \
            --model_args "pretrained=${HF_CKPT_PATH}" \
            --tasks ${TASK} \
            --batch_size auto \
            --device cuda \
            --output_path "${OUTPUT_DIR}"  \
            --log_samples \
            --num_fewshot $NUM_SHOT \
            --trust_remote_code \
            --use_cache "${OUTPUT_DIR}/eval_cache_${NUM_SHOT}"
    done
done

#CHECKPOINT_PATHS=("pathtocheckpoint")

#export CUDA_VISIBLE_DEVICES=1
#export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
#PARALLELIZE=",dtype=bfloat16,tensor_parallel_size=1,data_parallel_size=1,gpu_memory_utilization=0.8,max_model_len=2048"
## Iterate over the checkpoint paths
#for HF_CKPT_PATH in "${CHECKPOINT_PATHS[@]}"; do
#    CKPT_NAME=${HF_CKPT_PATH##*/}
#    OUTPUT_DIR="${EVAL_ROOT}/${DATASET}/${CKPT_NAME}"
#
#    mkdir -p "${OUTPUT_DIR}"
#
#    for NUM_SHOT in ${NUM_SHOTS}; do
#        lm_eval --model vllm \
#            --model_args pretrained=${HF_CKPT_PATH}${PARALLELIZE} \
#            --tasks ${TASK} \
#            --batch_size auto \
#            --output_path "${OUTPUT_DIR}"  \
#            --log_samples \
#            --num_fewshot $NUM_SHOT \
#            --trust_remote_code \
#            --use_cache "${OUTPUT_DIR}/eval_cache_${NUM_SHOT}"
#    done
#done

# # 单卡
# # 代理环境变量
# export CUDA_VISIBLE_DEVICES=0

# HF_CKPT_PATH=pathtocheckpoint
# CKPT_NAME=${HF_CKPT_PATH##*/}
# DATASET=super_glue

# mkdir -p ./eval_out/${DATASET}/${CKPT_NAME}

# lm_eval --model hf \
#     --model_args "pretrained=${HF_CKPT_PATH}" \
#     --device cuda:0 \
#     --tasks boolq,cb,copa,multirc,record,rte,wic,wsc \
#     --batch_size auto \
#     --output_path ./eval_out/${DATASET}/${CKPT_NAME} \
#     --log_samples \
#     --num_fewshot 0 \
#     --use_cache ./eval_out/${DATASET}/eval_cache
