#!/bin/bash

set -e
START_TIME=$SECONDS

dst_dir="$1"
src_dir="$2"
model_config=""
if [ "$#" -eq 3 ] ; then
  model_config="$3"
fi
TP=8
PP=4
#MN=llama2-70b         # llama-7b, llama-13b, llama-30b, llama-65b, llama2-7b, llama2-13b, llama2-70b
MN=llama2-7b         # llama-7b, llama-13b, llama-30b, llama-65b, llama2-7b, llama2-13b, llama2-70b
mg2hf=True            # 是否执行mg2hf转换

if [ $mg2hf = true ]; then
    do_options="
                --convert_checkpoint_from_megatron_to_transformers
    "
elif [ $mg2hf = false ]; then
    do_options=""
fi

echo "Convert ckpt from $src_dir -> $dst_dir"

python tools/checkpoint_conversion/hf2megatron.py \
--load_path ${src_dir} \
--save_path ${dst_dir} ${model_config} \
--convert_checkpoint_from_megatron_to_transformers \
--print-checkpoint-structure \
--target_params_dtype fp32 \
--megatron-path ./ \
--target_tensor_model_parallel_size ${TP} \
--target_pipeline_model_parallel_size ${PP} \
--model_name ${MN} \
${do_options}

ELAPSED_TIME=$(($SECONDS - $START_TIME))
echo "$(($ELAPSED_TIME/60)) min $(($ELAPSED_TIME%60)) sec"
