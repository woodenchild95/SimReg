# python tools/checkpoint_conversion/llama_checkpoint_conversion.py \
# --convert_checkpoint_from_megatron_to_transformers \
# --load_path "PATH_TO_CHECKPOINT_GENERATED_BY_THIS_REPO" \
# --save_path "PATH_TO_SAVE_CONVERTED_CHECKPOINT" \
# --target_params_dtype "fp16" \
# --make_vocab_size_divisible_by 1 \
# --print-checkpoint-structure \
# --megatron-path "PATH_TO_MEGATRON_SOURCE_CODE"


#python tools/checkpoint_conversion/llama_checkpoint_conversion.py \
#--convert_checkpoint_from_megatron_to_transformers \
#--load_path  checkpoints/llama_1.3b_standalone_baseline \
#--save_path checkpoints/llama_1.3b_standalone_baseline_hf \
#--print-checkpoint-structure \
#--megatron-path ./

dst_dir="$1"
src_dir="$2"
model_config=""
if [ "$#" -eq 3 ] ; then
  model_config="$3"
fi

echo "Convert ckpt from $src_dir -> $dst_dir"

python tools/checkpoint_conversion/llama_checkpoint_conversion.py \
--convert_checkpoint_from_megatron_to_transformers \
--load_path  $src_dir \
--save_path $dst_dir $model_config \
--print-checkpoint-structure \
--megatron-path ./
