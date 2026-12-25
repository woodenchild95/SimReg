#!/bin/bash

# # preprocess the openwebtext dataset

# python ./tools/preprocess_data.py \
#     --input ../downloads/data/scraped_100/train_date.json \
#     --output-prefix ../downloads/data/scraped_100/my-gpt2 \
#     --vocab-file ../downloads/gpt2-vocab.json \
#     --tokenizer-type GPT2BPETokenizer \
#     --merge-file ../downloads/gpt2-merges.txt \
#     --append-eod \
#     --workers 20


# # preprocess the oscar-en-10.jsonl dataset

# python tools/preprocess_data.py \
#     --input data/oscar-en-10k.jsonl \
#     --output-prefix data/meg-gpt2-oscar-en-10k \
#     --vocab-file data/gpt2-vocab.json \
#     --tokenizer-type GPT2BPETokenizer \
#     --merge-file data/gpt2-merges.txt \
#     --append-eod \
#     --workers 4


# # preprocess the oscar-1GB.jsonl dataset

# python tools/preprocess_data.py \
#     --input data/oscar-1GB.jsonl \
#     --output-prefix data/meg-gpt2-oscar-1GB \
#     --vocab-file data/gpt2-vocab.json \
#     --tokenizer-type GPT2BPETokenizer \
#     --merge-file data/gpt2-merges.txt \
#     --append-eod \
#     --workers 8


# # preprocess the c4_en_train.jsonl dataset

# python tools/preprocess_data.py \
#     --input data/c4_en_train.jsonl \
#     --output-prefix data/meg-c4-en-train \
#     --vocab-file data/gpt2-vocab.json \
#     --tokenizer-type GPT2BPETokenizer \
#     --merge-file data/gpt2-merges.txt \
#     --append-eod \
#     --workers 30


# # preprocess the oscar-1GB.jsonl dataset by using preprocess_data_many_cores.py

# start_time=$(date +%s)

# python tools/preprocess_data_many_cores.py \
#     --input data/oscar-1GB.jsonl \
#     --output-prefix data/debug/many-core-test-meg-gpt2-oscar-1GB \
#     --vocab-file data/gpt2-vocab.json \
#     --tokenizer-type GPT2BPETokenizer \
#     --merge-file data/gpt2-merges.txt \
#     --append-eod \
#     --workers 20

# end_time=$(date +%s)
# cost_time=$((end_time - start_time))
# echo "cost time: $cost_time seconds"


# # preprocess the oscar-1GB.jsonl dataset for LLaMA
# # the Megatron-LM version code
# python tools/preprocess_data_mega.py \
#     --input data/oscar-1GB.jsonl \
#     --output-prefix data/meg-llama-oscar-1GB \
#     --tokenizer-type Llama2Tokenizer \
#     --tokenizer-model tokenizer.model \
#     --append-eod \
#     --workers 8


# # Preprocess the oscar-1GB.jsonl dataset for LLaMA-7B
# python tools/preprocess_data.py \
#     --input data/oscar-1GB.jsonl \
#     --output-prefix data/llama-7b/meg-llama-oscar-1GB \
#     --tokenizer-type PretrainedFromHF \
#     --tokenizer-name-or-path data/llama-7b \
#     --chunk-size 1000 \
#     --append-eod \
#     --workers 8


# Preprocess the c4_en_train.jsonl dataset for LLaMA-7B
python tools/preprocess_data.py \
    --input data/c4_en_train.jsonl \
    --output-prefix data/llama-7b/meg-llama-7b-c4-en-train \
    --tokenizer-type PretrainedFromHF \
    --tokenizer-name-or-path data/llama-7b \
    --chunk-size 1000 \
    --append-eod \
    --workers 12
