# Copyright (c) 2023, ALIBABA CORPORATION.  All rights reserved.

"""Pretrain LLaMA"""
import os

import torch
from functools import partial
from megatron import get_args
from megatron import print_rank_0
from megatron import get_timers
from megatron import get_tokenizer
from megatron.core import tensor_parallel
from megatron.core.enums import ModelType
from megatron.data.gpt_dataset import build_train_valid_test_datasets
from megatron.model import LLaMAModel
from megatron.training import pretrain
from megatron.utils import get_ltor_masks_and_position_ids
from megatron.utils import average_losses_across_data_parallel_group


def model_provider(pre_process=True, post_process=True):
    """Build the model."""

    print_rank_0('building LLaMA model ...')
    model = LLaMAModel(
        num_tokentypes=0,
        parallel_output=True,
        pre_process=pre_process,
        post_process=post_process
    )
    return model


def get_batch(data_iterator):
    """Generate a batch"""
    args = get_args()
    tokenizer = get_tokenizer()

    # Items and their type.
    keys = ['text']
    datatype = torch.int64

    # Broadcast data.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = tensor_parallel.broadcast_data(keys, data, datatype)

    # Unpack.
    tokens_ = data_b['text'].long()
    labels = tokens_[:, 1:].contiguous()
    tokens = tokens_[:, :-1].contiguous()

    # Get the masks and postition ids.
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        args.reset_position_ids,
        args.reset_attention_mask,
        args.eod_mask_loss)

    return tokens, labels, loss_mask, attention_mask, position_ids

# def loss_func(loss_mask, output_tensor):
#     loss = output_tensor.float()

#     # Reduce loss for logging.
#     averaged_loss = average_losses_across_data_parallel_group([loss])

#     return loss, {'lm loss': averaged_loss[0]}

def loss_func(loss_mask, lm_log, reg_log, total_loss):
    loss = total_loss.float()

    averaged = average_losses_across_data_parallel_group(
        [lm_log.float(), reg_log.float()]
    )
    logs = {
        'lm loss':  averaged[0],
        'reg loss': averaged[1],
    }
    return loss, logs


def forward_step(data_iterator, model, token_idx=None, reg_coef=0.4):
    
    timers = get_timers()
    timers('batch-generator', log_level=2).start()
    tokens, labels, loss_mask, attention_mask, position_ids = get_batch(data_iterator)
    timers('batch-generator').stop()

    lm_loss, similarity_reg_loss = model(tokens, position_ids, attention_mask, labels=labels)

    if token_idx is None:
        ## ===> loss of global mean (average of loss of all tokens)
        idx_mask = (lm_loss != 0.).float()
        lm_loss = lm_loss.sum() / idx_mask.sum()
    else:
        ## ===> loss of selected token
        lm_loss = lm_loss[token_idx]

    if similarity_reg_loss is None:
        reg_raw = torch.zeros((), device=lm_loss.device, dtype=lm_loss.dtype)
        reg_loss_log = torch.zeros((), device=lm_loss.device, dtype=lm_loss.dtype)
    else:
        reg_raw = similarity_reg_loss
        reg_loss_log = similarity_reg_loss

    reg_scaled = reg_coef * reg_raw
    total_loss = lm_loss + reg_scaled

    return total_loss, partial(
        loss_func,
        loss_mask,
        lm_loss.detach(),
        reg_loss_log.detach(),
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """Build train, valid, and test datasets."""
    args = get_args()

    print_rank_0('> building train, validation, and test datasets '
                 'for LLaMA ...')
    train_ds, valid_ds, test_ds = build_train_valid_test_datasets(
        data_prefix=args.data_path,
        data_impl=args.data_impl,
        splits_string=args.split,
        train_valid_test_num_samples=train_val_test_num_samples,
        seq_length=args.seq_length,
        seed=args.seed,
        skip_warmup=(not args.mmap_warmup),
        train_data_prefix=args.train_data_path,
        valid_data_prefix=args.valid_data_path,
        test_data_prefix=args.test_data_path)
    print_rank_0("> finished creating LLaMA datasets ...")

    return train_ds, valid_ds, test_ds


if __name__ == "__main__":
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    # os.environ['NCCL_NET_GDR_READ'] = '0'
    # os.environ['NCCL_NET_GDR_LEVEL'] = '0'
    os.environ['NCCL_MIN_NCHANNELS'] = '16'

    pretrain(train_valid_test_datasets_provider, model_provider,
             ModelType.encoder_or_decoder,
             forward_step,
             args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
    )
