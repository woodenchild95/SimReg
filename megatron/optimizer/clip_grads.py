# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

"""Gradient clipping."""

import os

import torch
from torch import inf

from collections import defaultdict

from apex.multi_tensor_apply import multi_tensor_applier
import amp_C

from megatron.model.module import param_is_not_shared
from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate
from megatron.core import mpu

from megatron import get_args

import numpy as np

from megatron import print_rank_0


# Global level AdaGC
class GloablAdaGC():

    def __init__(self, clip_ratio: float = 1.05, beta: float = 0.98, eps: float = 1.0e-6,
                 start_clip_steps: int = 100):
        if not 0 <= clip_ratio:
            raise ValueError(f"Invalid relative clip ratio: {clip_ratio}")
        if not 0 <= beta < 1:
            raise ValueError(f"Invalid beta value: {beta}")
        if not 0 < eps:
            raise ValueError(f"Invalid eps value: {eps}")
        if not isinstance(start_clip_steps, int) or start_clip_steps < 0:
            raise ValueError(f"Invalid start global-level AdaGC step value: {start_clip_steps}")

        self.clip_ratio = clip_ratio
        self.beta = beta
        self.eps = eps
        self.start_clip_steps = start_clip_steps
        self.steps = 0

        # initialize state for each parameter
        self.state = defaultdict(dict)

    def __call__(self, parameters, 
                 grads_for_norm, max_norm, check_for_nan_in_grad, 
                 norm_type=2, model_parallel_group=None):
        return self.clip_by_norm(parameters, grads_for_norm, 
                                 max_norm, check_for_nan_in_grad, 
                                 norm_type, model_parallel_group)

    @torch.no_grad()
    def clip_by_norm(self, parameters, 
                     grads_for_norm, max_norm, check_for_nan_in_grad, 
                     norm_type=2, model_parallel_group=None):
        """Adaptive gradient clipping step."""

        self.steps += 1

        print_rank_0(f">>>> Norm Clip step: {self.steps}, Start global-level AdaGC steps: {self.start_clip_steps}")

        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        if isinstance(grads_for_norm, torch.Tensor):
            grads_for_norm = [grads_for_norm]

        # Grads.
        grads = []
        for param in parameters:
            if param.grad is not None:
                assert param.grad.type() == 'torch.cuda.FloatTensor'
                grads.append(param.grad.detach())

        # Norm parameters.
        max_norm = float(max_norm)
        norm_type = float(norm_type)
        total_norm = 0.0

        # Calculate norm.
        if norm_type == inf:
            total_norm = max(grad.abs().max() for grad in grads)
            total_norm_cuda = torch.cuda.FloatTensor([float(total_norm)])
            # Take max across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm_cuda,
                                         op=torch.distributed.ReduceOp.MAX,
                                         group=model_parallel_group)
            total_norm = total_norm_cuda[0].item()
        
        else:
            if norm_type == 2.0:
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                # Use apex's multi-tensor applier for efficiency reasons.
                # Multi-tensor applier takes a function and a list of list
                # and performs the operation on that list all in one kernel.
                if grads_for_norm:
                    grad_norm, _ = multi_tensor_applier(
                        amp_C.multi_tensor_l2norm,
                        dummy_overflow_buf,
                        [grads_for_norm],
                        False # no per-parameter norm
                    )
                else:
                    grad_norm = torch.cuda.FloatTensor([0])
                # Since we will be summing across data parallel groups,
                # we need the pow(norm-type).
                total_norm = grad_norm ** norm_type
            
            else:
                for grad in grads_for_norm:
                    grad_norm = torch.norm(grad, norm_type)
                    total_norm += grad_norm ** norm_type

            # Check individual rank grad norms are not NaN
            # prior to model-parallel all-reduce.
            if check_for_nan_in_grad:
                global_rank = torch.distributed.get_rank()
                assert not total_norm.isnan(), (
                    f'Rank {global_rank}: found NaN in local grad norm in '
                    f'backwards pass. Device: {torch.cuda.current_device()}, '
                    f'node: {os.uname()[1]}'
                )
            
            # Sum across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm,
                                         op=torch.distributed.ReduceOp.SUM,
                                         group=model_parallel_group)
            total_norm = total_norm.item() ** (1.0 / norm_type)
        
        # Scale.
        if self.steps <= self.start_clip_steps:

            print_rank_0(f'Will use GlobalGC, steps: {self.steps}, start_clip_steps: {self.start_clip_steps}')

            clip_coeff = max_norm / (total_norm + self.eps)
            if clip_coeff < 1.0:
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                multi_tensor_applier(amp_C.multi_tensor_scale,
                                     dummy_overflow_buf,
                                     [grads, grads],
                                     clip_coeff)
            
            # collect minimum clipped global norm for subsequent global-level AdaGC
            clipped_total_norm = total_norm * clip_coeff

            if "total_norm_value" not in self.state:
                self.state["total_norm_value"] = clipped_total_norm
            
            if clipped_total_norm < self.state["total_norm_value"]:
                self.state["total_norm_value"] = clipped_total_norm

        else:

            print_rank_0(f'Will use GlobalAdaGC, steps: {self.steps}, start_clip_steps: {self.start_clip_steps}')

            if "total_norm_value" not in self.state:
                self.state["total_norm_value"] = total_norm
       
            avg_total_norm_value = self.state["total_norm_value"]

            if total_norm > self.clip_ratio * avg_total_norm_value:
                # clip grad
                clip_coeff = (self.clip_ratio * avg_total_norm_value) / (total_norm + self.eps)
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                multi_tensor_applier(amp_C.multi_tensor_scale,
                                     dummy_overflow_buf,
                                     [grads, grads],
                                     clip_coeff)
                total_norm_old = total_norm
                total_norm = self.clip_ratio * avg_total_norm_value
            
            self.state["total_norm_value"] = avg_total_norm_value * self.beta + total_norm * (1.0 - self.beta)
        
        return total_norm
    

# AdaGC
class AdaGC():

    def __init__(self, clip_ratio: float = 1.05, beta: float = 0.98, eps: float = 1.0e-6,
                 start_clip_steps: int = 100, shard_tensor_clip: bool = False):
        if not 0 <= clip_ratio:
            raise ValueError(f"Invalid relative clip ratio: {clip_ratio}")
        if not 0 <= beta < 1:
            raise ValueError(f"Invalid beta value: {beta}")
        if not 0 < eps:
            raise ValueError(f"Invalid eps value: {eps}")
        if not isinstance(start_clip_steps, int) or start_clip_steps < 0:
            raise ValueError(f"Invalid start AdaGC step value: {start_clip_steps}")

        self.clip_ratio = clip_ratio
        self.beta = beta
        self.eps = eps
        self.start_clip_steps = start_clip_steps
        self.steps = 0
        self.shard_tensor_clip = shard_tensor_clip
        self.mode = "shard_tensor_wise" if self.shard_tensor_clip else "unshard_tensor_wise"

        # initialize state for each parameter
        self.state = defaultdict(dict)

    def __call__(self, parameters, 
                 grads_for_norm, max_norm, check_for_nan_in_grad, 
                 norm_type=2, model_parallel_group=None):
        return self.clip_by_norm(parameters, grads_for_norm, 
                                 max_norm, check_for_nan_in_grad, 
                                 norm_type, model_parallel_group)

    @torch.no_grad()
    def clip_by_norm(self, parameters, 
                     grads_for_norm, max_norm, check_for_nan_in_grad, 
                     norm_type=2, model_parallel_group=None):
        """Adaptive gradient clipping step."""

        # 如果有待处理的保存状态，处理它
        if hasattr(self, '_has_pending_saved_state') and self._has_pending_saved_state:
            saved_state = self._saved_state

            # 遍历当前传入的参数
            # matched_count = 0
            # param_count = 0
            for param in parameters:
                if param.grad is None:
                    continue

                param_device = param.device if hasattr(param, 'device') else None                

                # 创建当前参数的信息用于匹配
                if isinstance(param, torch.Tensor):
                    current_key_info = {
                        'shape': param.shape,
                        'dtype': str(param.dtype),
                        'device': str(param_device) if param_device else None,
                        'sample': param.flatten()[:10].cpu().tolist() if param.numel() > 0 else []
                    }
                    current_key_str = str(current_key_info)

                    # 在保存的状态中查找匹配
                    matched = False
                    if current_key_str in saved_state:
                        # 直接匹配
                        saved_param_state = saved_state[current_key_str]
                        matched = True
                        # matched_count += 1

                    if matched:
                        for k, v_info in saved_param_state.items():
                            if isinstance(v_info, dict) and 'value' in v_info:
                                self.state[param][k] = v_info['value'].to(param_device)
                            else:
                                self.state[param][k] = v_info

                # param_count += 1
            
            # 清除标志和保存的状态以释放内存
            self._has_pending_saved_state = False
            del self._saved_state

            # print_rank_0(f">>>>>>>> param_count = {param_count}")
            # print_rank_0(f">>>>>>>> matched_count = {matched_count}")

            print_rank_0("Loaded AdaGC configs: ")
            print_rank_0(f"steps: {self.steps}")
            print_rank_0(f"clip_ratio: {self.clip_ratio}")
            print_rank_0(f"beta: {self.beta}")
            print_rank_0(f"eps: {self.eps}")
            print_rank_0(f"start_clip_steps: {self.start_clip_steps}")
            print_rank_0(f"state length: {len(dict(list(self.state.items())))}")
            print_rank_0(f"state: {dict(list(self.state.items())[:3])}")

        self.steps += 1

        print_rank_0(f">>>> Norm Clip step: {self.steps}, Start AdaGC steps: {self.start_clip_steps}")

        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        if isinstance(grads_for_norm, torch.Tensor):
            grads_for_norm = [grads_for_norm]

        # Grads.
        grads = []
        for param in parameters:
            if param.grad is not None:
                assert param.grad.type() == 'torch.cuda.FloatTensor'
                grads.append(param.grad.detach())

        # Norm parameters.
        max_norm = float(max_norm)
        norm_type = float(norm_type)
        total_norm = 0.0

        # Calculate norm.
        if norm_type == inf:
            total_norm = max(grad.abs().max() for grad in grads)
            total_norm_cuda = torch.cuda.FloatTensor([float(total_norm)])
            # Take max across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm_cuda,
                                         op=torch.distributed.ReduceOp.MAX,
                                         group=model_parallel_group)
            total_norm = total_norm_cuda[0].item()
        
        else:
            if norm_type == 2.0:
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                # Use apex's multi-tensor applier for efficiency reasons.
                # Multi-tensor applier takes a function and a list of list
                # and performs the operation on that list all in one kernel.
                if grads_for_norm:
                    grad_norm, _ = multi_tensor_applier(
                        amp_C.multi_tensor_l2norm,
                        dummy_overflow_buf,
                        [grads_for_norm],
                        False # no per-parameter norm
                    )
                else:
                    grad_norm = torch.cuda.FloatTensor([0])
                # Since we will be summing across data parallel groups,
                # we need the pow(norm-type).
                total_norm = grad_norm ** norm_type
            
            else:
                for grad in grads_for_norm:
                    grad_norm = torch.norm(grad, norm_type)
                    total_norm += grad_norm ** norm_type

            # Check individual rank grad norms are not NaN
            # prior to model-parallel all-reduce.
            if check_for_nan_in_grad:
                global_rank = torch.distributed.get_rank()
                assert not total_norm.isnan(), (
                    f'Rank {global_rank}: found NaN in local grad norm in '
                    f'backwards pass. Device: {torch.cuda.current_device()}, '
                    f'node: {os.uname()[1]}'
                )
            
            # Sum across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm,
                                         op=torch.distributed.ReduceOp.SUM,
                                         group=model_parallel_group)
            total_norm = total_norm.item() ** (1.0 / norm_type)
        
        # Scale.
        if self.steps <= self.start_clip_steps:

            print_rank_0(f'>>>> Will use GlobalGC, steps: {self.steps}, start_clip_steps: {self.start_clip_steps}')

            clip_coeff = max_norm / (total_norm + self.eps)
            if clip_coeff < 1.0:
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                multi_tensor_applier(amp_C.multi_tensor_scale,
                                     dummy_overflow_buf,
                                     [grads, grads],
                                     clip_coeff)
            
            # collect minimum clipped tensor-wise norm for subsequent AdaGC 
            for param in parameters:
                if param.grad is None:
                    continue

                assert param.grad.type() == 'torch.cuda.FloatTensor'

                state = self.state[param]
                norm_value = torch.norm(param.grad.data, norm_type)

                if (not self.shard_tensor_clip) and (hasattr(param, 'tensor_model_parallel') and param.tensor_model_parallel):
                    norm_value = norm_value.pow(2)
                    torch.distributed.all_reduce(norm_value,
                                                 op=torch.distributed.ReduceOp.SUM,
                                                 group=mpu.get_tensor_model_parallel_group())
                    norm_value = norm_value.sqrt()

                if "norm_value" not in state:
                    state["norm_value"] = norm_value

                if norm_value < state["norm_value"]:
                    state["norm_value"] = norm_value
        else:
            
            print_rank_0(f'>>>> Will use {self.mode} AdaGC, steps: {self.steps}, start_clip_steps: {self.start_clip_steps}, clip_ratio: {self.clip_ratio}, clip_beta: {self.beta}')

            for param in parameters:
                if param.grad is None:
                    continue
                
                assert param.grad.type() == 'torch.cuda.FloatTensor'

                state = self.state[param]
                norm_value = torch.norm(param.grad.data, norm_type)

                if (not self.shard_tensor_clip) and (hasattr(param, 'tensor_model_parallel') and param.tensor_model_parallel):
                    norm_value = norm_value.pow(2)
                    torch.distributed.all_reduce(norm_value,
                                                 op=torch.distributed.ReduceOp.SUM,
                                                 group=mpu.get_tensor_model_parallel_group())
                    norm_value = norm_value.sqrt()
                
                if "norm_value" not in state:
                    state["norm_value"] = norm_value
                
                avg_norm_value = state["norm_value"]

                if norm_value > self.clip_ratio * avg_norm_value:
                    # clip grad
                    clip_coef = (self.clip_ratio * avg_norm_value) / (norm_value + self.eps)
                    param.grad.data.mul_(clip_coef)
                    norm_value_old = norm_value
                    norm_value = self.clip_ratio * avg_norm_value
                
                state["norm_value"] = avg_norm_value * self.beta + norm_value * (1.0 - self.beta)
        
        return total_norm


    def state_dict(self):
        """Save AdaGC's state dict"""
        # 创建一个深拷贝状态字典，记录张量的设备信息
        processed_state = {}

        # 处理 self.state 字典
        for param_key, param_state in self.state.items():
            # 提取参数键的设备信息
            param_device = None
            if hasattr(param_key, 'device'):
                param_device = str(param_key.device)

            # 创建参数键的唯一标识符
            # 使用张量的尺寸、数据类型和前几个元素作为标识
            if isinstance(param_key, torch.Tensor):
                key_info = {
                    'shape': param_key.shape,
                    'dtype': str(param_key.dtype),
                    'device': param_device,
                    'sample': param_key.flatten()[:10].cpu().tolist() if param_key.numel() > 0 else []
                }
            else:
                key_info = str(param_key)

            # 处理参数状态中的每个值
            processed_values = {}
            for k, v in param_state.items():
                if isinstance(v, torch.Tensor):
                    # 保存张量值和其设备信息
                    processed_values[k] = {
                        'value': v.cpu(),
                        'device': str(v.device)
                    }
                else:
                    processed_values[k] = v
        
            # 存储处理后的信息
            processed_state[str(key_info)] = processed_values

        state_dict = {
            'clip_ratio': self.clip_ratio,
            'beta': self.beta,
            'eps': self.eps,
            'start_clip_steps': self.start_clip_steps,
            'steps': self.steps,
            'state': processed_state
        }
        return state_dict
    

    def load_state_dict(self, state_dict):
        """Load AdaGC's state dict"""
        self.clip_ratio = state_dict['clip_ratio']
        self.beta = state_dict['beta']
        self.eps = state_dict['eps']
        self.start_clip_steps = state_dict['start_clip_steps']
        self.steps = state_dict['steps']

        # 因为是新实例化的对象，此时 self.state 为空
        # 不能依赖 self.state.keys()，需要等到 clip_by_norm 被调用时
        # 保存状态字典供以后使用
        self._saved_state = state_dict['state']

        # 注意：实际的参数映射会在第一次调用 clip_by_norm 时调用
        print_rank_0(f">>>> AdaGC state loaded. Will be applied on first gradient clipping call.")
        print_rank_0(f">>>> Loaded steps: {self.steps}")

        # 添加一个标志，表明我们有待处理的保存状态
        self._has_pending_saved_state = True


class ClipByValue():

    def __init__(self):
        pass

    def __call__(self, parameters, 
                 grads_for_norm, max_norm, check_for_nan_in_grad, 
                 norm_type=2, model_parallel_group=None):
        return self.clip_by_value(parameters, grads_for_norm, 
                                 max_norm, check_for_nan_in_grad, 
                                 norm_type, model_parallel_group)

    @torch.no_grad()
    def clip_by_value(self, parameters, 
                     grads_for_norm, max_norm, check_for_nan_in_grad, 
                     norm_type=2, model_parallel_group=None):
        if isinstance(parameters, torch.Tensor):
            parameters = [parameters]
        if isinstance(grads_for_norm, torch.Tensor):
            grads_for_norm = [grads_for_norm]

        # Grads.
        grads = []
        for param in parameters:
            if param.grad is not None:
                assert param.grad.type() == 'torch.cuda.FloatTensor'
                grads.append(param.grad.detach())

        # Norm parameters.
        max_norm = float(max_norm)
        norm_type = float(norm_type)
        total_norm = 0.0

        # Calculate norm.
        if norm_type == inf:
            total_norm = max(grad.abs().max() for grad in grads)
            total_norm_cuda = torch.cuda.FloatTensor([float(total_norm)])
            # Take max across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm_cuda,
                                         op=torch.distributed.ReduceOp.MAX,
                                         group=model_parallel_group)
            total_norm = total_norm_cuda[0].item()
        
        else:
            if norm_type == 2.0:
                dummy_overflow_buf = torch.cuda.IntTensor([0])
                # Use apex's multi-tensor applier for efficiency reasons.
                # Multi-tensor applier takes a function and a list of list
                # and performs the operation on that list all in one kernel.
                if grads_for_norm:
                    grad_norm, _ = multi_tensor_applier(
                        amp_C.multi_tensor_l2norm,
                        dummy_overflow_buf,
                        [grads_for_norm],
                        False # no per-parameter norm
                    )
                else:
                    grad_norm = torch.cuda.FloatTensor([0])
                # Since we will be summing across data parallel groups,
                # we need the pow(norm-type).
                total_norm = grad_norm ** norm_type
            
            else:
                for grad in grads_for_norm:
                    grad_norm = torch.norm(grad, norm_type)
                    total_norm += grad_norm ** norm_type

            # Check individual rank grad norms are not NaN
            # prior to model-parallel all-reduce.
            if check_for_nan_in_grad:
                global_rank = torch.distributed.get_rank()
                assert not total_norm.isnan(), (
                    f'Rank {global_rank}: found NaN in local grad norm in '
                    f'backwards pass. Device: {torch.cuda.current_device()}, '
                    f'node: {os.uname()[1]}'
                )
            
            # Sum across all model-parallel GPUs.
            torch.distributed.all_reduce(total_norm,
                                         op=torch.distributed.ReduceOp.SUM,
                                         group=model_parallel_group)
            total_norm = total_norm.item() ** (1.0 / norm_type)

        for param in parameters:
            if param.grad is not None:
                param.grad.data.clamp_(-max_norm, max_norm)
        
        return total_norm


# clip_mode: choices=['GlobalGC', 'ClipByValue', 'AdaGC', 'AdaGC-Shard', 'AdaGC-Global']

def get_clip_func(clip_mode='GlobalGC', clip_ratio=1.05, clip_beta=0.98):
    
    print_rank_0(f'>>>> clip_mode: {clip_mode}, clip_ratio: {clip_ratio}, clip_beta: {clip_beta} <<<<')

    if clip_mode == 'GlobalGC':
        from .clip_grads_old import clip_grad_norm_fp32
    elif clip_mode == 'ClipByValue':
        clip_grad_norm_fp32 = ClipByValue()
    elif clip_mode == 'AdaGC-Global':
        # Using global level AdaGC
        clip_grad_norm_fp32 = GloablAdaGC(clip_ratio=clip_ratio, beta=clip_beta)
    elif clip_mode == 'AdaGC-Shard':
        # Using sharded AdaGC
        clip_grad_norm_fp32 = AdaGC(clip_ratio=clip_ratio, beta=clip_beta, shard_tensor_clip=True)
    elif clip_mode == 'AdaGC':
        # Using AdaGC
        clip_grad_norm_fp32 = AdaGC(clip_ratio=clip_ratio, beta=clip_beta, shard_tensor_clip=False)
    return clip_grad_norm_fp32


def count_zeros_fp32(parameters, model_parallel_group):

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]

    # Filter parameters based on:
    #   - grad should not be none
    #   - parameter should not be shared
    #   - should not be a replica due to tensor model parallelism
    total_num_zeros = torch.cuda.FloatTensor([0.0])
    for param in parameters:
        grad_not_none = param.grad is not None
        is_not_shared = param_is_not_shared(param)
        is_not_tp_duplicate = param_is_not_tensor_parallel_duplicate(param)
        if grad_not_none and is_not_shared and is_not_tp_duplicate:
            grad = param.grad.detach()
            num_zeros = grad.numel() - torch.count_nonzero(grad)
            total_num_zeros = num_zeros + total_num_zeros

    # Sum across all model-parallel GPUs.
    torch.distributed.all_reduce(total_num_zeros,
                                 op=torch.distributed.ReduceOp.SUM,
                                 group=model_parallel_group)

    total_num_zeros = total_num_zeros.item()

    return total_num_zeros
