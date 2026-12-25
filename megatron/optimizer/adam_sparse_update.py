import torch
from torch.optim import Optimizer
from megatron import print_rank_0

# This is the unfused version of AdamW. It is slower than the fused version (coming).


class AdamWSparseGradUpdate(Optimizer):

    def __init__(self, params, lr=0.002, weight_decay=0.2, betas=(0.9, 0.99), eps=1e-6, precision='amp_bfloat16', custom_scalar=65536, update_frequency=1):
        beta1, beta2 = betas[0], betas[1]
        defaults = dict(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2)
        super(AdamWSparseGradUpdate, self).__init__(params, defaults)

        self.eps = eps

        # Set precision to "custom_fp16" if you want to use a fixed loss scalar, custom_scalar, which is divided out in the update step.
        # If you do this, call (custom_scalar * loss).backward() instead of loss.backward().
        self.precision = precision
        self.custom_scaler = custom_scalar
        
        self.update_frequency = update_frequency
        self.step_counter = 0

        for group in self.param_groups:
            group['step'] = 1.

        # 预计算掩码
        self.masks = {}

        print_rank_0('>>>> Using AdamW with Sparse Gradient Update! <<<<')


    def _generate_mask(self, shape, device):
        """
        生成稀疏掩码，支持三种模式:
        - 模式1 (4x1): 传统模式，每4行1列中随机选1个元素保留
        - 模式2 (2x2): 每2行2列中随机选1个元素保留
        - 模式3 (1x4): 每1行4列中随机选1个元素保留
        
        每次调用时随机选择一种模式
        """
        # 随机选择一种模式：0=4x1, 1=2x2, 2=1x4
        mode = torch.randint(0, 3, (1,)).item()

        # 根据不同模式生成掩码
        if mode == 0:
            # 模式1：4x1 - 每4行1列随机选1个元素
            return self._generate_mask_4x1(shape, device)
        elif mode == 1:
            # 模式2: 2x2 - 每2行2列随机选1个元素
            return self._generate_mask_2x2(shape, device)
        else:
            # 模式3：1x4 - 每1行4列随机选1个元素
            return self._generate_mask_1x4(shape, device)


    def _generate_mask_4x1(self, shape, device):
        """4x1模式掩码生成 - 每4行1列选1个元素"""
        mask = torch.zeros(shape, dtype=torch.bool, device=device)
        cols = shape[1]
        num_full_groups = shape[0] // 4

        # 使用批量操作处理完整组
        for i in range(num_full_groups):
            row_offset = i * 4
            # 为该分组的所有列生成随机索引
            rand_indices = torch.randint(0, 4, (cols,), device=device) + row_offset
            col_indices = torch.arange(cols, device=device)

            # 展开索引为扁平形式
            flat_indices = rand_indices * shape[1] + col_indices

            # 填充掩码
            mask.view(-1)[flat_indices] = True

        # 处理剩余行
        remaining = shape[0] % 4
        if remaining > 0:
            row_offset = num_full_groups * 4
            rand_indices = torch.randint(0, remaining, (cols,), device=device) + row_offset
            col_indices = torch.arange(cols, device=device)
            flat_indices = rand_indices * shape[1] + col_indices
            mask.view(-1)[flat_indices] = True
        
        return mask


    def _generate_mask_2x2(self, shape, device):
        """2x2模式掩码生成 - 每2行2列选1个元素"""
        mask = torch.zeros(shape, dtype=torch.bool, device=device)
        rows = shape[0]
        cols = shape[1]

        # 确保列数足够
        if cols < 2:
            return self._generate_mask_4x1(shape, device)
        
        # 计算完整2x2块的数量
        row_blocks = rows // 2
        col_blocks = cols // 2

        # 处理每个完整的2x2块
        if row_blocks > 0 and col_blocks > 0:
            # 为每个2x2块生成随机行和列偏移
            block_count = row_blocks * col_blocks
            local_row_offsets = torch.randint(0, 2, (block_count,), device=device)
            local_col_offsets = torch.randint(0, 2, (block_count,), device=device)

            # 创建块索引
            block_indices = torch.arange(block_count, device=device)
            block_row_indices = (block_indices // col_blocks) * 2
            block_col_indices = (block_indices % col_blocks) * 2

            # 计算最终行列索引
            row_indices = block_row_indices + local_row_offsets
            col_indices = block_col_indices + local_col_offsets

            # 设置掩码
            mask[row_indices, col_indices] = True
        
        # 处理右边剩余的不完整块（单列）
        if cols % 2 > 0:
            last_col = col_blocks * 2
            # 为每两行生成一个随机偏移
            if row_blocks > 0:
                rand_rows = torch.randint(0, 2, (row_blocks,), device=device) + torch.arange(0, row_blocks * 2, 2, device=device)
                mask[rand_rows, last_col] = True
        
        # 处理底部剩余的不完整行块（单行）
        if rows % 2 > 0:
            last_row = row_blocks * 2

            # 处理底行的完整列块
            if col_blocks > 0:
                rand_cols = torch.randint(0, 2, (col_blocks,), device=device) + torch.arange(0, col_blocks * 2, 2, device=device)
                mask[last_row, rand_cols] = True

            # 处理右下角单元格（如果有）
            if cols % 2 > 0:
                mask[last_row, col_blocks * 2] = True
            
        return mask
    

    def _generate_mask_1x4(self, shape, device):
        """1x4模式掩码生成 - 每1行4列选一个元素"""
        mask = torch.zeros(shape, dtype=torch.bool, device=device)
        rows = shape[0]
        cols = shape[1]

        # 确保列数足够
        if cols < 4:
            if cols >= 2:
                return self._generate_mask_2x2(shape, device)
            else:
                return self._generate_mask_4x1(shape, device)
        
        # 计算每列中完整的4列组数量
        col_groups = cols // 4
        
        # 批量处理所有行的完整4列组
        if col_groups > 0:
            # 为每行的每个列生成随机偏移（0-3）
            # 生成 rows * col_groups 个随机数
            all_offsets = torch.randint(0, 4, (rows, col_groups), device=device)

            # 创建行和列组的网格
            row_indices = torch.arange(rows, device=device).unsqueeze(1).expand(-1, col_groups)
            col_group_indices = torch.arange(col_groups, device=device).unsqueeze(0).expand(rows, -1)

            # 计算列索引：列索引*4 + 组内随机偏移
            col_indices = col_group_indices * 4 + all_offsets
            
            # 平铺索引用于批量设置
            flat_row_indices = row_indices.reshape(-1)
            flat_col_indices = col_indices.reshape(-1)

            # 设置掩码
            mask[flat_row_indices, flat_col_indices] = True
        
        # 处理每行末尾的不完整列组
        remaining_cols = cols % 4
        if remaining_cols > 0:
            col_start = col_groups * 4
            # 为每列生成随机偏移（0 到 remaining_cols - 1）
            rand_offsets = torch.randint(0, remaining_cols, (rows,), device=device)
            row_indices = torch.arange(rows, device=device)
            col_indices = col_start + rand_offsets

            # 设置掩码
            mask[row_indices, col_indices] = True
        
        return mask


    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            loss = closure()
        
        # 定期刷新掩码
        self.step_counter += 1
        if self.step_counter % self.update_frequency == 0:
            for group in self.param_groups:
                for p in group['params']:
                    if len(p.shape) >= 2 and p.shape[0] >= 4:
                        self.masks[p] = self._generate_mask(p.shape, p.device)

        for group in self.param_groups:

            lr = group['lr']
            weight_decay = group['weight_decay']
            beta1 = group['beta1']
            beta2 = group['beta2']
            step = group['step']

            for p in group['params']:
                if p.grad is None:
                    continue
                
                # 获取梯度、掩码和状态
                theta=p.data
                param_state = self.state[p]

                # 处理梯度数据
                if self.precision == 'custom_fp16':
                    g = p.grad.data / self.custom_scaler
                    if torch.any(torch.isnan(g) | torch.isinf(g)):
                        continue
                else:
                    g = p.grad.data

                # 初始化动量
                if 'exp_avg' not in param_state:
                    v = param_state['exp_avg'] = torch.zeros_like(theta)
                    u = param_state['exp_avg_sq'] = torch.zeros_like(theta)
                else:
                    v = param_state['exp_avg']
                    u = param_state['exp_avg_sq']
                
                # 计算修正后的beta值
                beta1hat = beta1 * (1 - beta1**(step - 1)) / (1 - beta1**step)
                beta2hat = beta2 * (1 - beta2**(step - 1)) / (1 - beta2**step)


                # 判断是否使用稀疏更新
                if p in self.masks:
                    mask = self.masks[p]

                    # 更新动量
                    v[mask] = beta1hat * v[mask] + (1.0 - beta1hat) * g[mask]
                    # 创建二阶动量更新掩码的补集
                    non_mask = ~mask
                    # 分两步更新二阶动量
                    # 1. 对掩码为True的位置使用当前梯度正常更新
                    u[mask] = beta2hat * u[mask] + (1.0 - beta2hat) * g[mask] * g[mask]
                    # 2. 对掩码为False的位置，使用上一步的一阶动量（当前v值）作为梯度
                    # 在掩码为False的位置，v保持了上一步的值
                    u[non_mask] = beta2hat * u[non_mask] + (1.0 - beta2hat) * v[non_mask] * v[non_mask]
                else:
                    # 标准Adam更新
                    v.mul_(beta1hat).add_(g, alpha=1.0-beta1hat)
                    u.mul_(beta2hat).addcmul_(g, g, value=1.0-beta2hat)

                denominator = u.sqrt().add_(self.eps)
                theta.mul_(1.0 - lr * weight_decay).addcdiv_(v, denominator, value=-lr)

            group['step'] = step + 1
        
        return loss