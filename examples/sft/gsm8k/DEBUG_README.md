# 如何调试 FSDP SFT Trainer

## 方法 1: 使用调试脚本（推荐 - 单 GPU）

最简单的方法是使用提供的调试脚本。我们提供了两个版本：

### 版本 A: 简化版本（推荐）

使用 `debug_fsdp_sft_trainer_simple.py`，直接使用 Hydra compose API：

```bash
# 设置环境变量（可选）
export DEBUG_SAVE_PATH=$HOME/checkpoints/debug_sft

# 运行调试脚本
python examples/sft/gsm8k/debug_fsdp_sft_trainer_simple.py
```

或者在 VS Code 中：
1. 打开 `examples/sft/gsm8k/debug_fsdp_sft_trainer_simple.py`
2. 设置断点（可以在 `fsdp_sft_trainer.py` 中设置）
3. 按 F5 或选择 "Debug FSDP SFT Trainer (Single GPU - Simple)" 配置

### 版本 B: 原始版本

使用 `debug_fsdp_sft_trainer.py`，通过 runpy 运行模块：

```bash
# 设置环境变量（可选）
export DEBUG_NPROC_PER_NODE=1
export DEBUG_SAVE_PATH=$HOME/checkpoints/debug_sft

# 运行调试脚本
python examples/sft/gsm8k/debug_fsdp_sft_trainer.py
```

或者在 VS Code 中：
1. 打开 `examples/sft/gsm8k/debug_fsdp_sft_trainer.py`
2. 设置断点
3. 按 F5 或选择 "Debug FSDP SFT Trainer (Single GPU - Original)" 配置

## 方法 2: 使用 VS Code 调试配置

VS Code 已经配置了两个调试选项：

### 选项 A: Debug FSDP SFT Trainer (Single GPU)
- 使用预配置的调试脚本
- 单 GPU 模式，适合快速调试
- 自动设置所有参数

### 选项 B: Debug FSDP SFT Trainer (Custom Args)
- 直接运行 `verl.trainer.fsdp_sft_trainer` 模块
- 可以修改 `launch.json` 中的 `args` 来调整参数
- 单 GPU 模式（通过环境变量设置）

## 方法 3: 多 GPU 调试（使用 torchrun）

对于多 GPU 调试，需要使用 `torchrun` 和 `debugpy`：

### 步骤 1: 安装 debugpy
```bash
pip install debugpy
```

### 步骤 2: 修改 fsdp_sft_trainer.py
在 `main()` 函数开始处添加：

```python
import debugpy
debugpy.listen(5678)
print("Waiting for debugger to attach...")
debugpy.wait_for_client()  # 可选：等待调试器连接
```

### 步骤 3: 使用 torchrun 运行
```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['question'] \
    +data.response_dict_keys=['answer'] \
    data.micro_batch_size_per_gpu=4 \
    model.partial_pretrain=jingyaogong/MiniMind2 \
    trainer.default_local_dir=$HOME/checkpoints/debug_sft \
    trainer.project_name=gsm8k-sft \
    trainer.experiment_name=gsm8k-sft-deepseek-coder-6.7b-instruct \
    trainer.total_epochs=4 \
    trainer.logger=['console'] \
    trainer.default_hdfs_dir=null \
    trainer.total_training_steps=2
```

### 步骤 4: 在 VS Code 中附加调试器
创建新的调试配置（附加到进程）：

```json
{
    "name": "Attach to FSDP Trainer",
    "type": "python",
    "request": "attach",
    "connect": {
        "host": "localhost",
        "port": 5678
    },
    "justMyCode": false
}
```

## 调试技巧

### 1. 减少训练步数
在调试时，设置 `trainer.total_training_steps=2` 来快速测试。

### 2. 使用小批次
设置 `data.micro_batch_size_per_gpu=1` 来减少内存使用。

### 3. 只使用 console logger
设置 `trainer.logger=['console']` 避免 wandb 连接问题。

### 4. 检查数据路径
确保数据文件存在：
```bash
ls -lh $HOME/data/gsm8k/train.parquet
ls -lh $HOME/data/gsm8k/test.parquet
```

### 5. 常见断点位置
- `fsdp_sft_trainer.py:303` - `_compute_loss_and_backward` 开始
- `fsdp_sft_trainer.py:390` - `training_step` 开始
- `fsdp_sft_trainer.py:566` - `main` 函数开始
- `fsdp_sft_trainer.py:578` - 数据集创建后

## 参数说明

从 `run_deepseek_6b7.sh` 转换的参数：

| 脚本参数 | Hydra 参数 | 说明 |
|---------|-----------|------|
| `data.train_files` | `data.train_files` | 训练数据路径 |
| `data.val_files` | `data.val_files` | 验证数据路径 |
| `data.prompt_key` | `data.prompt_key` | Prompt 字段名 |
| `data.response_key` | `data.response_key` | Response 字段名 |
| `data.prompt_dict_keys` | `data.prompt_dict_keys` | Prompt 字典键 |
| `+data.response_dict_keys` | `+data.response_dict_keys` | Response 字典键（+ 表示覆盖） |
| `data.micro_batch_size_per_gpu` | `data.micro_batch_size_per_gpu` | 每 GPU 微批次大小 |
| `model.partial_pretrain` | `model.partial_pretrain` | 预训练模型路径 |
| `trainer.default_local_dir` | `trainer.default_local_dir` | 保存路径 |
| `trainer.project_name` | `trainer.project_name` | 项目名称 |
| `trainer.experiment_name` | `trainer.experiment_name` | 实验名称 |
| `trainer.total_epochs` | `trainer.total_epochs` | 总训练轮数 |
| `trainer.logger` | `trainer.logger` | 日志后端 |
| `trainer.default_hdfs_dir` | `trainer.default_hdfs_dir` | HDFS 目录（null 表示不使用） |

## 注意事项

1. **单 GPU 调试**：最简单，但可能无法完全复现多 GPU 的行为
2. **多 GPU 调试**：更复杂，但能更好地测试分布式训练
3. **内存限制**：调试时使用较小的批次大小和模型
4. **数据路径**：确保所有数据路径正确且可访问

