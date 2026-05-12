import argparse
import hashlib
import os
from safetensors.torch import load_file
import torch

def sha256_of_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def tensor_flatten_concat(state_dict):
    flat_list = []
    for k in sorted(state_dict.keys()):
        flat_list.append(state_dict[k].reshape(-1).cpu())
    return torch.cat(flat_list)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", required=True, help="actor adapter_model.safetensors 路径")
    parser.add_argument("--inverse", required=True, help="inverse adapter_model.safetensors 路径")
    args = parser.parse_args()

    assert os.path.exists(args.actor), f"actor 文件不存在: {args.actor}"
    assert os.path.exists(args.inverse), f"inverse 文件不存在: {args.inverse}"

    actor_hash = sha256_of_file(args.actor)
    inverse_hash = sha256_of_file(args.inverse)
    print(f"actor   sha256: {actor_hash}")
    print(f"inverse sha256: {inverse_hash}")
    if actor_hash == inverse_hash:
        print("⚠️ 两个 LoRA 文件内容的哈希相同，需进一步确认是否真的相同。")

    actor_sd = load_file(args.actor)
    inverse_sd = load_file(args.inverse)

    # 键集合对比
    actor_keys = set(actor_sd.keys())
    inverse_keys = set(inverse_sd.keys())
    print(f"actor param count: {len(actor_keys)}, inverse param count: {len(inverse_keys)}")
    print(f"keys equal? {actor_keys == inverse_keys}")

    # 数值差异
    if actor_keys == inverse_keys:
        actor_flat = tensor_flatten_concat(actor_sd)
        inverse_flat = tensor_flatten_concat(inverse_sd)
        diff = (actor_flat - inverse_flat).abs()
        print(f"mean_abs_diff: {diff.mean().item():.6e}")
        print(f"max_abs_diff : {diff.max().item():.6e}")
        if diff.max().item() < 1e-9:
            print("⚠️ 数值完全相同，可能没有分开训练。")
        else:
            print("✅ 数值有差异，说明两个 LoRA 权重不同。")
    else:
        print("键不完全相同，无法逐元素比较，但文件本身已可确认不一样。")

if __name__ == "__main__":
    main()

    
    '''
    python verl/tools/check_lora_diff.py \
  --actor checkpoints/verl_agent_alfworld/grpo_qwen2.5_1.5b_sft/global_step_1/actor/lora_adapter/actor/adapter_model.safetensors \
  --inverse checkpoints/verl_agent_alfworld/grpo_qwen2.5_1.5b_sft/global_step_1/actor/lora_adapter/inverse/adapter_model.safetensors
    
    '''