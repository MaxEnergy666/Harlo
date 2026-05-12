set -x
# 如果第一个参数包含等号，说明是Hydra参数格式，不应该作为ENGINE
# 否则第一个参数是ENGINE名称
if [ -n "$1" ] && [[ "$1" != *"="* ]]; then
    # 第一个参数是ENGINE名称（不包含等号）
    ENGINE=$1
    shift  # 跳过ENGINE参数，剩余参数传递给Hydra
else
    # 如果没有参数或第一个参数是Hydra格式，使用默认值vllm（保持向后兼容）
    ENGINE=vllm
    # 不shift，让所有参数（包括可能的Hydra参数）传递给Hydra
fi

export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_ENDPOINT=https://hf-mirror.com

export WANDB_MODE=offline
export WANDB_API_KEY=8e2511bb65cb6178ffc1061b24fded5c9cbccbb8
export HF_TOKEN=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

# === 关键修复：限制 BLAS 线程 ===
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1   
# 防止A800 初始化critic FSDP 的时候卡死
export NCCL_P2P_DISABLE=1 

#val_only需要修改的变量: val_data_size，train_data_size，group_size，seed,trainer.val_only=True,trainer.val_before_train=True

num_cpus_per_env_worker=0.1 # The CPU resource allocated for each environment worker. If you want to use less CPU resources, you can decrease this value.
train_data_size=4
val_data_size=128
group_size=2
excel_export_freq=2
mode="mean_std_norm" # "mean_norm" or "mean_std_norm"
n_gpus_per_node=2
max_steps=50


# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    algorithm.state_prediction_enable=True \
    algorithm.use_inverse_dynamics=True \
    inverse_dynamics.use_separate_model=False \
    inverse_dynamics.use_inverse_weight=False \
    actor_rollout_ref.inverse_dynamics.load_from_checkpoint=True \
    actor_rollout_ref.inverse_dynamics.checkpoint_path=/root/autodl-tmp/qiongfang/Verl-agent-Reverse/checkpoints/babyai_inverse_dynamics/global_step_393 \
    inverse_dynamics.use_cold_start=False \
    inverse_dynamics.cold_start.input_json=/root/autodl-tmp/liuxc/Verl-agent-Reverse/alfworld_trajectories.json \
    algorithm.sft.enable=True \
    algorithm.sft.update_freq=$sft_update_freq\
    algorithm.filter_groups.enable=False \
    algorithm.filter_groups.max_num_gen_batches=5 \
    algorithm.sft.mini_batch_size=64 \
    algorithm.sft.micro_batch_size=8 \
    algorithm.sft.buffer_sample_size=1024 \
    algorithm.sft.num_epochs=1 \
    algorithm.debug.gen_batch_cache_enable=False \
    algorithm.debug.gen_batch_cache_path=generation/gen_batch.pkl \
    algorithm.debug.export_gen_batch_excel_freq=$excel_export_freq \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=/root/autodl-tmp/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.checkpoint.load_lora_only=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.use_constrained_decoding=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.rollout.use_constrained_decoding=False \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.pred_state_reward_choose="full_match" \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.format_reward_weight=0.0 \
    algorithm.gigpo.prediction_reward_weight=0.1 \
    algorithm.gigpo.mode=$mode \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=2 \
    env.max_steps=$max_steps \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_alfworld' \
    trainer.experiment_name='sft_1024_7b_0.1_pred_0114' \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=-1 \
    trainer.total_epochs=150 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.val_only=True \
    trainer.val_before_train=True $@