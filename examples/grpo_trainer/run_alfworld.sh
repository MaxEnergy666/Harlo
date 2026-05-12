set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_ENDPOINT=https://hf-mirror.com
# 启动 替换校验debug
# export VERL_VALIDATE_INVERSE_DYNAMIC=true
# wandb
export WANDB_API_KEY=8e2511bb65cb6178ffc1061b24fded5c9cbccbb8


# === 关键修复：限制 BLAS 线程 ===
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1   
# 防止A800 初始化critic FSDP 的时候卡死
export NCCL_P2P_DISABLE=1 

num_cpus_per_env_worker=0.1 # The CPU resource allocated for each environment worker. If you want to use less CPU resources, you can decrease this value.

train_data_size=4
val_data_size=16
group_size=8
excel_export_freq=10
max_steps=50
n_gpus_per_node=2
tensor_model_parallel_size=2


# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size


# algorithm.state_prediction_enable 是否使用state prediction
# algorithm.use_inverse_dynamics 是否使用逆动力学
# inverse_dynamics.use_separate_model 是否使用独立的逆动力学模型
# algorithm.sft.* SFT自监督训练相关配置

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.state_prediction_enable=True \
    algorithm.use_inverse_dynamics=True \
    inverse_dynamics.use_separate_model=False \
    algorithm.sft.enable=True \
    algorithm.sft.update_freq=10 \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=5 \
    algorithm.sft.mini_batch_size=64 \
    algorithm.sft.micro_batch_size=2 \
    algorithm.sft.num_epochs=1 \
    algorithm.debug.gen_batch_cache_enable=False \
    algorithm.debug.gen_batch_cache_path=/root/autodl-tmp/liuxc/Verl-agent-Reverse/data-generation/gen_batch.pkl \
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
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    inverse_dynamics.optim.lr=1e-5 \
    inverse_dynamics.rollout.name=hf \
    inverse_dynamics.rollout.top_k=0 \
    inverse_dynamics.model.use_remove_padding=True \
    inverse_dynamics.model.path=Qwen/Qwen2.5-1.5B-Instruct \
    inverse_dynamics.model.enable_gradient_checkpointing=True \
    inverse_dynamics.ppo_micro_batch_size_per_gpu=2 \
    inverse_dynamics.model.fsdp_config.param_offload=False \
    inverse_dynamics.model.lora_rank=32 \
    inverse_dynamics.model.lora_alpha=32 \
    inverse_dynamics.rollout.val_kwargs.temperature=0.4 \
    inverse_dynamics.rollout.val_kwargs.do_sample=True \
    inverse_dynamics.model.fsdp_config.optimizer_offload=False \
    env.env_name=alfworld/AlfredTWEnv \
    env.seed=0 \
    env.max_steps=$max_steps \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_alfworld' \
    trainer.experiment_name='grpo_qwen2.5_1.5b_sft' \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.val_before_train=False $@
