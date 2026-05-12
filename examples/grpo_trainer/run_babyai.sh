#!/bin/bash
# =============================================================================
# BabyAI Training Script with GiGPO
# =============================================================================
# 
# BabyAI is a platform for studying language-grounded instruction following.
# The agent navigates a gridworld and must complete tasks described in natural language.
#
# Official BabyAI Specifications:
# - Action Space: Discrete(7) - left, right, forward, pickup, drop, toggle, done
# - Observation Space: Dict('direction': Discrete(4), 'image': Box(0,255,(7,7,3)), 'mission': str)
# - Reward Range: (0, 1) - Success: 1 - 0.9 * (step_count / max_steps), Failure: 0
#
# Installation:
#   pip install minigrid babyai
#
# =============================================================================

set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS

# CPU resource allocation for each environment worker
num_cpus_per_env_worker=0.1

# Training configuration
train_data_size=2
val_data_size=2
group_size=2
mode="mean_norm"  # "mean_norm" or "mean_std_norm"

# =============================================================================
# BabyAI Environment Configuration
# =============================================================================

# BabyAI environment name
# Available environments (examples):
#
# Navigation (GoTo) tasks - only use left, right, forward:
#   BabyAI-GoToRedBallGrey-v0  - Go to red ball, grey distractors
#   BabyAI-GoToRedBall-v0      - Go to red ball
#   BabyAI-GoToLocal-v0        - Go to nearby object
#   BabyAI-GoTo-v0             - Go to any object
#
# Pickup tasks - use left, right, forward, pickup:
#   BabyAI-PickupLoc-v0        - Pick up object at location
#   BabyAI-PickupDist-v0       - Pick up distant object
#
# Interaction tasks - may use toggle:
#   BabyAI-Open-v0             - Open doors
#   BabyAI-Unlock-v0           - Unlock doors with keys
#   BabyAI-OpenDoor-v0         - Open specific door
#
# Complex tasks:
#   BabyAI-PutNextLocal-v0     - Put object next to another
#   BabyAI-Synth-v0            - Synthesized complex tasks
#   BabyAI-BossLevel-v0        - Most challenging level

BABYAI_ENV_NAME="BabyAI-GoToRedBallGrey-v0"

# Visual mode (requires VLM model like Qwen2.5-VL)
# Set to true for image-based observation, false for text-based
BABYAI_VISUAL=false

# Maximum steps per episode (default varies by environment)
# GoTo tasks typically use 64, complex tasks may use more
MAX_STEPS=64

# History length for observation context
HISTORY_LENGTH=5

# =============================================================================
# Prepare data (only indicates modality and data size)
# =============================================================================

python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

# =============================================================================
# Run training
# =============================================================================

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct \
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
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=$ENGINE \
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
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    env.env_name=$BABYAI_ENV_NAME \
    env.babyai.visual=$BABYAI_VISUAL \
    env.babyai.max_steps=$MAX_STEPS \
    env.seed=0 \
    env.max_steps=$MAX_STEPS \
    env.history_length=$HISTORY_LENGTH \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_babyai' \
    trainer.experiment_name='gigpo_qwen2.5_1.5b_'${BABYAI_ENV_NAME} \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=100 \
    trainer.val_before_train=True $@
