# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is **Verl-Agent**, an LLM agent training framework implementing **GiGPO** (Group-in-Group Policy Optimization, NeurIPS 2025). It extends the [verl](https://github.com/volcengine/verl) framework with multi-turn interactive rollout, supporting environments like ALFWorld, WebShop, and BabyAI.

The key innovation is group-based advantage estimation at both episode-level and step-level, enabling efficient RL training of LLM agents without a critic network.

## Running Training

### Data Preparation (required before training)
```bash
python3 -m examples.data_preprocess.prepare --mode 'text' --train_data_size 16 --val_data_size 128
```

### Launch Training
```bash
# ALFWorld (2 GPUs, 1.5B model)
bash examples/gigpo_trainer/run_alfworld.sh

# WebShop (4 GPUs, A800, with inverse dynamics + SFT)
bash examples/gigpo_trainer/run_webshop_A800.sh

# BabyAI
bash examples/gigpo_trainer/run_babyai_A800.sh

# Background via tmux
bash run_in_tmux.sh
```

### Key Training Entry Point
```bash
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    env.env_name=alfworld/AlfredTWEnv \
    env.max_steps=50 \
    env.rollout.n=8 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
    trainer.n_gpus_per_node=4 \
    ...
```

All hyperparameters are passed via Hydra overrides. Default config: `verl/trainer/config/ppo_trainer.yaml`.

### Monitoring
```bash
tail -f logs/train_*.log
bash monitor_verl.sh
```

## Architecture

### Core Training Loop (`verl/trainer/ppo/ray_trainer.py`)
The `RayPPOTrainer` orchestrates everything via Ray. Each training step:
1. Calls `vanilla_multi_turn_loop()` in `rollout_loop.py` to collect trajectories
2. Optionally runs state prediction and inverse dynamics inference
3. Computes GiGPO/GRPO advantages via `gigpo/core_gigpo.py`
4. Updates the actor with PPO/SFT

### Multi-Turn Rollout (`agent_system/multi_turn_rollout/rollout_loop.py`)
`TrajectoryCollector` manages the step-by-step interaction loop:
- Formats observations into prompts using environment-specific templates
- Calls `actor_rollout_wg.generate_sequences()` for action generation
- Steps the environment, collects `(state, action, next_state, reward)` tuples
- Handles state prediction (next-state forecasting) and inverse dynamics (action inference from state transitions)

### Environment System (`agent_system/environments/`)
- `env_manager.py`: Environment-specific manager classes (e.g., `WebshopEnvironmentManager`, `AlfWorldEnvironmentManager`)
- `env_package/`: Per-environment implementations (ALFWorld, WebShop, BabyAI, Search, Sokoban)
- `prompts/`: Per-environment prompt templates (`webshop.py`, `alfworld.py`, `babyai.py`)
  - Each environment has: main action template, state prediction template, inverse dynamics template

### GiGPO Algorithm (`gigpo/core_gigpo.py`)
- Episode-level grouping: multiple rollouts per task share a group baseline
- Step-level grouping: steps with identical states across group members form sub-groups
- `compute_step_discounted_returns()`: computes discounted returns per step
- `are_similar()`: text similarity for grouping states

### Inverse Dynamics (optional, `verl/workers/inverse_dynamics/`)
When `algorithm.use_inverse_dynamics=True`, a separate LoRA adapter (or the actor itself via `use_separate_model=False`) learns to infer which action caused a state transition. Training data (`data_out/inverse/`) is accumulated in `ray_trainer.py`'s SFT buffer and written as JSON each update round.

### Data Flow
```
Parquet files (prompts)
    → RayPPOTrainer
    → TrajectoryCollector (multi-turn rollout)
    → DataProto (tensor_batch + non_tensor_batch)
    → GiGPO advantage computation
    → Actor PPO update
```

`DataProto` is the core data structure carrying both tensor fields (`input_ids`, `attention_mask`, `token_level_rewards`) and non-tensor fields (`goal`, `current_state`, `admissible_actions`, `action`).

## Key Configuration Parameters

| Parameter | Description |
|-----------|-------------|
| `algorithm.adv_estimator` | `gigpo`, `grpo`, `ppo`, `rloo`, `dapo` |
| `algorithm.use_inverse_dynamics` | Enable inverse dynamics model |
| `algorithm.state_prediction_enable` | Enable next-state prediction |
| `algorithm.sft.enable` | Enable SFT training of inverse dynamics |
| `algorithm.sft.update_freq` | How often (steps) to run SFT update |
| `algorithm.sft.buffer_sample_size` | Samples drawn from SFT buffer per update |
| `algorithm.gigpo.mode` | `mean_norm` or `mean_std_norm` |
| `env.rollout.n` | Group size (number of rollouts per task) |
| `inverse_dynamics.use_separate_model` | Separate model vs shared actor LoRA |
| `actor_rollout_ref.model.lora_rank` | LoRA rank (0 = full fine-tuning) |

## SFT Data Output

When `algorithm.sft.enable=True`, each SFT update round saves sampled trajectory data to:
```
data_out/inverse/step_{global_step}_{timestamp}.json
```
Each record contains: `goal`, `current_state`, `admissible_actions`, `next_state_gt`, `state_delta_gt`, `action`.

## Environment-Specific Notes

**WebShop**: Uses `state_delta` (single-field change dict) instead of full `next_state` in inverse dynamics prompts. Max steps: 15. Requires Java (`JAVA_TOOL_OPTIONS` env var limits JVM threads). Uses `NCCL_P2P_DISABLE=1` on A800.

**ALFWorld**: Uses full `next_state` in inverse dynamics prompts. Max steps: 50. State tracked via `IncrementalStateManager`.

**BabyAI**: Grid-world navigation. State is agent position + front cell.

## Important Environment Variables (for WebShop on A800)
```bash
export OMP_NUM_THREADS=1
export NCCL_P2P_DISABLE=1
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:ParallelGCThreads=1"
export VLLM_ATTENTION_BACKEND=XFORMERS
```
