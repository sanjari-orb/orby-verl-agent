#!/bin/bash
set -x
ENGINE=${1:-vllm}

# Kill all chrome processes
pkill chrome

# Clear debug folder
DEBUG_DIR=s3://orby-llm/debug_output/debug_run_1
aws s3 rm --recursive $DEBUG_DIR

# Environment and training parameters
train_data_size=32
val_data_size=8
group_size=2

# We only use data preparation to indicate the modality and the data size.
python3 -m examples.data_preprocess.prepare_subtask \
    --train_data_size 16 \
    --val_data_size 16 \
    --task_set full_eval_set

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    algorithm.lam=0.95 \
    algorithm.gamma=1.0 \
    data.train_files=$HOME/data/verl-agent/subtask/train.parquet \
    data.val_files=$HOME/data/verl-agent/subtask/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=7680 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.shuffle=True \
    +data.debug_dir=$DEBUG_DIR \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-VL-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    +actor_rollout_ref.rollout.limit_images=3 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.temperature=0.3 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.15 \
    +actor_rollout_ref.actor.set_invalid_action_value_to_zero=False \
    +actor_rollout_ref.actor.shuffle_ppo_step_data=True \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=False \
    critic.model.path=Qwen/Qwen2.5-VL-3B-Instruct \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=1 \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    +critic.model.fsdp_config.model_dtype=bfloat16 \
    +critic.shuffle_ppo_step_data=True \
    algorithm.use_kl_in_reward=False \
    env.env_name=Subtask \
    env.seed=0 \
    env.max_steps=15 \
    +env.env_kwargs.headless=true \
    +env.env_kwargs.viewport_width=1280 \
    +env.env_kwargs.viewport_height=859 \
    +env.env_kwargs.allow_multiple_actions=true \
    +env.env_kwargs.static_port=3000 \
    +env.env_kwargs.timeout_seconds=30 \
    env.rollout.n=$group_size \
    +env.agent_version=sva_v4 \
    +env.plot_coordinates=False \
    +env.concurrent_envs=64 \
    trainer.critic_warmup=5 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_agent_subtask' \
    trainer.experiment_name='ppo_subtask' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=100 \
    trainer.val_before_train=False $@
