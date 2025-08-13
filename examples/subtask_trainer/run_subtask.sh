#!/bin/bash
# Example script for training agents on subtask environments
# This script demonstrates how to use the subtask environment with GiGPO

# Set environment variables
export PYTHONPATH="/repo/digital-agent:/repo/verl-agent:$PYTHONPATH"

# Configuration for subtask environment training
ENV_NAME="subtask"
SEED=42
TRAIN_BATCH_SIZE=2
VAL_BATCH_SIZE=1
MAX_STEPS=20
HISTORY_LENGTH=3

# Model configuration  
MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"
TEMPERATURE=0.7
MAX_TOKENS=512

# Training configuration
LEARNING_RATE=1e-6
TRAIN_EPISODES=100
EVAL_EPISODES=10

# Create config file
cat > subtask_config.yaml << EOF
# Subtask Environment Training Configuration
env:
  env_name: "${ENV_NAME}"
  seed: ${SEED}
  max_steps: ${MAX_STEPS}
  history_length: ${HISTORY_LENGTH}
  headless: true
  viewport_width: 1280
  viewport_height: 720
  action_subsets: ["coord", "click", "type", "scroll", "key"]
  allow_multiple_actions: false
  static_port: 3000

data:
  train_batch_size: ${TRAIN_BATCH_SIZE}
  val_batch_size: ${VAL_BATCH_SIZE}
  train_episodes: ${TRAIN_EPISODES}
  eval_episodes: ${EVAL_EPISODES}

model:
  name: "${MODEL_NAME}"
  temperature: ${TEMPERATURE}
  max_tokens: ${MAX_TOKENS}

training:
  learning_rate: ${LEARNING_RATE}
  algorithm: "gigpo"
  
rollout:
  n: 2  # Number of rollouts per environment for group-based algorithms

logging:
  wandb_project: "verl-agent-subtask"
  save_interval: 10
EOF

echo "Starting subtask environment training with GiGPO..."
echo "Config file: subtask_config.yaml"
echo "Environment: ${ENV_NAME}"
echo "Model: ${MODEL_NAME}"

# Note: This would run the actual training if all dependencies are installed
# python -m verl.trainer.main_ppo --config subtask_config.yaml

echo ""
echo "To run this training, ensure you have:"
echo "1. Installed verl-agent dependencies (pip install -e . in verl-agent/)"
echo "2. Installed digital-agent dependencies (pip install -r requirements.txt in digital-agent/)"  
echo "3. Set up BrowserGym environments (run setup_browsergym.sh in digital-agent/)"
echo "4. Configured Ray cluster if using distributed training"
echo ""
echo "Then run: python -m verl.trainer.main_ppo --config subtask_config.yaml"