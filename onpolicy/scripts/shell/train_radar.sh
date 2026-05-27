#!/bin/bash

# ========================================
# 实验核心参数配置区
# ========================================
ENV="radar"
ALGO="rmappo"
NUM_AGENTS=3
EXP_NAME="run3"  
SEED=1

THREADS=64
TRAIN_THREADS=16

# ========================================
# 神经网络与强化学习超参数
# ========================================
LR=3e-4                     # 稍微调低学习率，因为 batch 变大了
PPO_EPOCH=15                # 每次拿到的经验数据复用的轮数
MINI_BATCH=8                # 数据量极大，分 8 个 mini-batch 送给显卡，吃满 RTX6000 算力
HIDDEN_SIZE=256             # 从 64 扩宽到 256，增强大脑的容量，对于解决多智能体避障极度有帮助
LAYER_N=2                   # 加深网络层数
EPISODE_LENGTH=250          # 放宽步数，给网络更多的探索时间

echo "🚀 [Beast Mode] 准备启动极致性能训练..."
echo "硬件目标: 64 并行环境 | 256 维隐层 | RTX 6000 算力拉满"

python scripts/train.py \
    --env_name ${ENV} \
    --algorithm_name ${ALGO} \
    --experiment_name ${EXP_NAME} \
    --num_agents ${NUM_AGENTS} \
    --seed ${SEED} \
    --lr ${LR} \
    --n_rollout_threads ${THREADS} \
    --n_training_threads ${TRAIN_THREADS} \
    --ppo_epoch ${PPO_EPOCH} \
    --num_mini_batch ${MINI_BATCH} \
    --hidden_size ${HIDDEN_SIZE} \
    --layer_N ${LAYER_N} \
    --episode_length ${EPISODE_LENGTH} \
    --use_linear_lr_decay