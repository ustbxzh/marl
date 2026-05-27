#!/bin/bash

export LD_LIBRARY_PATH="/home/dt/miniconda3/envs/marl/lib:$LD_LIBRARY_PATH"

ENV="radar"
ALGO="rmappo"
EXP_NAME="run3"  
NUM_AGENTS=3
HIDDEN_SIZE=256
LAYER_N=2

MODEL_DIR="./results/${ENV}/${ALGO}/${EXP_NAME}/models"

echo "准备渲染动画..."
echo "加载模型路径: ${MODEL_DIR}"

python scripts/render.py \
    --env_name ${ENV} \
    --algorithm_name ${ALGO} \
    --model_dir ${MODEL_DIR} \
    --num_agents ${NUM_AGENTS} \
    --hidden_size ${HIDDEN_SIZE} \
    --layer_N ${LAYER_N} \
    --render_episodes 3 \
    --ifi 0.1