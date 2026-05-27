#!/bin/bash

ENV="radar"
ALGO="rmappo"
EXP_NAME="run3"      # 👈 同样，只需改这里
NUM_AGENTS=3
HIDDEN_SIZE=256
LAYER_N=2


MODEL_DIR="./results/${ENV}/${ALGO}/${EXP_NAME}/models"

echo "📊 准备量化评估..."
echo "加载模型路径: ${MODEL_DIR}"

python scripts/eval.py \
    --env_name ${ENV} \
    --algorithm_name ${ALGO} \
    --model_dir ${MODEL_DIR} \
    --num_agents ${NUM_AGENTS} \
    --render_episodes 3 \
    --ifi 0.1 \
    --hidden_size ${HIDDEN_SIZE} \
    --layer_N ${LAYER_N} \