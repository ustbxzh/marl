#!/bin/sh
env="AGVRadar"
algo="mappo"
exp="baseline"
num_agents=3

# 【必须修改】指向你刚训练好的模型的 /models 文件夹
MODEL_DIR="./results/AGVRadar/train/run1/models"

# 执行跑分测试
python eval/eval_agv.py \
    --env_name ${env} \
    --algorithm_name ${algo} \
    --experiment_name ${exp} \
    --num_agents ${num_agents} \
    --episode_length 200 \
    --model_dir ${MODEL_DIR}