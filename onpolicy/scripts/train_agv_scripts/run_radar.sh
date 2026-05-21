#!/bin/sh
   env="AGVRadar"            # 更改环境名称标记
   algo="mappo"
   exp="baseline_radar"   # 更改实验名称，这样输出的日志和模型就会保存在新文件夹里！
   num_agents=3

python train/train_radar.py \
    --env_name ${env} \
    --algorithm_name ${algo} \
    --experiment_name ${exp} \
    --num_agents ${num_agents} \
    --n_rollout_threads 128 \
    --n_eval_rollout_threads 16 \
    --n_training_threads 32 \
    --episode_length 200 \
    --num_env_steps 20000000 \
    --ppo_epoch 15 \
    --num_mini_batch 2 \
    --lr 5e-4 \
    --critic_lr 5e-4 \
    --use_ReLU \
    --user_name "dt" \
    --cuda