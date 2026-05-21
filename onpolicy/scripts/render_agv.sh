#!/bin/sh

# 【核心修复】强行指引系统优先使用 marl 虚拟环境下的最新版 C++ 动态库
export LD_LIBRARY_PATH=/home/dt/miniconda3/envs/marl/lib:$LD_LIBRARY_PATH
#!/bin/sh
# 想看哪个环境，就修改这个变量 (AGVSimple 或 AGVRadar)
env="AGVSimple"
algo="mappo"
exp="baseline_radar"
num_agents=3

# 指向你想渲染的那个模型的存放路径
MODEL_DIR="./results/AGVSimple/train/run4/models"

python render/render_agv.py \
    --env_name ${env} \
    --algorithm_name ${algo} \
    --experiment_name ${exp} \
    --num_agents ${num_agents} \
    --episode_length 200 \
    --model_dir ${MODEL_DIR}