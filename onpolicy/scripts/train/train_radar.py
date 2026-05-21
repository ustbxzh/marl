import sys
import os
import numpy as np
import torch
import pathlib # 【新增】导入 pathlib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from onpolicy.config import get_config
from onpolicy.envs.agv_simple.radar_env import AGVRadarEnv
# 并在 env_fns 的构建中，将环境实例化改为 env = AGVRadarEnv(all_args.num_agents)
from onpolicy.runner.shared.agv_runner import AGVRunner as Runner

def parse_args(args, parser):
    parser.add_argument('--num_agents', type=int, default=3, help="number of players")
    all_args = parser.parse_known_args(args)[0]
    return all_args

def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            env = AGVRadarEnv(num_agents=all_args.num_agents)
            return env
        return init_env
    # 【重点升级】改用 SubprocVecEnv，真正释放 16 核物理性能
    from onpolicy.envs.env_wrappers import SubprocVecEnv
    return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    
    # 【核心修复 1】强制关闭在线 wandb 日志，改用本地 Tensorboard
    all_args.use_wandb = False
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    envs = make_train_env(all_args)
    eval_envs = make_train_env(all_args) 
    
    # 1. 定义基础路径，将不同环境和 train 分开
    base_dir = pathlib.Path("./results") / all_args.env_name / "train"
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. 遍历查找已有的 runX 文件夹
    exst_run_nums = []
    for folder in base_dir.iterdir():
        if folder.is_dir() and folder.name.startswith('run'):
            try:
                num = int(folder.name.replace('run', ''))
                exst_run_nums.append(num)
            except ValueError:
                continue
    
    # 3. 确定本次的自增序号
    if len(exst_run_nums) == 0:
        curr_run = 'run1'
    else:
        curr_run = f"run{max(exst_run_nums) + 1}"
        
    # 4. 生成最终的 Path 对象，并建立文件夹
    run_dir = base_dir / curr_run
    run_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"====== 🚀 本次训练数据已分配至独立目录: {run_dir} ======")
        
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": device,
        "run_dir": run_dir # 传入 Path 对象
    }
    
    runner = Runner(config)
    runner.run()
    
    envs.close()

if __name__ == "__main__":
    main(sys.argv[1:])