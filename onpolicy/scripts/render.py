import sys
import os
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config_new import get_config
from onpolicy.envs.env_wrappers import DummyVecEnv

def make_render_env(all_args):
    """渲染时，强制只使用单线程环境"""
    def get_env_fn(rank):
        def init_env():
            # 使用新的环境路由
            if all_args.env_name == "agv":
                from onpolicy.envs.tasks.basic_env import AGVBasicTaskEnv
                env = AGVBasicTaskEnv(num_agents=all_args.num_agents, args=all_args)
            elif all_args.env_name == "radar":
                from onpolicy.envs.tasks.radar_env import AGVRadarTaskEnv
                env = AGVRadarTaskEnv(num_agents=all_args.num_agents, args=all_args)
            else:
                raise NotImplementedError(f"不支持的环境: {all_args.env_name}")
            
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(0)])

def main(args):
    parser = get_config()
    all_args = parser.parse_known_args(args)[0]

    # 强制修改适合渲染的参数
    all_args.use_render = True
    all_args.n_rollout_threads = 1 # 渲染必须单线程
    all_args.save_gifs = True      # 强制保存 GIF
    
    # 检查是否传入了模型路径
    if all_args.model_dir is None:
        raise ValueError("请使用 --model_dir 指定训练好的模型所在的文件夹路径！")

    device = torch.device("cuda:0" if all_args.cuda and torch.cuda.is_available() else "cpu")

    envs = make_render_env(all_args)
    
    # 伪造一个 run_dir 给 Runner 用于存放结果
    from pathlib import Path
    run_dir = Path(all_args.model_dir).parent

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": envs, # Runner 初始化需要，占位
        "num_agents": all_args.num_agents,
        "device": device,
        "run_dir": run_dir
    }

    print(f"🎬 开始渲染! 模型路径: {all_args.model_dir}")
    from onpolicy.runner.shared.agv_runner import AGVRunner
    
    # 初始化 Runner，由于 config['all_args'].model_dir 有值，Runner 会自动加载模型权重！
    runner = AGVRunner(config)
    runner.render()
    
    envs.close()

if __name__ == "__main__":
    main(sys.argv[1:])