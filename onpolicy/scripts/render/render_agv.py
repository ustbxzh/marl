#!/usr/bin/env python
import sys
import os
import numpy as np
from pathlib import Path
import torch

from onpolicy.config import get_config
from onpolicy.envs.env_wrappers import DummyVecEnv

# 【注意】保持与你 evaluate_agv.py 中相同的 Runner 导入路径
from onpolicy.runner.shared.agv_runner import AGVRunner as Runner

def make_render_env(all_args):
    def get_env_fn(rank):
        def init_env():
            # 【核心改动：动态路由环境】
            if all_args.env_name == "AGVSimple":
                from onpolicy.envs.agv_simple.agv_env import AGVSimpleEnv as Env
            elif all_args.env_name == "AGVRadar":
                from onpolicy.envs.agv_simple.radar_env import AGVSimpleEnv as Env
            else:
                raise NotImplementedError(f"未知环境类型: {all_args.env_name}，请在 render 代码中注册！")
            
            env = Env(all_args.num_agents)
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env
        return init_env
    # 渲染时强制只开 1 个环境
    return DummyVecEnv([get_env_fn(0)])

def main(args):
    parser = get_config()
    parser.add_argument('--num_agents', type=int, default=3, help="number of agents")
    all_args = parser.parse_known_args(args)[0]

    # 1. 强制设定渲染相关的核心参数
    all_args.use_wandb = False
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = 1
    all_args.use_render = True    # 开启渲染模式
    all_args.save_gifs = True     # 允许保存 GIF
    
    if all_args.model_dir is None:
        raise ValueError("请在命令行中提供 --model_dir！")

    # 2. 初始化环境与 Runner
    render_envs = make_render_env(all_args)
    config = {
        "all_args": all_args,
        "envs": render_envs,
        "eval_envs": render_envs,
        "num_agents": all_args.num_agents,
        "device": torch.device("cuda" if all_args.cuda else "cpu"),
        "run_dir": Path(all_args.model_dir).parent
    }
    
    runner = Runner(config)
    runner.restore(all_args.model_dir) 
    
    print(f"\n====== 🎬 开始渲染 {all_args.env_name} 环境 ======")
    print(f"载入模型: {all_args.model_dir}")
    
    # 3. 调用 on-policy 框架自带的 render 函数，或者执行你自己手写的渲染循环
    # (如果你的 AGVRunner 里重写了 render 方法，这里直接调用即可)
    runner.render()
    
    print(f"====== ✅ 渲染完成！请去 results 目录下查看生成的 GIF ======\n")

if __name__ == "__main__":
    main(sys.argv[1:])