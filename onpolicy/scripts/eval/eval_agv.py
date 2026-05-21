#!/usr/bin/env python
import sys
import os
import numpy as np
from pathlib import Path
import torch

# 导入 on-policy 框架的配置和环境
from onpolicy.config import get_config
from onpolicy.envs.env_wrappers import DummyVecEnv

# 【注意】这里请根据你的实际结构修改 Runner 的导入路径
# 如果你使用的是 shared 目录下的 base_runner 或者你自定义的 agv_runner，请导入它
from onpolicy.runner.shared.agv_runner import AGVRunner as Runner

def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            # 根据 Shell 脚本传进来的 --env_name 动态决定导入哪个环境
            if all_args.env_name == "AGVSimple":
                from onpolicy.envs.agv_simple.agv_env import AGVSimpleEnv as Env
            elif all_args.env_name == "AGVRadar":
                from onpolicy.envs.agv_simple.radar_env import AGVSimpleEnv as Env
            # 预留给未来的扩展
            elif all_args.env_name == "AGVDiffusion":
                pass # from onpolicy.envs.agv_simple.agv_diffusion_env import ...
            else:
                raise NotImplementedError(f"未知环境类型: {all_args.env_name}，请在 evaluate 代码中注册！")
            
            # 统一实例化
            env = Env(all_args.num_agents)
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env
        return init_env
    # 为了统计方便，评估时我们强行只开 1 个环境跑 100 遍
    return DummyVecEnv([get_env_fn(0)])

def main(args):
    parser = get_config()
    parser.add_argument('--num_agents', type=int, default=3, help="number of agents")
    
    all_args = parser.parse_known_args(args)[0]

    # 【核心修复】：强制关闭 wandb（跑分评估完全在本地进行，不需要连接云端）
    all_args.use_wandb = False
    # 1. 强制设定评估相关的核心参数
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = 1
    all_args.use_render = False # 跑分不需要渲染动画，追求极致速度
    
    if all_args.model_dir is None:
        raise ValueError("请在命令行中通过 --model_dir 提供训练好的权重路径！")

    # 2. 初始化环境与 Runner
    eval_envs = make_eval_env(all_args)
    config = {
        "all_args": all_args,
        "envs": eval_envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": torch.device("cuda" if all_args.cuda else "cpu"),
        "run_dir": Path(all_args.model_dir).parent
    }
    
    runner = Runner(config)
    runner.restore(all_args.model_dir)# 自动加载 all_args.model_dir 下的 actor.pt
    
    print(f"\n====== 开始执行评估测试 ======")
    print(f"载入模型: {all_args.model_dir}")
    
    # 3. 核心统计字典 (Accumulator)
    test_episodes = 100
    metrics = {
        'success_count': 0,
        'total_collisions': 0,
        'makespan_list': [],
        'energy_list': [],
        'formation_errors': [] # 为刚性编队预留
    }

    # 4. 评估主循环
    for ep in range(test_episodes):
        obs = eval_envs.reset()
        # 初始化 RNN 隐藏状态和 Masks
        rnn_states = np.zeros((1, all_args.num_agents, runner.recurrent_N, runner.hidden_size), dtype=np.float32)
        masks = np.ones((1, all_args.num_agents, 1), dtype=np.float32)
        
        ep_collisions = 0
        ep_energy = 0.0
        makespan = all_args.episode_length
        success = False
        
        for step in range(all_args.episode_length):
            # 获取确定性动作 (deterministic=True 极其重要！)
            runner.trainer.prep_rollout()
            eval_actions, rnn_states = runner.trainer.policy.act(
                np.concatenate(obs), 
                np.concatenate(rnn_states), 
                np.concatenate(masks), 
                deterministic=True  # 关闭高斯噪声，选取概率最大的绝对最优动作
            )
            
            eval_actions = np.array(np.split(eval_actions.detach().cpu().numpy(), 1))
            # 【新增修复】：把隐状态也从 GPU Tensor 变回 Numpy 数组，防止下一次循环报错
            rnn_states = np.array(np.split(rnn_states.detach().cpu().numpy(), 1))
            
            # 与环境交互
            obs, rewards, dones, infos = eval_envs.step(eval_actions)
            
            # 提取 infos 里的黑匣子数据
            step_collisions = sum([info['collision_flag'] for info in infos[0]])
            ep_collisions += step_collisions
            
            step_energy = sum([info['v_energy'] + info['w_energy'] for info in infos[0]])
            ep_energy += step_energy
            
            # 【预留】在这里可以获取 infos[0][i]['pos'] 计算三机的刚性误差
            
            # 如果全部到达，记录完工时间
            if all([info['success_flag'] == 1 for info in infos[0]]) and not success:
                makespan = step + 1
                success = True
                
        # 单局结算
        if success:
            metrics['success_count'] += 1
        metrics['total_collisions'] += ep_collisions
        metrics['makespan_list'].append(makespan)
        metrics['energy_list'].append(ep_energy)
        
        # 打印进度条
        sys.stdout.write(f"\r测试进度: [{ep+1}/{test_episodes}]")
        sys.stdout.flush()

    # 5. 生成论文数据表格
    print("\n\n" + "="*50)
    print(f"📊 【基线评估报告】 MAPPO (测试 {test_episodes} 局)")
    print("="*50)
    print(f"指标名称\t\t平均值\t\t方差/说明")
    print("-" * 50)
    print(f"Success Rate (SR)\t{metrics['success_count'] / test_episodes * 100:.1f} %\t\t(无碰且到达)")
    print(f"Collision Rate (CR)\t{metrics['total_collisions'] / test_episodes:.2f} 次/局\t\t(全过程碰撞数)")
    print(f"Makespan (效率)\t\t{np.mean(metrics['makespan_list']):.1f} 步\t\t(std: {np.std(metrics['makespan_list']):.1f})")
    print(f"Energy (能耗与平滑)\t{np.mean(metrics['energy_list']):.1f}\t\t(std: {np.std(metrics['energy_list']):.1f})")
    print("="*50 + "\n")

if __name__ == "__main__":
    main(sys.argv[1:])