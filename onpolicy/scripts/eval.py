import sys
import os
import numpy as np
from pathlib import Path
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config_new import get_config
from onpolicy.envs.env_wrappers import DummyVecEnv

def make_eval_env(all_args):
    """评估时强制单线程，确保数据统计准确无误"""
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "agv":
                from onpolicy.envs.tasks.basic_env import AGVBasicTaskEnv
                env = AGVBasicTaskEnv(num_agents=all_args.num_agents, args=all_args)
            elif all_args.env_name == "radar":
                from onpolicy.envs.tasks.radar_env import AGVRadarTaskEnv
                env = AGVRadarTaskEnv(num_agents=all_args.num_agents, args=all_args)
            else:
                raise NotImplementedError(f"未知环境类型: {all_args.env_name}")
            
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(0)])

def main(args):
    parser = get_config()
    all_args = parser.parse_known_args(args)[0]

    # 强制设定评估相关的核心参数
    all_args.use_wandb = False
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = 1
    all_args.use_render = False 
    
    if all_args.model_dir is None:
        raise ValueError("请在命令行中通过 --model_dir 提供训练好的权重路径！")

    device = torch.device("cuda:0" if all_args.cuda and torch.cuda.is_available() else "cpu")
    eval_envs = make_eval_env(all_args)
    
    config = {
        "all_args": all_args,
        "envs": eval_envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": device,
        "run_dir": Path(all_args.model_dir).parent
    }
    
    # 动态加载正确的 Runner
    if all_args.algorithm_name in ["rmappo", "mappo"]:
        from onpolicy.runner.shared.agv_runner import AGVRunner as Runner
    else:
        raise NotImplementedError
    
    runner = Runner(config)
    runner.restore(all_args.model_dir) # 自动加载权重
    
    print(f"\n====== 开始执行高精度评估测试 ======")
    print(f"载入模型: {all_args.model_dir}")
    
    # 核心统计字典
    test_episodes = 100
    metrics = {
        'success_count': 0,
        'total_collisions': 0,
        'makespan_list': [],
        'energy_list': []
    }

    # 评估主循环
    for ep in range(test_episodes):
        obs = eval_envs.reset()
        rnn_states = np.zeros((1, all_args.num_agents, runner.recurrent_N, runner.hidden_size), dtype=np.float32)
        masks = np.ones((1, all_args.num_agents, 1), dtype=np.float32)
        
        ep_collisions = 0
        ep_energy = 0.0
        makespan = all_args.episode_length
        success = False
        
        for step in range(all_args.episode_length):
            runner.trainer.prep_rollout()
            # 开启 deterministic=True 选取绝对最优动作
            eval_action, rnn_states = runner.trainer.policy.act(
                np.concatenate(obs), 
                np.concatenate(rnn_states), 
                np.concatenate(masks), 
                deterministic=True
            )
            
            eval_actions = np.array(np.split(eval_action.detach().cpu().numpy(), 1))
            rnn_states = np.array(np.split(rnn_states.detach().cpu().numpy(), 1))
            
            obs, rewards, dones, infos = eval_envs.step(eval_actions)
            
            # 提取黑匣子数据
            step_collisions = sum([info['collision_flag'] for info in infos[0]])
            ep_collisions += step_collisions
            
            step_energy = sum([info['v_energy'] + info['w_energy'] for info in infos[0]])
            ep_energy += step_energy
            
            if all([info['success_flag'] == 1 for info in infos[0]]) and not success:
                makespan = step + 1
                success = True
                
        if success:
            metrics['success_count'] += 1
        metrics['total_collisions'] += ep_collisions
        metrics['makespan_list'].append(makespan)
        metrics['energy_list'].append(ep_energy)
        
        sys.stdout.write(f"\r测试进度: [{ep+1}/{test_episodes}]")
        sys.stdout.flush()

    print("\n\n" + "="*60)
    print(f"📊 【雷达环境评估报告】 {all_args.algorithm_name} (测试 {test_episodes} 局)")
    print("="*60)
    print(f"Success Rate (SR)\t{metrics['success_count'] / test_episodes * 100:.1f} %\t\t(无碰且到达)")
    print(f"Collision Rate (CR)\t{metrics['total_collisions'] / test_episodes:.2f} 次/局\t\t(全过程碰撞数)")
    print(f"Makespan (任务耗时)\t{np.mean(metrics['makespan_list']):.1f} 步\t\t(std: {np.std(metrics['makespan_list']):.1f})")
    print(f"Energy (能耗总计)\t{np.mean(metrics['energy_list']):.1f}\t\t(std: {np.std(metrics['energy_list']):.1f})")
    print("="*60 + "\n")
    
    eval_envs.close()

if __name__ == "__main__":
    main(sys.argv[1:])