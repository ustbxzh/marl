# filepath: scripts/train.py
import sys
import os
import setproctitle
import torch
import numpy as np

# 将项目根目录加入环境变量，防止模块找不到
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config_new import get_config
from onpolicy.envs.env_wrappers import DummyVecEnv, SubprocVecEnv

def make_train_env(all_args):
    """工厂函数：根据配置动态加载训练环境"""
    def get_env_fn(rank):
        def init_env():
            # [环境路由] - 统一从 tasks 目录加载
            if all_args.env_name == "agv":
                from onpolicy.envs.tasks.basic_env import AGVBasicTaskEnv
                env = AGVBasicTaskEnv(num_agents=all_args.num_agents, args=all_args)
            elif all_args.env_name == "radar":
                from onpolicy.envs.tasks.radar_env import AGVRadarTaskEnv
                env = AGVRadarTaskEnv(num_agents=all_args.num_agents, args=all_args)
            else:
                raise NotImplementedError(f"不支持的环境类型: {all_args.env_name}")
            
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    
    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def main(args):
    # 1. 解析参数
    parser = get_config()
    all_args = parser.parse_known_args(args)[0]

    # 2. 基础设置 (CUDA, Seed)
    if all_args.cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    np.random.seed(all_args.seed)
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)

    # 设置进程名称便于监控
    setproctitle.setproctitle("-".join([
        all_args.env_name, 
        all_args.algorithm_name, 
        all_args.experiment_name
    ]) + "@" + all_args.user_name)

# 3. 创建环境
    envs = make_train_env(all_args)
    # [修复 1] 补充评估环境 (暂时复用 make_train_env 来创建评估环境实例)
    eval_envs = make_train_env(all_args) 

    # [修复 2] 动态生成实验的日志存储路径 (BaseRunner 需要用它来保存 Tensorboard 和模型)
    from pathlib import Path
    run_dir = Path(f"./results/{all_args.env_name}/{all_args.algorithm_name}/{all_args.experiment_name}")
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # 4. [算法路由] 动态加载 Runner
    # [修复 3] 补全 BaseRunner 初始化所需的全部 key
    config = {
        "all_args": all_args, 
        "envs": envs, 
        "eval_envs": eval_envs,       # BaseRunner 必须的键
        "num_agents": all_args.num_agents, # BaseRunner 必须的键
        "device": device,
        "run_dir": run_dir            # BaseRunner 必须的键
    }
    
    if all_args.algorithm_name in ["rmappo", "mappo"]:
        from onpolicy.runner.shared.agv_runner import AGVRunner as Runner
    elif all_args.algorithm_name == "mat":
        raise NotImplementedError("MAT runner 尚未完全接入统一入口")
    else:
        raise NotImplementedError(f"不支持的算法: {all_args.algorithm_name}")

    # 5. 实例化并运行
    print(f"🚀 开始训练! 算法: {all_args.algorithm_name} | 环境: {all_args.env_name} | 智能体数: {all_args.num_agents}")
    runner = Runner(config)
    runner.run()
    
    # 6. 善后
    envs.close()
    eval_envs.close() # 别忘了关闭评估环境
    # runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
    # runner.writter.close()

if __name__ == "__main__":
    main(sys.argv[1:])