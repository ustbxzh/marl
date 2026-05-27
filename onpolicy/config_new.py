import argparse

def get_config():
    """
    统一的参数解析器。
    按功能模块划分参数，便于后续阅读和扩展。
    """
    parser = argparse.ArgumentParser(
        description="AGV MARL Unified Trainer", formatter_class=argparse.RawDescriptionHelpFormatter)

    # ================= 1. 核心运行参数 (Core) =================
    parser.add_argument("--algorithm_name", type=str, default="rmappo", 
                        choices=["rmappo", "mappo", "happo", "mat"], help="选择要训练的算法")
    parser.add_argument("--env_name", type=str, default="agv", 
                        choices=["agv", "radar", "mpe"], help="选择仿真环境")
    parser.add_argument("--experiment_name", type=str, default="check", help="实验名称，用于日志命名")
    parser.add_argument("--seed", type=int, default=1, help="随机种子，保证可复现性")
    parser.add_argument("--cuda", action='store_false', default=True, help="是否使用GPU")
    parser.add_argument("--cuda_deterministic", action='store_false', default=True, help="是否使用确定性CuDNN")
    parser.add_argument("--n_training_threads", type=int, default=1, help="Pytorch 训练线程数")
    parser.add_argument("--n_rollout_threads", type=int, default=1, help="并行收集数据的环境数量")
    parser.add_argument("--n_eval_rollout_threads", type=int, default=1, help="评估时的并行环境数") # [新增]
    parser.add_argument("--n_render_rollout_threads", type=int, default=1, help="渲染时的并行环境数") # [新增]
    parser.add_argument("--num_env_steps", type=int, default=int(10e6), help='总共训练的环境步数') # [新增]
    
    # ================= 2. AGV 环境专属参数 (Env) =================
    parser.add_argument("--num_agents", type=int, default=3, help="AGV 智能体的数量")
    parser.add_argument("--episode_length", type=int, default=200, help="每个 episode 的最大步数")
    parser.add_argument("--use_obs_instead_of_state", action='store_true', default=False, help="是否用拼接的局部观测代替全局状态") # [新增]
    
# ================= 3. 网络与强化学习参数 (RL & Network) =================
    parser.add_argument("--share_policy", action='store_false', default=True, help="是否共享策略网络")
    parser.add_argument("--use_centralized_V", action='store_false', default=True, help="是否使用中心化 Critic")
    
    # -- 优化器与学习率 --
    parser.add_argument("--lr", type=float, default=5e-4, help="Actor 学习率")
    parser.add_argument("--critic_lr", type=float, default=5e-4, help="Critic 学习率")
    parser.add_argument("--opti_eps", type=float, default=1e-5, help="RMSprop 优化器 epsilon")
    parser.add_argument("--weight_decay", type=float, default=0, help="权重衰减")
    parser.add_argument("--use_linear_lr_decay", action='store_true', default=False, help="是否使用学习率线性衰减")
    
    # -- 网络架构与初始化 --
    parser.add_argument("--hidden_size", type=int, default=64, help="MLP 隐藏层维度")
    parser.add_argument("--layer_N", type=int, default=1, help="网络层数")
    parser.add_argument("--stacked_frames", type=int, default=1, help="堆叠的帧数") 
    parser.add_argument("--use_stacked_frames", action='store_true', default=False, help="是否使用帧堆叠")
    parser.add_argument("--use_ReLU", action='store_false', default=True, help="是否使用 ReLU 激活函数")
    parser.add_argument("--use_feature_normalization", action='store_false', default=True, help="是否对输入应用 LayerNorm")
    parser.add_argument("--use_orthogonal", action='store_false', default=True, help="是否使用正交初始化")
    parser.add_argument("--gain", type=float, default=0.01, help="最后一层 action layer 的 gain")
    
    # -- RNN 相关 --
    parser.add_argument("--use_naive_recurrent_policy", action='store_true', default=False, help="是否使用朴素 RNN")
    parser.add_argument("--use_recurrent_policy", action='store_false', default=True, help="是否使用 RNN 策略")
    parser.add_argument("--recurrent_N", type=int, default=1, help="RNN 的隐藏层数")
    parser.add_argument("--data_chunk_length", type=int, default=10, help="RNN 训练的 chunk 长度")
    
    # -- PPO 核心算法参数 --
    parser.add_argument("--ppo_epoch", type=int, default=15, help="PPO 更新轮数")
    parser.add_argument("--num_mini_batch", type=int, default=1, help="PPO mini-batch 数量")
    parser.add_argument("--clip_param", type=float, default=0.2, help="PPO 截断参数")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="熵正则化权重")
    parser.add_argument("--value_loss_coef", type=float, default=1, help="Value loss 权重")
    parser.add_argument("--use_max_grad_norm", action='store_false', default=True, help="是否裁剪梯度")
    parser.add_argument("--max_grad_norm", type=float, default=10.0, help="最大梯度范数")
    
    # -- GAE 与 Advantage 计算 --
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    parser.add_argument("--use_gae", action='store_false', default=True, help="是否使用 GAE")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda 参数")
    parser.add_argument("--use_proper_time_limits", action='store_true', default=False, help="是否考虑时间截断计算 Return")
    
    # -- Loss 计算细节 (Mask, PopArt, Huber) --
    parser.add_argument("--use_popart", action='store_true', default=False, help="是否使用 PopArt")
    parser.add_argument("--use_valuenorm", action='store_false', default=True, help="是否使用 Value Normalization")
    parser.add_argument("--use_value_active_masks", action='store_false', default=True, help="是否 mask 掉无用的 value loss")
    parser.add_argument("--use_policy_active_masks", action='store_false', default=True, help="是否 mask 掉无用的 policy loss")
    parser.add_argument("--use_huber_loss", action='store_false', default=True, help="是否使用 Huber loss")
    parser.add_argument("--huber_delta", type=float, default=10.0, help="Huber loss 的 delta 系数")
    parser.add_argument("--use_clipped_value_loss", action='store_false', default=True, help="是否截断 Value loss")
    
# ================= 4. 日志、保存与评估 (Log, Save & Eval) =================
    parser.add_argument("--save_interval", type=int, default=1, help="模型保存间隔")
    parser.add_argument("--log_interval", type=int, default=5, help="日志打印间隔")
    parser.add_argument("--use_eval", action='store_true', default=False, help="是否在训练时进行评估")
    parser.add_argument("--eval_interval", type=int, default=25, help="评估间隔")
    parser.add_argument("--use_render", action='store_true', default=False, help="是否渲染")
    parser.add_argument("--model_dir", type=str, default=None, help="预训练模型路径")
    
    # -- 渲染专属参数 --
    parser.add_argument("--save_gifs", action='store_true', default=False, help="是否保存渲染的 GIF")
    parser.add_argument("--render_episodes", type=int, default=5, help="渲染的回合数")
    parser.add_argument("--ifi", type=float, default=0.1, help="GIF 帧间隔时长 (秒)")
    
    # -- Wandb 日志参数 (别漏了这俩) --
    parser.add_argument("--use_wandb", action='store_true', default=False, help="是否使用 wandb 记录实验")
    parser.add_argument("--user_name", type=str, default="dt", help="wandb 用户名")

    return parser
    
    return parser