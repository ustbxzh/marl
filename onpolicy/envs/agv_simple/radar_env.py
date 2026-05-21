import numpy as np
from gym import spaces
# 引入基础物理环境作为父类
from onpolicy.envs.agv_simple.agv_env import AGVSimpleEnv

class AGVRadarEnv(AGVSimpleEnv):  
    """
    雷达感知环境：继承了基础环境的物理引擎和奖励函数，仅扩维了局部观测空间。
    """
    def __init__(self, num_agents=3, args=None):
        # 1. 自动调用父类的初始化，加载所有的物理属性、起点终点、动作空间
        super().__init__(num_agents, args)
        
        # 2. 覆盖父类的观测空间定义
        # 自身 5 维 + (队友数量) * 2 维相对坐标
        obs_dim = 5 + (self.num_agents - 1) * 2 
        
        self.observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32) for _ in range(self.num_agents)]
        self.share_observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim * self.num_agents,), dtype=np.float32) for _ in range(self.num_agents)]

    def _get_obs(self):
        """
        重写观测获取逻辑：在 5 维基础信息上，拼接雷达扫描到的队友相对坐标
        """
        obs = []
        for i in range(self.num_agents):
            pos_x, pos_y, theta = self.agent_poses[i]
            goal_x, goal_y = self.goals[i]
            agent_obs = [pos_x, pos_y, theta, goal_x, goal_y]
            
            # 扫描其他 AGV
            for j in range(self.num_agents):
                if i != j:
                    rel_x = self.agent_poses[j, 0] - pos_x
                    rel_y = self.agent_poses[j, 1] - pos_y
                    agent_obs.extend([rel_x, rel_y])
            
            obs.append(np.array(agent_obs, dtype=np.float32))
        return obs
        
    # ⚠️ 神奇的地方在于：你不需要在这里写 reset()、step() 和 render()！
    # 当外层脚本调用 env.step() 时，Python 会自动去父类 agv_env.py 里寻找那段 200 行的物理和奖励结算逻辑。