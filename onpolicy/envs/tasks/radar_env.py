import numpy as np
from gym import spaces
from onpolicy.envs.tasks.basic_env import AGVBasicTaskEnv

class AGVRadarTaskEnv(AGVBasicTaskEnv):
    """雷达感知任务 (极坐标/自我中心版本)"""
    def __init__(self, num_agents, args):
        super().__init__(num_agents, args)
        
        # 基础 7 维 + (距离, 相对方位角) * 其他智能体数量
        obs_dim = 7 + (self.num_agents - 1) * 2 
        self.observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32) for _ in range(self.num_agents)]
        self.share_observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim * self.num_agents,), dtype=np.float32) for _ in range(self.num_agents)]

    def _get_obs(self):
        base_obs = super()._get_obs() 
        radar_obs = []
        
        for i in range(self.num_agents):
            agent_obs = list(base_obs[i])
            pos_x, pos_y, theta = self.agent_poses[i]
            
            for j in range(self.num_agents):
                if i != j:
                    # 获取队友的绝对坐标
                    j_x, j_y = self.agent_poses[j, 0], self.agent_poses[j, 1]
                    
                    # 1. 计算距离 (雷达测距)
                    dist = np.hypot(j_x - pos_x, j_y - pos_y)
                    
                    # 2. 计算相对方位角 (雷达测向)
                    # 先算出队友在全局中相对于我的角度
                    global_angle = np.arctan2(j_y - pos_y, j_x - pos_x)
                    # 减去我自己的车头朝向 (theta)，得到第一人称视角下的相对角度
                    rel_angle = (global_angle - theta + np.pi) % (2 * np.pi) - np.pi
                    
                    agent_obs.extend([dist, rel_angle])
                    
            radar_obs.append(agent_obs)
            
        return radar_obs