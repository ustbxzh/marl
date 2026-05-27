import numpy as np
from gym import spaces
from onpolicy.envs.core.base_agv_env import BaseAGVEnv

class AGVBasicTaskEnv(BaseAGVEnv):
    """基础导航任务 (势能奖励 + 严厉防倒车驾驶规范版)"""
    def __init__(self, num_agents, args):
        super().__init__(num_agents, args)
        
        obs_dim = 7
        self.observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32) for _ in range(self.num_agents)]
        self.share_observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim * self.num_agents,), dtype=np.float32) for _ in range(self.num_agents)]
        
        self.last_dists = np.zeros(self.num_agents)
        self.current_vels = np.zeros((self.num_agents, 2))

    def reset(self):
        obs = super().reset()
        for i in range(self.num_agents):
            self.last_dists[i] = np.hypot(self.goals[i, 0] - self.agent_poses[i, 0], self.goals[i, 1] - self.agent_poses[i, 1])
            self.current_vels[i] = [0.0, 0.0]
        return obs

    def step(self, actions):
        for i in range(self.num_agents):
            if not self.has_reached[i]:
                self.current_vels[i, 0] = np.clip(actions[i][0] * 0.5, -0.5, 0.5)
                self.current_vels[i, 1] = np.clip(actions[i][1] * 1.0, -1.0, 1.0)
            else:
                self.current_vels[i] = [0.0, 0.0]
        return super().step(actions)

    def _get_obs(self):
        obs = []
        for i in range(self.num_agents):
            pos_x, pos_y, theta = self.agent_poses[i]
            goal_x, goal_y = self.goals[i]
            
            dx = goal_x - pos_x
            dy = goal_y - pos_y
            target_angle = np.arctan2(dy, dx)
            heading_error = (target_angle - theta + np.pi) % (2 * np.pi) - np.pi
            
            v, w = self.current_vels[i]
            agent_obs = [pos_x, pos_y, dx, dy, heading_error, v, w]
            obs.append(agent_obs)
        return obs

    def _get_rewards(self, actions):
        rewards = []
        for i in range(self.num_agents):
            if self.has_reached[i]:
                rewards.append([0.0])
                continue
                
            pos_x, pos_y, theta = self.agent_poses[i]
            goal_x, goal_y = self.goals[i]
            
            current_dist = np.hypot(goal_x - pos_x, goal_y - pos_y)
            target_angle = np.arctan2(goal_y - pos_y, goal_x - pos_x)
            heading_error = (target_angle - theta + np.pi) % (2 * np.pi) - np.pi
            
            reward = 0.0
            
            # 1. 势能进展奖励
            progress = self.last_dists[i] - current_dist
            reward += progress * 30.0  
            self.last_dists[i] = current_dist
            
            # 2. 基础驾驶习惯与航向惩罚 (绝杀倒车漏洞)
            reward -= self.step_energy[i]['w'] * 0.1 
            reward -= abs(heading_error) * 0.2
            reward += np.cos(heading_error) * 0.5
            if self.current_vels[i, 0] < 0:
                reward -= 1.0  # 倒车重罚
            
            # 3. 线性排斥力场与硬碰撞惩罚
            for j in range(self.num_agents):
                if i != j:
                    dist_ij = np.hypot(pos_x - self.agent_poses[j, 0], pos_y - self.agent_poses[j, 1])
                    if dist_ij <= 2 * self.agv_radius:
                        reward -= 10.0
                    elif dist_ij < 0.9: 
                        danger_penalty = (0.9 - dist_ij) * 2.0
                        reward -= danger_penalty
                        
            # 4. 到达悬赏
            if current_dist < 0.2:
                self.has_reached[i] = True
                reward += 200.0  
                
            rewards.append([reward])
        return rewards

    def _get_dones(self):
        done = True if self.current_step >= self.episode_length else False
        return [done for _ in range(self.num_agents)]

    def _get_infos(self):
        infos = []
        for i in range(self.num_agents):
            is_collision = 0
            for j in range(self.num_agents):
                if i != j:
                    dist = np.hypot(self.agent_poses[i, 0] - self.agent_poses[j, 0], self.agent_poses[i, 1] - self.agent_poses[j, 1])
                    if dist < 2 * self.agv_radius:
                        is_collision = 1
                        break
            
            info = {
                'success_flag': 1 if self.has_reached[i] else 0,
                'collision_flag': is_collision,               
                'v_energy': self.step_energy[i]['v'],         
                'w_energy': self.step_energy[i]['w'],         
                'individual_reward': 0.0
            }
            infos.append(info)
        return infos