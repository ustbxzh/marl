import numpy as np
from gym import spaces

class AGVSimpleEnv:
    def __init__(self, num_agents=3, args=None):
        self.num_agents = num_agents
        self.episode_length = 200
        self.current_step = 0
        
        # 动作空间：每个智能体输出 2 维连续动作 [线速度v, 角速度w]
        self.action_space = [spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) for _ in range(self.num_agents)]
        
        # 局部观测空间 (5维)：[自身x, 自身y, 自身theta, 目标x, 目标y]
        self.observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32) for _ in range(self.num_agents)]
        
        # 全局观测空间 (MAPPO 的 Critic 网络使用)：所有智能体观测的拼接 (5 * 3 = 15维)
        self.share_observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(5 * self.num_agents,), dtype=np.float32) for _ in range(self.num_agents)]
        
        # 初始化状态变量
        self.agent_poses = np.zeros((self.num_agents, 3)) # x, y, theta
        self.goals = np.zeros((self.num_agents, 2))       # gx, gy
    def seed(self, seed=None):
        """
        设置环境内部的随机种子，保证每次测试地图随机生成的可复现性
        """
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)
            
    def reset(self):
        self.current_step = 0
        # 随机初始化智能体位置 (在 -2 到 2 的区域内)
        self.agent_poses = np.random.uniform(-2, 2, size=(self.num_agents, 3))
        self.agent_poses[:, 2] = np.random.uniform(-np.pi, np.pi, size=(self.num_agents,)) # 随机朝向
        
        # 随机固定目标点位置
        self.goals = np.random.uniform(-5, 5, size=(self.num_agents, 2))

        # 【新增】标志位：记录每台 AGV 是否已经到达终点
        self.has_reached = [False for _ in range(self.num_agents)]

        # 【修改点 1】只返回 obs
        return self._get_obs()

    def _get_obs(self):
        obs = []
        for i in range(self.num_agents):
            # 获取自身状态和目标状态
            pos_x, pos_y, theta = self.agent_poses[i]
            goal_x, goal_y = self.goals[i]
            
            # 计算相对位置
            dx = goal_x - pos_x
            dy = goal_y - pos_y
            dist = np.hypot(dx, dy)
            
            # 【核心感知】计算目标在 AGV 视角的相对角度（方位角误差）
            target_angle = np.arctan2(dy, dx)
            heading_error = target_angle - theta
            # 将角度误差归一化到 [-pi, pi] 之间
            heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi
            
            # 组装观测向量：自身线速度/角速度、距离、朝向误差
            # (如果你之前的 obs_space 维度是 5，这里请确保对齐。比如：[pos_x, pos_y, dx, dy, heading_error])
            agent_obs = np.array([pos_x, pos_y, dx, dy, heading_error], dtype=np.float32)
            obs.append(agent_obs)
        return obs

    def step(self, actions):
            self.current_step += 1
            rewards = []
            infos = [{} for _ in range(self.num_agents)]
            
            dt = 0.1
            agv_radius = 0.3 # 假设 AGV 安全防碰撞半径为 0.3 米
            
            # ---------------- 阶段一：物理运动更新 ----------------
            new_poses = np.copy(self.agent_poses)
            
            for i in range(self.num_agents):
                if self.has_reached[i]:
                    # 【防刷分核心 1】到达后拉起手刹，不再接受动作，停在原地
                    v, w = 0.0, 0.0
                else:
                    v = np.clip(actions[i][0] * 0.5, -0.5, 0.5)
                    w = np.clip(actions[i][1] * 1.0, -1.0, 1.0)
                
                theta = self.agent_poses[i, 2]
                new_poses[i, 0] += v * np.cos(theta) * dt
                new_poses[i, 1] += v * np.sin(theta) * dt
                new_poses[i, 2] = (theta + w * dt + np.pi) % (2 * np.pi) - np.pi
                
                # 【指标记录】记录执行动作，用于后续计算平滑度和能耗
                infos[i]['v_energy'] = abs(v) * dt
                infos[i]['w_energy'] = abs(w) * dt

            self.agent_poses = new_poses
            
            # ---------------- 阶段二：奖励与评价指标结算 ----------------
            for i in range(self.num_agents):
                pos_x, pos_y, theta = self.agent_poses[i]
                goal_x, goal_y = self.goals[i]
                
                # 【防刷分核心 2】若已到达，本回合后续仅给 0 分，不再疯狂累积 3000 分
                if self.has_reached[i]:
                    rewards.append([0.0])
                    infos[i]['success_flag'] = 1  # 保持成功状态记录
                    infos[i]['collision_flag'] = 0
                    continue
                    
                reward = 0.0
                dist = np.hypot(goal_x - pos_x, goal_y - pos_y)
                target_angle = np.arctan2(goal_y - pos_y, goal_x - pos_x)
                heading_error = (target_angle - theta + np.pi) % (2 * np.pi) - np.pi
                
                # 1. 基础引导奖励
                reward -= dist * 0.1 
                reward -= infos[i]['w_energy'] * 0.5 # 转化为对角速度能量的惩罚
                reward -= abs(heading_error) * 0.05
                
                # 2. 碰撞检测与互斥力惩罚
                is_collision = False
                for j in range(self.num_agents):
                    if i == j: 
                        continue
                    dist_ij = np.hypot(pos_x - self.agent_poses[j, 0], pos_y - self.agent_poses[j, 1])
                    if dist_ij < 2 * agv_radius:
                        reward -= 10.0 # 产生碰撞，给予严厉的瞬时惩罚
                        is_collision = True
                        break # 避免挤在一堆时过度重复扣分
                
                infos[i]['collision_flag'] = 1 if is_collision else 0
                
                # 3. 到达判定 (单次悬赏)
                if dist < 0.2:
                    self.has_reached[i] = True
                    reward += 50.0 # 这个巨额奖励在一局里只会触发这一次
                    infos[i]['success_flag'] = 1
                else:
                    infos[i]['success_flag'] = 0
                    
                rewards.append([reward])
                
            # ---------------- 阶段三：环境结束条件 ----------------
            # 只要全部到达，或者时间耗尽，就结束本回合
            all_reached = all(self.has_reached)
            time_up = self.current_step >= self.episode_length
            done = True if self.current_step >= self.episode_length else False
            
            dones = np.array([done for _ in range(self.num_agents)], dtype=bool)
            rewards = np.array(rewards, dtype=np.float32)
            obs = self._get_obs()
            
            return obs, rewards, dones, infos

    def close(self):
        # 目前我们没有打开任何渲染窗口，所以直接 pass 即可
        pass
    def render(self, mode='rgb_array'):
        import matplotlib
        matplotlib.use('Agg') # 【新增这行】强制使用无界面后端渲染，防止卡死
        import matplotlib.pyplot as plt
        import matplotlib.backends.backend_agg as agg
        # 创建一个 5x5 的画布
        fig = plt.figure(figsize=(5, 5), dpi=100)
        canvas = agg.FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_xlim(-6, 6)
        ax.set_ylim(-6, 6)
        ax.grid(True)
        ax.set_title(f"AGV Simple Env - Step: {self.current_step}")
        
        # 画出目标点 (红色五角星)
        ax.scatter(self.goals[:, 0], self.goals[:, 1], c='red', marker='*', s=150, label='Goals')
        
        # 画出 AGV (蓝色圆点)
        ax.scatter(self.agent_poses[:, 0], self.agent_poses[:, 1], c='blue', s=80, label='AGVs')
        
        # 画出 AGV 的朝向 (一条黑线代表车头)
        for i in range(self.num_agents):
            x = self.agent_poses[i, 0]
            y = self.agent_poses[i, 1]
            theta = self.agent_poses[i, 2]
            # 划线：从车中心，沿着 theta 方向伸出 0.4 米
            ax.plot([x, x + 0.4 * np.cos(theta)], [y, y + 0.4 * np.sin(theta)], 'k-', lw=2)
            
            # 用虚线连结 AGV 和它对应的目标，方便你观察
            ax.plot([x, self.goals[i, 0]], [y, self.goals[i, 1]], 'gray', linestyle='--', alpha=0.5)

        # 转换为 RGB 数组供框架录制 GIF
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        plt.close(fig)
        
        # 返回前三个通道 (RGB)，舍弃 Alpha 通道
        return rgba[:, :, :3]