import numpy as np
import gym
from gym import spaces

class BaseAGVEnv(gym.Env):
    """AGV 核心物理引擎基类"""
    def __init__(self, num_agents, args):
        self.num_agents = num_agents
        self.args = args
        self.dt = 0.1
        self.agv_radius = 0.3
        self.current_step = 0
        self.episode_length = args.episode_length
        
        self.action_space = [spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) for _ in range(self.num_agents)]
        self.agent_poses = np.zeros((self.num_agents, 3))
        self.goals = np.zeros((self.num_agents, 2))
        self.has_reached = [False for _ in range(self.num_agents)]
        
    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
            return [1]
        else:
            np.random.seed(seed)
            return [seed]
            
    def reset(self):
        """统一重置物理状态"""
        self.current_step = 0
        self.agent_poses = np.random.uniform(-2, 2, size=(self.num_agents, 3))
        self.agent_poses[:, 2] = np.random.uniform(-np.pi, np.pi, size=(self.num_agents,))
        self.goals = np.random.uniform(-5, 5, size=(self.num_agents, 2))
        self.has_reached = [False for _ in range(self.num_agents)]
        
        # 【防线 1】：强制将观测列表转换为标准 numpy 矩阵
        return np.array(self._get_obs(), dtype=np.float32)

    def step(self, actions):
        self.current_step += 1
        new_poses = np.copy(self.agent_poses)
        self.step_energy = [] # 记录临时能耗，供子类计算奖励
        
        for i in range(self.num_agents):
            if self.has_reached[i]:
                v, w = 0.0, 0.0
            else:
                v = np.clip(actions[i][0] * 0.5, -0.5, 0.5)
                w = np.clip(actions[i][1] * 1.0, -1.0, 1.0)
            
            theta = self.agent_poses[i, 2]
            new_poses[i, 0] += v * np.cos(theta) * self.dt
            new_poses[i, 1] += v * np.sin(theta) * self.dt
            new_poses[i, 2] = (theta + w * self.dt + np.pi) % (2 * np.pi) - np.pi
            
            self.step_energy.append({'v': abs(v) * self.dt, 'w': abs(w) * self.dt})

        self.agent_poses = new_poses
        
        # 调用子类任务逻辑获取原始 List
        obs = self._get_obs()
        rewards = self._get_rewards(actions)
        dones = self._get_dones()
        infos = self._get_infos()

        # 【防线 2】：统一拦截，将子类返回的输出全部包裹为强类型的 numpy 数组
        return np.array(obs, dtype=np.float32), \
               np.array(rewards, dtype=np.float32), \
               np.array(dones, dtype=bool), \
               infos

# ==================== 抽象方法：由具体的 Task 子类实现 ====================
    def _get_obs(self): raise NotImplementedError
    def _get_rewards(self, actions): raise NotImplementedError
    def _get_dones(self): raise NotImplementedError
    def _get_infos(self): raise NotImplementedError

    # 👇 [把渲染逻辑补回到类的最下方]
    def render(self, mode='rgb_array'):
        import matplotlib
        matplotlib.use('Agg') # 强制使用无界面后端渲染，防止卡死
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
        
        # 返回前三个通道 (RGB)
        return rgba[:, :, :3]