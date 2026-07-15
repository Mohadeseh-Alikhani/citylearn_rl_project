import numpy as np
import gymnasium as gym
from gymnasium import spaces


class CityLearnGymWrapper(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env):
        super().__init__()
        self.env = env

        # ---- Observation space ----
        if isinstance(env.observation_space, list):
            obs_dims = [space.shape[0] for space in env.observation_space]
            total_obs_dim = sum(obs_dims)

            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(total_obs_dim,),
                dtype=np.float32,
            )
        else:
            self.observation_space = env.observation_space

        # ---- Action space ----
        if isinstance(env.action_space, list):
            act_dims = [space.shape[0] for space in env.action_space]
            total_act_dim = sum(act_dims)

            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(total_act_dim,),
                dtype=np.float32,
            )
        else:
            self.action_space = env.action_space

    def reset(self, *, seed=None, options=None):
        obs = self.env.reset()
        if isinstance(obs, list):
            obs = np.concatenate(obs, axis=0)
        return obs.astype(np.float32), {}

    def step(self, action):
        if isinstance(self.env.action_space, list):
            sizes = [space.shape[0] for space in self.env.action_space]
            actions = np.split(action, np.cumsum(sizes)[:-1])
        else:
            actions = action

        obs, reward, done, info = self.env.step(actions)

        if isinstance(obs, list):
            obs = np.concatenate(obs, axis=0)

        reward = float(np.sum(reward)) if isinstance(reward, list) else float(reward)

        terminated = done
        truncated = False

        return obs.astype(np.float32), reward, terminated, truncated, info


class CustomRewardWrapper(gym.Wrapper):
    """
    Custom Reward Shaping Wrapper for CityLearn.
    Elements:
    1. Cost: Net Consumption * Price
    2. Peak Penalty: Squared positive consumption
    3. Ramping Penalty: Absolute difference from previous step's consumption
    """
    # ضریب scale_factor اضافه شد تا پاداش‌ها بین حدودا -1 تا 1 بمانند
    def __init__(self, env, weight_cost=1.0, weight_peak=0.15, weight_ramping=0.2, scale_factor=10.0):
        super().__init__(env)
        self.w_cost = weight_cost
        self.w_peak = weight_peak
        self.w_ramping = weight_ramping
        self.scale_factor = scale_factor 
        self.previous_consumption = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_consumption = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # دسترسی به محیط پایه CityLearn برای استخراج داده‌های فیزیکی
        citylearn_env = self.unwrapped.env 
        
        # محاسبه مصرف خالص کل شبکه در این گام
        current_consumption = sum(
            b.net_electricity_consumption[-1] 
            for b in citylearn_env.buildings
        )
        
        # استخراج قیمت برق در این گام 
        try:
            current_price = citylearn_env.buildings[0].pricing.electricity_pricing[-1]
        except:
            current_price = 1.0 
            
        # المان هزینه (Cost) - اگر مصرف منفی باشد (تزریق به شبکه)، این مقدار منفی (یعنی پاداش مثبت) می‌شود که خوب است
        cost_penalty = current_consumption * current_price
        
        # المان پیک‌سایی (Peak Penalty) - فقط برای مصرف مثبت از شبکه
        # برای جلوگیری از اعداد به شدت بزرگ، از قدر مطلق یا کلیپ کردن استفاده می‌کنیم
        peak_penalty = (current_consumption ** 2) if current_consumption > 0 else 0.0
        
        # المان نوسان (Ramping Penalty)
        ramping_penalty = abs(current_consumption - self.previous_consumption)
        
        # به‌روزرسانی مصرف قبلی برای گام بعدی
        self.previous_consumption = current_consumption
        
        # محاسبه پاداش نهایی و تقسیم بر scale_factor
        custom_reward = - (
            (self.w_cost * cost_penalty) + 
            (self.w_peak * peak_penalty) + 
            (self.w_ramping * ramping_penalty)
        ) / self.scale_factor
        
        return obs, custom_reward, terminated, truncated, info




'''class CustomRewardWrapper(gym.Wrapper):

    """
    Custom Reward Shaping Wrapper for CityLearn.
    Elements:
    1. Cost: Net Consumption * Price
    2. Peak Penalty: Squared positive consumption
    3. Ramping Penalty: Absolute difference from previous step's consumption
    """
    def __init__(self, env, weight_cost=1.0, weight_peak=0.15, weight_ramping=0.2):
        super().__init__(env)
        self.w_cost = weight_cost
        self.w_peak = weight_peak
        self.w_ramping = weight_ramping
        self.previous_consumption = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_consumption = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # دسترسی به محیط پایه CityLearn برای استخراج داده‌های فیزیکی
        # با اضافه کردن env. به محیط اصلی CityLearn می‌رسیم
        citylearn_env = self.unwrapped.env 
        
        # محاسبه مصرف خالص کل شبکه در این گام
        current_consumption = sum(
            b.net_electricity_consumption[-1] 
            for b in citylearn_env.buildings
        )
        
        # استخراج قیمت برق در این گام (از اولین ساختمان، چون قیمت برای همه یکسان است)
        try:
            current_price = citylearn_env.buildings[0].pricing.electricity_pricing[-1]
        except:
            current_price = 1.0 
            
        # المان هزینه (Cost)
        cost_penalty = current_consumption * current_price
        
        # المان پیک‌سایی (Peak Penalty) - فقط برای مصرف مثبت از شبکه
        peak_penalty = (current_consumption ** 2) if current_consumption > 0 else 0.0
        
        # المان نوسان (Ramping Penalty)
        ramping_penalty = abs(current_consumption - self.previous_consumption)
        
        # به‌روزرسانی مصرف قبلی برای گام بعدی
        self.previous_consumption = current_consumption
        
        # محاسبه پاداش نهایی (همه را منفی می‌کنیم چون می‌خواهیم مدل این مقادیر را کم کند)
        custom_reward = - (
            (self.w_cost * cost_penalty) + 
            (self.w_peak * peak_penalty) + 
            (self.w_ramping * ramping_penalty)
        )
        
        return obs, custom_reward, terminated, truncated, info'''

