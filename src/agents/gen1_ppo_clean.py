'''
dynamic risk ppo
'''
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import  ActorCriticCnnPolicy, ActorCriticPolicy, MultiInputActorCriticPolicy

from tqdm import tqdm
from collections import deque


# Define your RiskMeasure class to compute CVaR, canculate the loss value
class SlidingWindowRiskMeasure:
    def __init__(self, confidence_level=0.95, window_size=100):
        self.confidence_level = confidence_level
        self.window_size = window_size
        self.losses = deque(maxlen=window_size)  # 使用双端队列限制大小

    def update_loss(self, loss):
        self.losses.append(loss)

    def compute_risk(self):
        if len(self.losses) == 0:
            return 0  # 没有损失时返回0风险

        # 将损失转换为Tensor并计算CVaR
        losses_tensor = torch.tensor(np.array(list(self.losses)))
        sorted_losses = torch.sort(losses_tensor, descending=False).values
        confidence_index = int((1 - self.confidence_level) * len(sorted_losses))
        
        cvar = torch.mean(sorted_losses[:confidence_index]) if confidence_index > 0 else sorted_losses[0]
        return cvar



# Define custom policies based on the PPO policy
class CustomPolicy1(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class CustomPolicy2(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


# Define a custom PPO agent that switches policies based on CVaR
class CustomPPO(PPO):
    def __init__(self, env, custom_policy1, custom_policy2, risk_measure, cvar_threshold, verbose=0):
        super().__init__("MlpPolicy", env = env, verbose=verbose)

        self.custom_policy1 = custom_policy1
        self.custom_policy2 = custom_policy2
        self.risk_measure = risk_measure
        self.cvar_threshold = cvar_threshold
        self.current_policy = self.custom_policy1  # Start with the first policy
        self.total_reward = 0
        self.episode_count = 0
        self.cvar = 0  # Initialize CVaR value

    def choose_action(self, obs):
        # Choose an action using the current policy
        # different policy are used based on different observation
        return self.current_policy.predict(obs)
    

   
