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
class RiskMeasure:
    # this is the confidence level.
    def __init__(self, confidence_level=0.95):
        self.confidence_level = confidence_level

    # compute average loss under certain risk level
    def compute_risk(self, returns):

        # caculate percentage change
        pct_changes = (returns[1:] - returns[:-1]) / returns[:-1]
        print(pct_changes)
        sorted_returns = torch.sort(pct_changes, descending=False).values
        confidence_index = int(self.confidence_level * len(sorted_returns))

        # the loss value, e.g., -0.1
        return torch.mean(sorted_returns[:confidence_index])
    
class RiskMeasure_CVaRLoss:
    def __init__(self, confidence_level = 0.9):
        self.confidence_level = confidence_level

    def compute_risk(self, returns):
        # 将回报转换为损失（注意，这里假设回报是正的表示收益，负的表示损失）
        losses = -returns

        # 只关注损失情况（即，忽略正收益）
        losses = losses[losses > 0]

        print(losses)
        if len(losses) == 0:
            # 如果没有损失，返回0作为CVaR
            return 0

        # 对损失进行排序
        sorted_losses = torch.sort(losses, descending=True).values
        # 计算处于CVaR阈值下的损失索引
        confidence_index = int((1 - self.confidence_level) * len(sorted_losses))
        # 计算CVaR
        cvar = torch.mean(sorted_losses[:confidence_index]) if confidence_index > 0 else sorted_losses[0]
        return cvar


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
        losses_tensor = torch.tensor(list(self.losses))
        sorted_losses = torch.sort(losses_tensor, descending=False).values
        confidence_index = int((1 - self.confidence_level) * len(sorted_losses))
        
        cvar = torch.mean(sorted_losses[:confidence_index]) if confidence_index > 0 else sorted_losses[0]
        return cvar



# Define custom policies based on the PPO policy
class CustomPolicy1(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class CustomPolicy2(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


# Define a custom PPO agent that switches policies based on CVaR
class CustomPPO(PPO):
    def __init__(self, policy, env, custom_policy1, custom_policy2, risk_measure, cvar_threshold, verbose=0):
        super().__init__(policy = policy, env = env, verbose=verbose)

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
    

    def learn(self, total_timesteps, callback =  None, seed=None, log_interval = 4, tb_log_name = "PPO", eval_env=None,
          eval_freq=-1, n_eval_episodes=10, tb_log_dir=None, reset_num_timesteps=True):
        
        # train the model in different episodes
        for epi in range(total_timesteps):
            # Collect experiences using the current policy
            obs = self.env.reset()
            done = False
            
            current_policy = self.custom_policy1  # Initialize the current policy
            episode_actions = []
        
            # the training process in one single episode, shifting the policy in one single episode
            while not done:
                CVaR_flag = 0
                action = current_policy.predict(obs)  # make prediction for the current observation
                episode_actions.append(action)  # collect the current action
                obs, reward, done, info = self.env.step(action) # positive reward represents good due to long position.
                # consider CVaR during single episode
                self.risk_measure.update_loss(reward)
                if CVaR_flag % self.risk_measure.window_size == 0:
                    self.cvar = self.risk_measure.compute_risk()
                    #print(f"Step {CVaR_flag}, Current CVaR: {self.risk_measure.compute_risk()}")
                     # Switch policies if CVaR exceeds the threshold
                    if self.cvar > self.cvar_threshold:
                        current_policy = self.custom_policy2
                        print("using policy 2")
                    else:
                        current_policy = self.custom_policy1
                        print("using policy 1")
                
                CVaR_flag +=1
                if done:
                    break
                

                self.total_reward += reward
            self.episode_count += 1


            # duoble check this part, this updating seems to be unsure.
            super().learn(total_timesteps=100, reset_num_timesteps=False)
            #super().learn(total_timesteps=100)

            # Logging and evaluation
            if epi % log_interval == 0:
                avg_reward = self.total_reward / self.episode_count
                print(f"Time Step: {epi}, Current Policy: {current_policy}, Avg. Reward: {avg_reward}, CVaR: {self.cvar}")
                self.total_reward = 0
                self.episode_count = 0

            if eval_env is not None and epi % eval_freq == 0:
                eval_rewards = self.evaluate_policy(eval_env, n_eval_episodes)
                self.eval_rewards.append(eval_rewards)





class Gen1_CustomPPO(PPO):
    def __init__(self, env, custom_policy1, custom_policy2, risk_measure, cvar_threshold, verbose=0):
        super().__init__("MlpPolicy", env, verbose=verbose)  # Initialize PPO with a placeholder policy.

        # Note: Custom policies should be compatible with the environment.
        # This example assumes custom_policy1 and custom_policy2 are functionally similar to "MlpPolicy".
        self.custom_policy1 = custom_policy1
        self.custom_policy2 = custom_policy2
        self.risk_measure = risk_measure
        self.cvar_threshold = cvar_threshold
        self.current_policy = self.custom_policy1  # Start with the first policy
        self.total_reward = 0
        self.episode_count = 0
        self.cvar = 0  # Initialize CVaR value

    def choose_action(self, obs):
        # Use the current policy to predict the next action.
        return self.current_policy.predict(obs)

    def learn(self, total_timesteps, log_interval=100, reset_num_timesteps=True):

        for _ in range(total_timesteps):
            obs = self.env.reset()
            done = False
            while not done:
                CVaR_flag = 0
                action, _states = self.current_policy.predict(obs, deterministic=True)
                obs, reward, done, info = self.env.step(action)

                # Update the risk measure and total reward.
                self.risk_measure.update_loss(reward)
                self.total_reward += reward

                # Check if it's time to evaluate the policy based on CVaR.
            
                if CVaR_flag % self.risk_measure.window_size == 0:

                    # compute CVaR for a group of losses 
                    self.cvar = self.risk_measure.compute_risk()
                    if self.cvar > self.cvar_threshold:
                        self.current_policy = self.custom_policy2
                        print("using policy 2")
                    else:
                        self.current_policy = self.custom_policy1
                        print("using policy 1")

                self.episode_count += 1

                # Logging.
                if self.episode_count % log_interval == 0:
                    avg_reward = self.total_reward / self.episode_count
                    print(f"Step: {self.episode_count}, Current Policy: {self.current_policy}, Avg. Reward: {avg_reward}, CVaR: {self.cvar}")
                
                CVaR_flag +=1
