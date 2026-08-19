"""
DEPRECATED — do not use in new code.
Replaced by: src/agents/dual_ppo_trainer.py  (DualPPOTrainer)

Known structural bugs in this file
-----------------------------------
1.  THREE-POLICY SPLIT: CustomPPO.__init__ calls super().__init__("MlpPolicy")
    which creates an SB3-internal policy.  es_learn() uses custom_policy1/2 to
    act, but super().learn() trains only the internal policy.  None of the three
    objects is both acting *and* being trained.

2.  predict() RETURN VALUE: current_policy.predict(obs) returns (action, state).
    The whole tuple is passed to env.step(), corrupting the action shape.

3.  CVaR_FLAG RESET INSIDE LOOP: CVaR_flag = 0 sits inside the while-not-done
    loop, so it is reset every step.  The window check fires on every step, not
    every window_size steps.

4.  REWARD STORED AS LOSS, COMPARISON INVERTED: update_loss(reward) stores raw
    reward.  compute_risk() then returns the lower-tail mean (most-negative
    rewards).  The switch condition  `if cvar > threshold`  therefore activates
    the conservative policy when tail outcomes are *least* bad — backwards.

5.  TRAINING/TESTING INCONSISTENCY: es_learn() implements dual-policy switching;
    notebooks call model.predict() at test time which uses only the SB3-internal
    policy, bypassing the switcher entirely.

6.  SAVE/LOAD INCOMPLETE: get_parameters()/set_parameters() touch only the SB3-
    internal policy.  custom_policy1/2 are never persisted.

7.  GYMNASIUM API MISMATCH: env.step() returns 5 values in Gymnasium style, but
    es_learn() unpacks 4.  env.reset() similarly mismatched.

8.  EMPTY CUSTOM POLICIES: CustomPolicy1 and CustomPolicy2 are structurally
    identical empty subclasses — no difference in objective, architecture, or
    initialisation.

9.  MULTI-STOCK LOOP SKIPS AFTER FIRST MODEL: the outer loop checks for a fixed
    model path and continues if it exists, so only one stock is ever trained.

10. total_timesteps SEMANTIC CONFLICT: outer range(total_timesteps) counts
    episodes; inner super().learn(total_timesteps=100) counts SB3 steps.
    The two time systems coexist without reconciliation.

11. choose_action() is defined but never called anywhere (dead code).

12. es_learn_cuda() passes a CUDA tensor to SB3 predict(), which expects numpy.

13. CVaR_FLAG ALSO BROKEN IN test(): same inside-loop reset as bug 3.
"""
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
        losses_tensor = torch.tensor(np.array(list(self.losses)), device='cuda' if torch.cuda.is_available() else 'cpu')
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
    

    def es_learn(self, total_timesteps, callback=None, seed=None, log_interval=10, tb_log_name="PPO", eval_env=None,
          eval_freq=-1, n_eval_episodes=10, tb_log_dir=None, reset_num_timesteps=True, patience=3):
        
        best_avg_reward = -float('inf')  # Initialize the best average reward
        no_improvement_count = 0  # Initialize the count of consecutive episodes with no improvement

        # Create tqdm progress bar for the training loop
        progress_bar = tqdm(total=total_timesteps, desc="Training")

        for timestep in range (total_timesteps):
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
                obs, reward, done, _ = self.env.step(action) # positive reward represents good due to long position.
                # consider CVaR during single episode
                self.risk_measure.update_loss(reward)
                if CVaR_flag % self.risk_measure.window_size == 0:
                    self.cvar = self.risk_measure.compute_risk()
                    #print(f"Step {CVaR_flag}, Current CVaR: {self.risk_measure.compute_risk()}")
                    # Switch policies if CVaR exceeds the threshold
                    if self.cvar > self.cvar_threshold:
                        current_policy = self.custom_policy2
                    else:
                        current_policy = self.custom_policy1

                CVaR_flag += 1

                self.total_reward += reward

            self.episode_count += 1

           

            # Update the model
            super().learn(total_timesteps=100, reset_num_timesteps=False)

            progress_bar.update(1)
        # Close progress bar after training loop completes
        progress_bar.close()

    import torch


    def es_learn_cuda(self, total_timesteps, callback=None, seed=None, log_interval=10, tb_log_name="PPO", eval_env=None,
                eval_freq=-1, n_eval_episodes=10, tb_log_dir=None, reset_num_timesteps=True, patience=3):

        best_avg_reward = -float('inf')  # Initialize the best average reward
        no_improvement_count = 0  # Initialize the count of consecutive episodes with no improvement

        # Create tqdm progress bar for the training loop
        progress_bar = tqdm(total=total_timesteps, desc="Training")

        # Determine if CUDA is available
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Move policy networks to GPU
        self.custom_policy1.to('cuda')
        self.custom_policy2.to('cuda')

        for timestep in range(total_timesteps):
            # Collect experiences using the current policy
            obs = self.env.reset()
            done = False

            current_policy = self.custom_policy1  # Initialize the current policy
            episode_actions = []

            # the training process in one single episode, shifting the policy in one single episode
            while not done:
                CVaR_flag = 0
                # Move observation to GPU
                obs = torch.tensor(obs, device='cuda')
                action = current_policy.predict(obs)  # make prediction for the current observation
                episode_actions.append(action)  # collect the current action
                obs, reward, done, _ = self.env.step(action)  # positive reward represents good due to long position.
                # consider CVaR during single episode
                self.risk_measure.update_loss(reward)
                if CVaR_flag % self.risk_measure.window_size == 0:
                    self.cvar = self.risk_measure.compute_risk()
                    # Switch policies if CVaR exceeds the threshold
                    if self.cvar > self.cvar_threshold:
                        current_policy = self.custom_policy2
                    else:
                        current_policy = self.custom_policy1

                CVaR_flag += 1

                self.total_reward += reward

            self.episode_count += 1

            # Update the model
            super().learn(total_timesteps=100, reset_num_timesteps=False)

            progress_bar.update(1)

        # Close progress bar after training loop completes
        progress_bar.close()



    # Define a test method to evaluate the agent's performance based on the test environment
    def test(self, test_total_num_episodes=50, eval_env = None, n_eval_episodes=5):
        
        # Initialize a list to store rewards for each episode
        reward_over_episodes = []
        tbar = tqdm(range(test_total_num_episodes))
        # Evaluate the agent for a specified number of episodes
        for episode in tbar:
            # Collect experiences using the current policy
            obs = self.env.reset()
            done = False
            total_reward_episode = 0  # Initialize reward for the current episode

            while not done:
                # single episode in the testing process
                CVaR_flag = 0
                action = self.current_policy.predict(obs)
                obs, reward, done, _ = self.env.step(action)
                self.risk_measure.update_loss(reward)
                if CVaR_flag % self.risk_measure.window_size == 0:
                    cvar = self.risk_measure.compute_risk()
                    if cvar > self.cvar_threshold:
                        self.current_policy = self.custom_policy2
                    else:
                        self.current_policy = self.custom_policy1
                CVaR_flag += 1
                total_reward_episode += reward  # Accumulate reward for the current episode
            
                
            reward_over_episodes.append(total_reward_episode)

            if episode % 10 == 0:
                avg_reward = np.mean(reward_over_episodes)
                tbar.set_description(f'Episode: {episode}, Avg. Reward: {avg_reward:.3f}')
                tbar.update()

        tbar.close()
        avg_reward = np.mean(reward_over_episodes)
        return reward_over_episodes

       
