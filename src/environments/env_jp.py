"""
Japan (TSE) trading environment.
Trade fee: 0.20% bid/ask.
"""
from gym_anytrading.envs import Actions, Positions
from gym_anytrading.envs.stocks_env import StocksEnv
import pandas as pd
import gymnasium as gym
import numpy as np
from scipy.special import expit
import torch
from gymnasium import spaces


class CustomStocksEnv(StocksEnv):
    def __init__(self, df, window_size, frame_bound, render_mode=None):
        super().__init__(df, window_size, frame_bound, render_mode)

        self.variables_list = []

        self.trade_fee_bid_percent = 0.002  # TSE rate
        self.trade_fee_ask_percent = 0.002

        self.sell_stop = -0.1
        self.buy_stop = 0.1
        self._total_shares = 0
        self.position_state = 'open'
        self.transaction_info = {}

        self.action_space = gym.spaces.Box(
            low=-1e2,
            high=1e2,
            shape=(3,),
            dtype=np.float64
        )

    def _calculate_reward(self, action):
        step_reward = 0
        last_total_profits = self._total_profit
        current_total_profits = self._update_profit(action)
        step_reward = current_total_profits - last_total_profits
        return step_reward

    def step(self, action):
        self._truncated = False
        self._current_tick += 1
        if self._current_tick == self._end_tick:
            self._truncated = True

        action = torch.tensor(action)
        action = action.reshape(1, -1)
        action = expit(action)
        action_prob = action[0][0]
        position_prob = action[0][1]
        open_position_prob = action[0][2]

        step_reward = 0

        if self.position_state == 'open':
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]
            change_percent = (current_price - last_trade_price) / last_trade_price

            if action_prob > 0.5:
                action = Actions.Sell.value
            else:
                action = Actions.Buy.value

            if change_percent < -0.05 and self._position == Positions.Long:
                real_position = Positions.Short
            elif change_percent > 0.05 and self._position == Positions.Short:
                real_position = Positions.Long
            else:
                real_position = None

            step_reward = self._calculate_reward(action)

            if real_position is not None and self._position != real_position:
                penalty = abs(change_percent) * 0.1
                step_reward -= penalty
            else:
                bonus = abs(change_percent) * 0.1
                step_reward += bonus

            self._total_reward += step_reward

        if position_prob > 0.5:
            self._position = self._position.opposite()

        self.transaction_info['position_state'] = self.position_state

        if self.position_state == 'close':
            if open_position_prob > 0.5:
                self.position_state = "open"
            else:
                self.position_state = "close"

            if self.position_state == "open":
                self._last_trade_tick = self._current_tick

        self._position_history.append(self._position)
        observation = self._get_observation()
        info = self._get_info()
        self._update_history(info)

        if self.render_mode == 'human':
            self._render_frame()

        return observation, step_reward, False, self._truncated, info

    def _update_profit(self, action):
        trade = False
        self.transaction_info = {'action': Actions(action).name}

        current_price = self.prices[self._current_tick]
        last_trade_price = self.prices[self._last_trade_tick]
        change_percent = (current_price - last_trade_price) / last_trade_price

        if change_percent < -0.1 and self._position == Positions.Long:
            real_position = Positions.Short
        elif change_percent > 0.1 and self._position == Positions.Short:
            real_position = Positions.Long
        else:
            real_position = None

        if (
            (action == Actions.Buy.value and
             ((self._position == Positions.Short) or real_position == Positions.Long))
            or
            (action == Actions.Sell.value and
             ((self._position == Positions.Long) or real_position == Positions.Short))
        ):
            trade = True

        self.transaction_info['trade'] = trade

        if trade or self._truncated:
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]

            self.transaction_info['current_price_close_position'] = current_price
            self.transaction_info['last_trade_price_initial_new_position'] = last_trade_price
            self.transaction_info['last_trade_date_initial_new_position'] = self.df.index[self._last_trade_tick]
            self.transaction_info['current_trade_date_close_position'] = self.df.index[self._current_tick]

            if self._position == Positions.Long:
                shares = (self._total_profit * (1 - self.trade_fee_ask_percent)) / last_trade_price
                self.transaction_info['long_shares'] = shares
                self._total_shares += shares
                self._total_profit -= shares * last_trade_price
                self._total_profit += shares * current_price * (1 - self.trade_fee_bid_percent)
                self.transaction_info['total_profit'] = self._total_profit

            elif self._position == Positions.Short:
                short_shares = (self._total_profit * (1 - self.trade_fee_ask_percent)) / last_trade_price
                self.transaction_info['short_shares'] = short_shares
                self._total_shares -= short_shares
                self._total_profit += short_shares * last_trade_price
                self._total_profit -= short_shares * current_price * (1 - self.trade_fee_bid_percent)
                self.transaction_info['total_profit'] = self._total_profit
            else:
                raise ValueError("Invalid position type")

            self.position_state = 'close'

        self.transaction_info.update({
            'start_tick': self.df.index[self._start_tick],
            '_end_tick': self._end_tick,
            '_truncated': self._truncated,
            'current_tick': self.df.index[self._current_tick],
            '_last_trade_tick': self._last_trade_tick,
            'position': self._position,
            'total_shares': self._total_shares,
            '_first_rendering': self._first_rendering,
        })

        self.variables_list.append(self.transaction_info)
        return self._total_profit
