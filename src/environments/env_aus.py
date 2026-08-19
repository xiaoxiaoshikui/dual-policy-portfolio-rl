"""
Australia (ASX) trading environment.
Trade fee: 0.1% bid/ask.
"""
from gym_anytrading.envs import Actions, Positions
from gym_anytrading.envs.stocks_env import StocksEnv
import pandas as pd
import gymnasium as gym
import numpy as np
from scipy.special import expit
import torch
from gymnasium import spaces

# class for all the information

class CustomStocksEnv(StocksEnv):
    def __init__(self, df, window_size, frame_bound, render_mode=None):
        super().__init__(df, window_size, frame_bound, render_mode)
        
        # 初始化一个列表来收集变量
        self.variables_list = []
        
        # 重新定义参数
        self.trade_fee_bid_percent = 0.001  # 修改 rate
        self.trade_fee_ask_percent = 0.001  # 修改为 HK rate

        self.sell_stop = -0.1
        self.buy_stop = 0.1
        self._total_shares = 0
        self.position_state = 'open'
        self.transaction_info = {}


        # Define the action space as a Box space with the specified shape
        # to add more flexibility
        self.action_space = gym.spaces.Box(
            low=-1e2,
            high=1e2,
            shape=(3,),     # Use a 2-dimensional space for two actions, sell/buy
            dtype=np.float64
        )

        # self.observation_space = spaces.Dict({
        #     'balance': spaces.Box(low=-INF, high=INF, shape=(1,), dtype=np.float64),
        #     'equity': spaces.Box(low=-INF, high=INF, shape=(1,), dtype=np.float64),
        #     'margin': spaces.Box(low=-INF, high=INF, shape=(1,), dtype=np.float64),
        #     'features': spaces.Box(low=-INF, high=INF, shape=self.features_shape, dtype=np.float64),
        #     'orders': spaces.Box(
        #         low=-INF, high=INF, dtype=np.float64,
        #         shape=(len(self.trading_symbols), self.symbol_max_orders, 3)
        #     )  # symbol, order_i -> [entry_price, volume, profit]
        # })
        

    def _calculate_reward(self, action):
       
        step_reward = 0
        last_total_profits = self._total_profit
        current_total_profits = self._update_profit(action)
        step_reward = current_total_profits - last_total_profits
        # trade = False
        # if (
        #     (action == Actions.Buy.value and self._position == Positions.Short) or
        #     (action == Actions.Sell.value and self._position == Positions.Long)
        # ):
        #     trade = True

        # if trade:
        #     current_price = self.prices[self._current_tick]
        #     last_trade_price = self.prices[self._last_trade_tick]
        #     price_diff = current_price - last_trade_price

        #     if self._position == Positions.Long:
        #         step_reward += price_diff

        return step_reward
    
    def step(self, action):

        self._truncated = False
        self._current_tick += 1
        if self._current_tick == self._end_tick:
            self._truncated = True

        # change the probility to action
        action = torch.tensor(action)
        # Reshape action to (1, 2) tensor
        action = action.reshape(1, -1)
        action = expit(action)
        action_prob = action[0][0]
        position_prob = action[0][1]
        open_position_prob = action[0][2]

        step_reward = 0

        # initial a transaction when it is a open position
        if self.position_state == 'open':
            # the price change
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]
            change_percent = (current_price - last_trade_price) / last_trade_price

            # # Determine whether to sell or buy based on stop limit boundary
            # if (change_percent < self.sell_stop or change_percent > 0 ) and self._position == Positions.Long:
            #     stop_action = Actions.Sell.value
            # elif (change_percent > self.buy_stop or change_percent < 0) and self._position == Positions.Short:
            #     stop_action = Actions.Buy.value
            # else:
            #     stop_action = None

            if action_prob > 0.5:
                action = Actions.Sell.value
            else:
                action = Actions.Buy.value
        

            # action = expit(action)
            # print(action)
            
            # # Reward calculation corresponding to the predicted action
            # step_reward = self._calculate_reward(action)

            # # Adjust reward based on stop limit action
            # if stop_action is not None and action != stop_action:

            #     # Penalize based on the magnitude of deviation from stop limit
            #     penalty = abs(change_percent) * 0.1
            #     step_reward -= penalty

            # else:
            #     bonus = abs(change_percent) * 0.1
            #     step_reward += bonus


            #  Determine whether to sell or buy based on stop limit boundary

            if change_percent < -0.05 and self._position == Positions.Long:
                real_position = Positions.Short
            elif change_percent > 0.05 and self._position == Positions.Short:
                real_position = Positions.Long
            else:
                real_position = None

            
            # Reward calculation corresponding to the predicted action
            step_reward = self._calculate_reward(action)

            # Adjust reward based on stop limit action, set up penalties for both of them
            if real_position is not None and self._position != real_position:

                # Penalize based on the magnitude of deviation from stop limit
                penalty = abs(change_percent) * 0.1
                step_reward -= penalty

            else:
                bonus = abs(change_percent) * 0.1
                step_reward += bonus

            self._total_reward += step_reward

            


        # predict the next position Long/Short
        if position_prob > 0.5:
            self._position = self._position.opposite()

        self.transaction_info['position_state'] = self.position_state

        # predict whether open a new position or not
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



    # rewrite update profit function
    def _update_profit(self, action):
        # 初始化交易标志

        trade = False
        self.transaction_info = {'action': Actions(action).name}  # Start collecting transaction parameters

        # the price change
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
            (action == Actions.Buy.value and \
             ((self._position == Positions.Short) or real_position == Positions.Long)) 
            
            or
            (action == Actions.Sell.value and \
             ((self._position == Positions.Long) or real_position == Positions.Short))
        ):
            trade = True

        # Collect transaction flags
        self.transaction_info['trade'] = trade

        if trade or self._truncated:
            current_price = self.prices[self._current_tick]
            last_trade_price = self.prices[self._last_trade_tick]

            # Collect price information
            self.transaction_info['current_price_close_position'] = current_price
            self.transaction_info['last_trade_price_initial_new_position'] = last_trade_price

            # collect transaction data information
            self.transaction_info['last_trade_date_initial_new_position'] = self.df.index[self._last_trade_tick]
            self.transaction_info['current_trade_date_close_position'] = self.df.index[self._current_tick]

            
        
            # issue real long position transaction
            #price_diff = current_price - last_trade_price

            # stop limit for risk control
            #stop_limit = (current_price - last_trade_price) / last_trade_price

            if self._position == Positions.Long:
                
                # 计算可以购买的股票数量
                shares = (self._total_profit * (1 - self.trade_fee_ask_percent)) / last_trade_price
                
                # 收集计算出的股票数量
                self.transaction_info['long_shares'] = shares
                
                # 更新账户中的股票数量和总收益
                self._total_shares += shares
                self._total_profit -= shares * last_trade_price
                
                # 收集更新后的总收益
                self._total_profit += shares * current_price * (1 - self.trade_fee_bid_percent)
                self.transaction_info['total_profit'] = self._total_profit
            
            elif self._position == Positions.Short:
                # 计算可以卖空的股票数量
                short_shares = (self._total_profit * (1 - self.trade_fee_ask_percent)) / last_trade_price
                
                # 收集计算出的卖空股票数量
                self.transaction_info['short_shares'] = short_shares
                
                # 更新账户中的股票数量和总资产
                self._total_shares -= short_shares
                self._total_profit += short_shares * last_trade_price
                
                # 计算回补股票后的总收益
                self._total_profit -= short_shares * current_price * (1 - self.trade_fee_bid_percent)
                self.transaction_info['total_profit'] = self._total_profit
            else:
                raise ValueError("Invalid position type")
            
            # close the position
            self.position_state = 'close'
            
           
                

            # elif self._position == Positions.Long and price_diff > 0:
            #     shares = (self._total_profit * (1 - self.trade_fee_ask_percent)) / last_trade_price
            #     # Collect calculated shares
            #     transaction_info['shares'] = shares
            #     self._total_profit = (shares * (1 - self.trade_fee_bid_percent)) * current_price

            #     # Collect updated total profit
            #     transaction_info['total_profit'] = self._total_profit
            
        
        # Collect episode-specific information
        self.transaction_info.update({
            'start_tick': self.df.index[self._start_tick],
            '_end_tick': self._end_tick,
            '_truncated': self._truncated,
            'current_tick': self.df.index[self._current_tick],
            '_last_trade_tick': self._last_trade_tick,
            'position': self._position,
            # 'position_state': self.position_state,
            'total_shares': self._total_shares,
            #'_position_history': self._position_history,  # Note: This might be a large list
            #'_total_reward': self._total_reward,
            #'_total_profit': self._total_profit,
            '_first_rendering': self._first_rendering,
            
        })

        # Append the transaction information to the variables list
        self.variables_list.append(self.transaction_info)
        return self._total_profit
        
        
        
    


