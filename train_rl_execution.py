import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import os
import sys

sys.path.append(os.path.dirname(__file__))
from importlib import import_module

class TradeExecutionEnv(gym.Env):
    def __init__(self, df):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.max_steps = len(self.df) - 1
        
        # State: [price, current_pos, unrealized_pnl, bars_held, order_imbalance, spread_pct, depth_ratio]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32
        )
        
        # Actions: 0 = Hold, 1 = Buy, 2 = Sell, 3 = Close
        self.action_space = spaces.Discrete(4)
        
        self.current_step = 0
        self.position = 0          # 1 for Long, -1 for Short, 0 for None
        self.entry_price = 0.0
        self.bars_held = 0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Select a random starting chunk so episodes are diverse
        self.current_step = np.random.randint(0, max(1, self.max_steps - 1000))
        self.episode_start = self.current_step
        
        self.position = 0
        self.entry_price = 0.0
        self.bars_held = 0
        return self._get_obs(), {}
        
    def _get_obs(self):
        row = self.df.iloc[self.current_step]
        
        unrealized_pnl = 0.0
        if self.position != 0:
            if self.position == 1:
                unrealized_pnl = (row['close'] - self.entry_price) / self.entry_price
            else:
                unrealized_pnl = (self.entry_price - row['close']) / self.entry_price
                
        obs = np.array([
            row['close'],
            self.position,
            unrealized_pnl,
            self.bars_held,
            row.get('order_imbalance', 0.0),
            row.get('spread_pct', 0.0),
            row.get('depth_ratio', 1.0)
        ]).astype(np.float32)
        return obs
        
    def step(self, action):
        row = self.df.iloc[self.current_step]
        price = row['close']
        reward = 0.0
        
        # Commission logic
        COST = 0.0005 + row.get('spread_pct', 0.0001)
        
        if self.position == 0:
            if action == 1: # Buy
                self.position = 1
                self.entry_price = price
                reward -= COST
                self.bars_held = 0
            elif action == 2: # Sell
                self.position = -1
                self.entry_price = price
                reward -= COST
                self.bars_held = 0
            elif action == 3: # Close (invalid when flat)
                reward -= 0.0001
        
        elif self.position == 1:
            if action == 2: # Reverse to short
                pnl = (price - self.entry_price) / self.entry_price
                reward = pnl - COST * 2
                self.position = -1
                self.entry_price = price
                self.bars_held = 0
            elif action == 3: # Close
                pnl = (price - self.entry_price) / self.entry_price
                reward = pnl - COST
                self.position = 0
                self.entry_price = 0.0
                self.bars_held = 0
            elif action == 1: # Buy (invalid when already long)
                reward -= 0.0001
                
        elif self.position == -1:
            if action == 1: # Reverse to long
                pnl = (self.entry_price - price) / self.entry_price
                reward = pnl - COST * 2
                self.position = 1
                self.entry_price = price
                self.bars_held = 0
            elif action == 3: # Close
                pnl = (self.entry_price - price) / self.entry_price
                reward = pnl - COST
                self.position = 0
                self.entry_price = 0.0
                self.bars_held = 0
            elif action == 2: # Sell (invalid when already short)
                reward -= 0.0001
                
        # If holding, apply small time decay penalty to force taking setups quickly
        if self.position != 0:
            self.bars_held += 1
            reward -= 0.00001
            
        self.current_step += 1
        
        done = False
        # Terminate episode after 1000 steps
        if self.current_step >= self.max_steps or (self.current_step - self.episode_start) >= 1000:
            done = True
            
        return self._get_obs(), float(reward), bool(done), False, {}

def train():
    print("[*] Initiating Phase 6 RL Engine Training (PPO)...")
    try:
        cm = import_module('create-model')
        df = cm.load_data()
        df = cm.add_features(df)
        df = df.dropna()
        print(f"[*] Loaded {len(df)} feature-rich candlesticks for Continuous RL Env.")
    except Exception as e:
        print("[!] Defaulting to local dummy data because pipeline failed import:", e)
        df = pd.DataFrame({
            "close": np.random.randn(10000).cumsum() + 20000,
            "order_imbalance": np.random.uniform(-1, 1, 10000),
            "spread_pct": np.random.uniform(0.0001, 0.0005, 10000),
            "depth_ratio": np.random.uniform(0.5, 2.0, 10000)
        })
    
    env = TradeExecutionEnv(df)
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, n_steps=2048)
    
    steps = 1000000
    print(f"[*] Training RL Agent for {steps} steps (Wait ~5-15 minutes)........")
    model.learn(total_timesteps=steps)
    
    models_dir = os.path.join(os.path.dirname(__file__), "intelligence", "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, 'rl_execution.zip')
    model.save(save_path)
    print(f"[*] RL Model saved to {save_path}")

if __name__ == "__main__":
    train()
