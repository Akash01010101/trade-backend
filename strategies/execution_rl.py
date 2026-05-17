import os
import numpy as np
import pandas as pd

try:
    from stable_baselines3 import PPO
except ImportError:
    PPO = None

# Cache model in memory
_rl_model = None

def get_rl_action(last_row, payload, position=0, entry_price=0.0, bars_held=0):
    """
    Returns an action from the continuous RL engine.
    Actions: 0 = Hold, 1 = Buy, 2 = Sell, 3 = Close
    
    Args:
        last_row: DataFrame row with latest candle + microstructure features
        payload: dict with 'price', 'confidence', 'signal'
        position: int  (1=Long, -1=Short, 0=Flat)
        entry_price: float  (entry price of current position, 0 if flat)
        bars_held: int  (how many candles the current position has been held)
    """
    global _rl_model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'intelligence', 'models', 'rl_execution.zip')
    
    if PPO is None:
        return 1  # Pass-through if SB3 not installed
        
    if not os.path.exists(model_path):
        return 1  # Pass-through if model not trained yet
        
    if _rl_model is None:
        _rl_model = PPO.load(model_path)
        
    # Build same state vector the environment was trained on:
    # [price, current_position, unrealized_pnl, bars_held, order_imbalance, spread_pct, depth_ratio]
    price = payload['price']
    
    unrealized_pnl = 0.0
    if position != 0 and entry_price > 0:
        if position == 1:
            unrealized_pnl = (price - entry_price) / entry_price
        else:
            unrealized_pnl = (entry_price - price) / entry_price
    
    imbalance = last_row.get('order_imbalance', pd.Series([0.0])).values[0] if hasattr(last_row, 'get') else 0.0
    spread = last_row.get('spread_pct', pd.Series([0.0001])).values[0] if hasattr(last_row, 'get') else 0.0001
    depth = last_row.get('depth_ratio', pd.Series([1.0])).values[0] if hasattr(last_row, 'get') else 1.0
    
    state = np.array([
        price,
        float(position),
        unrealized_pnl,
        float(bars_held),
        float(imbalance),
        float(spread),
        float(depth)
    ]).astype(np.float32)
    
    action, _states = _rl_model.predict(state, deterministic=True)
    return int(action)
