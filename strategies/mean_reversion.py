import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy

class MeanReversion(BaseStrategy):
    """
    Pure statistical mean reversion using z-score.
    No indicators — just rolling mean, std dev, and z-score.
    
    BUY when price is 2σ below the mean (oversold statistically)
    SELL when price is 2σ above the mean (overbought statistically)
    """
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("MeanReversion", symbol, parameters)
        self.window = self.parameters.get("window", 50)
        self.z_buy = self.parameters.get("z_buy", -2.0)
        self.z_sell = self.parameters.get("z_sell", 2.0)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.window:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        closes = df['close']
        current_price = closes.iloc[-1]
        
        # Rolling statistics
        rolling_mean = closes.rolling(window=self.window).mean().iloc[-1]
        rolling_std = closes.rolling(window=self.window).std().iloc[-1]
        
        if rolling_std == 0 or np.isnan(rolling_std):
            return {'signal': 'HOLD', 'reason': 'Zero volatility — flat market', 'price': current_price}
        
        # Z-score: how many standard deviations away from the mean
        z_score = (current_price - rolling_mean) / rolling_std
        
        if z_score <= self.z_buy:
            return {
                'signal': 'BUY',
                'reason': f'Z-score={z_score:.3f} (below {self.z_buy}σ). Price ${current_price:.0f} << Mean ${rolling_mean:.0f}',
                'price': current_price,
                'confidence': min(abs(z_score) / 3 * 100, 100)
            }
        elif z_score >= self.z_sell:
            return {
                'signal': 'SELL',
                'reason': f'Z-score={z_score:.3f} (above {self.z_sell}σ). Price ${current_price:.0f} >> Mean ${rolling_mean:.0f}',
                'price': current_price,
                'confidence': min(abs(z_score) / 3 * 100, 100)
            }
        
        return {
            'signal': 'HOLD',
            'reason': f'Z-score={z_score:.3f} (neutral zone [{self.z_buy}, {self.z_sell}]). Mean=${rolling_mean:.0f} Std=${rolling_std:.2f}',
            'price': current_price
        }
