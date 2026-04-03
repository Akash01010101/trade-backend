import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy

class ReturnMomentum(BaseStrategy):
    """
    Pure return-based momentum — NO indicators.
    Calculates raw price returns over multiple lookback windows
    and computes a weighted momentum score.
    
    BUY when strong upward momentum persists across timeframes.
    SELL when strong downward momentum persists.
    """
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("ReturnMomentum", symbol, parameters)
        # On 5m candles: 12 bars = 1h, 48 bars = 4h, 72 bars = 6h
        self.windows = self.parameters.get("windows", [12, 48, 72])
        self.weights = self.parameters.get("weights", [0.5, 0.3, 0.2])
        self.threshold = self.parameters.get("threshold", 0.15)  # %
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        max_window = max(self.windows)
        if len(df) <= max_window:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        current_price = df['close'].iloc[-1]
        
        # Calculate raw returns for each lookback window
        returns = []
        details = []
        for w in self.windows:
            past_price = df['close'].iloc[-w]
            ret_pct = ((current_price - past_price) / past_price) * 100
            returns.append(ret_pct)
            details.append(f"{w}bar={ret_pct:+.3f}%")
        
        # Weighted momentum score
        momentum_score = sum(r * w for r, w in zip(returns, self.weights))
        
        if momentum_score > self.threshold:
            return {
                'signal': 'BUY',
                'reason': f'Strong upward momentum ({momentum_score:+.3f}%). Returns: {", ".join(details)}',
                'price': current_price,
                'confidence': min(abs(momentum_score) / 0.5 * 100, 100)
            }
        elif momentum_score < -self.threshold:
            return {
                'signal': 'SELL',
                'reason': f'Strong downward momentum ({momentum_score:+.3f}%). Returns: {", ".join(details)}',
                'price': current_price,
                'confidence': min(abs(momentum_score) / 0.5 * 100, 100)
            }
        
        return {
            'signal': 'HOLD',
            'reason': f'Weak momentum ({momentum_score:+.3f}%, threshold ±{self.threshold}%). Returns: {", ".join(details)}',
            'price': current_price
        }
