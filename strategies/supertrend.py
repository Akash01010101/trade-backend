import pandas as pd
import ta
from .base_strategy import BaseStrategy

class Supertrend(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("Supertrend", symbol, parameters)
        self.period = self.parameters.get("period", 10)
        self.multiplier = self.parameters.get("multiplier", 2.0)

    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.period:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': df['close'].iloc[-1] if not df.empty else 0}
            
        atr = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=self.period).average_true_range()
        hl2 = (df['high'] + df['low']) / 2
        
        upperband = hl2 + (self.multiplier * atr)
        lowerband = hl2 - (self.multiplier * atr)
        
        last_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        last_upper = upperband.iloc[-2]
        last_lower = lowerband.iloc[-2]
        
        if last_close > last_upper:
            return {'signal': 'BUY', 'reason': f'Price broke above Supertrend upper (${last_upper:.0f})', 'price': last_close}
        elif last_close < last_lower:
            return {'signal': 'SELL', 'reason': f'Price broke below Supertrend lower (${last_lower:.0f})', 'price': last_close}
        
        dist_upper = ((last_upper - last_close) / last_close) * 100
        dist_lower = ((last_close - last_lower) / last_close) * 100
                
        return {'signal': 'HOLD', 'reason': f'In channel. Upper ${last_upper:.0f} ({dist_upper:.2f}% away), Lower ${last_lower:.0f} ({dist_lower:.2f}% away)', 'price': last_close}
