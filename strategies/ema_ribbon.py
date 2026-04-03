import pandas as pd
import ta
from .base_strategy import BaseStrategy

class EMARibbon(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("EMARibbon", symbol, parameters)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= 50:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        ema10 = ta.trend.EMAIndicator(df['close'], window=10).ema_indicator().iloc[-1]
        ema20 = ta.trend.EMAIndicator(df['close'], window=20).ema_indicator().iloc[-1]
        ema30 = ta.trend.EMAIndicator(df['close'], window=30).ema_indicator().iloc[-1]
        ema50 = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator().iloc[-1]
        
        current_price = df['close'].iloc[-1]

        aligned_up = ema10 > ema20 > ema30 > ema50
        aligned_down = ema10 < ema20 < ema30 < ema50

        if aligned_up and current_price > ema10:
            return {'signal': 'BUY', 'reason': 'EMA Ribbon fully aligned upward', 'price': current_price}
        elif aligned_down and current_price < ema10:
            return {'signal': 'SELL', 'reason': 'EMA Ribbon fully aligned downward', 'price': current_price}
        
        # Partial alignment check for diagnostics
        up_count = sum([ema10 > ema20, ema20 > ema30, ema30 > ema50])
        return {'signal': 'HOLD', 'reason': f'Ribbon partially aligned ({up_count}/3 bullish). EMA10={ema10:.0f} EMA50={ema50:.0f}', 'price': current_price}
