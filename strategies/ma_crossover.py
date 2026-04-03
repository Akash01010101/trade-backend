import pandas as pd
import ta
from .base_strategy import BaseStrategy

class MACrossover(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("MACrossover", symbol, parameters)
        self.fast_period = self.parameters.get("fast_period", 9)
        self.slow_period = self.parameters.get("slow_period", 21)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.slow_period:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        fast_ema = ta.trend.EMAIndicator(df['close'], window=self.fast_period).ema_indicator()
        slow_ema = ta.trend.EMAIndicator(df['close'], window=self.slow_period).ema_indicator()
        
        last_fast = fast_ema.iloc[-1]
        last_slow = slow_ema.iloc[-1]
        prev_fast = fast_ema.iloc[-2]
        prev_slow = slow_ema.iloc[-2]
        current_price = df['close'].iloc[-1]
        
        diff_pct = ((last_fast - last_slow) / last_slow) * 100

        # Crossover detection
        if prev_fast <= prev_slow and last_fast > last_slow:
            return {'signal': 'BUY', 'reason': f'EMA{self.fast_period} crossed above EMA{self.slow_period}', 'price': current_price}
        elif prev_fast >= prev_slow and last_fast < last_slow:
            return {'signal': 'SELL', 'reason': f'EMA{self.fast_period} crossed below EMA{self.slow_period}', 'price': current_price}
        
        # Diagnostic HOLD reason
        if last_fast > last_slow:
            return {'signal': 'HOLD', 'reason': f'Bullish trend (fast above slow by {diff_pct:.3f}%), waiting for crossover event', 'price': current_price}
        else:
            return {'signal': 'HOLD', 'reason': f'Bearish trend (fast below slow by {abs(diff_pct):.3f}%), waiting for crossover event', 'price': current_price}
