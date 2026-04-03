import pandas as pd
import ta
from .base_strategy import BaseStrategy

class RSIReversion(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("RSIReversion", symbol, parameters)
        self.period = self.parameters.get("period", 14)
        self.oversold = self.parameters.get("oversold", 30)
        self.overbought = self.parameters.get("overbought", 70)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.period:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        rsi_series = ta.momentum.RSIIndicator(df['close'], window=self.period).rsi()
        last_rsi = rsi_series.iloc[-1]
        prev_rsi = rsi_series.iloc[-2]
        current_price = df['close'].iloc[-1]

        # Buy when RSI crosses above oversold
        if prev_rsi <= self.oversold and last_rsi > self.oversold:
            return {'signal': 'BUY', 'reason': f'RSI crossed above oversold ({self.oversold}): {last_rsi:.1f}', 'price': current_price}
        # Sell when RSI crosses below overbought
        elif prev_rsi >= self.overbought and last_rsi < self.overbought:
            return {'signal': 'SELL', 'reason': f'RSI crossed below overbought ({self.overbought}): {last_rsi:.1f}', 'price': current_price}
        # Also trigger on extreme levels directly
        elif last_rsi < self.oversold:
            return {'signal': 'BUY', 'reason': f'RSI deeply oversold at {last_rsi:.1f}', 'price': current_price}
        elif last_rsi > self.overbought:
            return {'signal': 'SELL', 'reason': f'RSI deeply overbought at {last_rsi:.1f}', 'price': current_price}
                
        return {'signal': 'HOLD', 'reason': f'RSI neutral at {last_rsi:.1f} (range {self.oversold}-{self.overbought})', 'price': current_price}
