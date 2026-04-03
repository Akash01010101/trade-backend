import pandas as pd
import ta
from .base_strategy import BaseStrategy

class Momentum(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("Momentum", symbol, parameters)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= 30:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': df['close'].iloc[-1] if not df.empty else 0}

        macd = ta.trend.MACD(df['close'])
        hist = macd.macd_diff()
        macd_line = macd.macd()
        signal_line = macd.macd_signal()
        
        last_hist = hist.iloc[-1]
        prev_hist = hist.iloc[-2]
        current_price = df['close'].iloc[-1]

        # MACD histogram zero-line cross
        if prev_hist < 0 and last_hist > 0:
            return {'signal': 'BUY', 'reason': f'MACD histogram flipped positive ({last_hist:.4f})', 'price': current_price}
        elif prev_hist > 0 and last_hist < 0:
            return {'signal': 'SELL', 'reason': f'MACD histogram flipped negative ({last_hist:.4f})', 'price': current_price}
        
        direction = "Bullish" if last_hist > 0 else "Bearish"
        return {'signal': 'HOLD', 'reason': f'{direction} momentum. Histogram={last_hist:.4f}, MACD={macd_line.iloc[-1]:.2f}, Signal={signal_line.iloc[-1]:.2f}', 'price': current_price}
