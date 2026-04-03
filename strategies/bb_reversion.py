import pandas as pd
import ta
from .base_strategy import BaseStrategy

class BBReversion(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("BBReversion", symbol, parameters)
        self.window = self.parameters.get("window", 20)
        self.dev = self.parameters.get("dev", 2)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.window:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        bb = ta.volatility.BollingerBands(df['close'], window=self.window, window_dev=self.dev)
        upper = bb.bollinger_hband().iloc[-1]
        lower = bb.bollinger_lband().iloc[-1]
        middle = bb.bollinger_mavg().iloc[-1]
        
        last_close = df['close'].iloc[-1]
        prev_close = df['close'].iloc[-2]

        # Bounce off lower band
        if prev_close <= lower and last_close > lower:
            return {'signal': 'BUY', 'reason': f'Price bounced off lower BB (${lower:.0f})', 'price': last_close}
        # Touch lower band directly
        elif last_close <= lower:
            return {'signal': 'BUY', 'reason': f'Price touching lower BB (${lower:.0f})', 'price': last_close}
        # Rejection from upper band
        elif prev_close >= upper and last_close < upper:
            return {'signal': 'SELL', 'reason': f'Price rejected from upper BB (${upper:.0f})', 'price': last_close}
        # Touch upper band directly
        elif last_close >= upper:
            return {'signal': 'SELL', 'reason': f'Price touching upper BB (${upper:.0f})', 'price': last_close}
        
        band_width = upper - lower
        pos_in_band = ((last_close - lower) / band_width) * 100 if band_width > 0 else 50
                
        return {'signal': 'HOLD', 'reason': f'Price at {pos_in_band:.0f}% of BB range. Lower=${lower:.0f} Upper=${upper:.0f}', 'price': last_close}
