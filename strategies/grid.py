import pandas as pd
import ta
from .base_strategy import BaseStrategy

class Grid(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("Grid Trading", symbol, parameters)
        self.period = self.parameters.get("period", 20)
        self.grid_percent = self.parameters.get("grid_percent", 0.3)  # 0.3%
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.period:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': df['close'].iloc[-1] if not df.empty else 0}

        sma = ta.trend.SMAIndicator(df['close'], window=self.period).sma_indicator().iloc[-1]
        current_price = df['close'].iloc[-1]

        lower_grid = sma * (1 - (self.grid_percent / 100))
        upper_grid = sma * (1 + (self.grid_percent / 100))

        if current_price < lower_grid:
            return {'signal': 'BUY', 'reason': f'Price below lower grid (${lower_grid:.0f})', 'price': current_price}
        elif current_price > upper_grid:
            return {'signal': 'SELL', 'reason': f'Price above upper grid (${upper_grid:.0f})', 'price': current_price}
        
        dev_pct = ((current_price - sma) / sma) * 100
                
        return {'signal': 'HOLD', 'reason': f'Inside grid ({dev_pct:+.3f}% from SMA ${sma:.0f}). Grid={self.grid_percent}%', 'price': current_price}
