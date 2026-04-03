import pandas as pd
from .base_strategy import BaseStrategy

class SRBreakout(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("SRBreakout", symbol, parameters)
        self.lookback = self.parameters.get("lookback", 14)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.lookback + 1:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        highest_high = df['high'].iloc[-(self.lookback+1):-1].max()
        lowest_low = df['low'].iloc[-(self.lookback+1):-1].min()
        
        current_close = df['close'].iloc[-1]

        if current_close > highest_high:
            return {'signal': 'BUY', 'reason': f'Broke {self.lookback}-bar resistance (${highest_high:.0f})', 'price': current_close}
        elif current_close < lowest_low:
            return {'signal': 'SELL', 'reason': f'Broke {self.lookback}-bar support (${lowest_low:.0f})', 'price': current_close}
        
        dist_resistance = ((highest_high - current_close) / current_close) * 100
        dist_support = ((current_close - lowest_low) / current_close) * 100
                
        return {'signal': 'HOLD', 'reason': f'In range. Resistance ${highest_high:.0f} ({dist_resistance:.2f}%), Support ${lowest_low:.0f} ({dist_support:.2f}%)', 'price': current_close}
