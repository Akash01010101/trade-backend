import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy

class VolBreakout(BaseStrategy):
    """
    Statistical volatility breakout.
    Detects periods of low volatility (compression) and enters
    on a breakout in the direction of the move.
    
    Uses std dev of log returns instead of Bollinger Bands.
    """
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("VolBreakout", symbol, parameters)
        self.vol_window = self.parameters.get("vol_window", 20)
        self.lookback = self.parameters.get("lookback", 100)
        self.compression_percentile = self.parameters.get("compression_percentile", 30)
        self.breakout_mult = self.parameters.get("breakout_mult", 1.5)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.lookback:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        closes = df['close']
        current_price = closes.iloc[-1]
        
        # Calculate log returns
        log_returns = np.log(closes / closes.shift(1)).dropna()
        
        # Rolling volatility (std dev of log returns)
        rolling_vol = log_returns.rolling(window=self.vol_window).std()
        current_vol = rolling_vol.iloc[-1]
        
        if np.isnan(current_vol) or current_vol == 0:
            return {'signal': 'HOLD', 'reason': 'Cannot compute volatility', 'price': current_price}
        
        # Historical volatility distribution
        hist_vol = rolling_vol.iloc[-self.lookback:].dropna()
        if len(hist_vol) < 20:
            return {'signal': 'HOLD', 'reason': 'Not enough volatility history', 'price': current_price}
        
        vol_percentile = (hist_vol < current_vol).sum() / len(hist_vol) * 100
        
        # Previous candle's volatility for compression detection
        prev_vol = rolling_vol.iloc[-2]
        
        # Detect compression: current vol was low, now expanding
        is_compressed = vol_percentile < self.compression_percentile
        
        # Breakout: price moved more than breakout_mult * recent std dev
        recent_std = closes.iloc[-self.vol_window:].std()
        price_change = current_price - closes.iloc[-2]
        breakout_threshold = recent_std * (self.breakout_mult / 100)
        
        if not is_compressed and prev_vol < np.percentile(hist_vol, self.compression_percentile):
            # Was compressed, now breaking out
            if price_change > 0:
                return {
                    'signal': 'BUY',
                    'reason': f'Volatility breakout UP. Vol expanded from {vol_percentile:.0f}th %ile. Change: ${price_change:.2f}',
                    'price': current_price,
                    'confidence': min(vol_percentile, 100)
                }
            elif price_change < 0:
                return {
                    'signal': 'SELL',
                    'reason': f'Volatility breakout DOWN. Vol expanded from {vol_percentile:.0f}th %ile. Change: ${price_change:.2f}',
                    'price': current_price,
                    'confidence': min(vol_percentile, 100)
                }
        
        if is_compressed:
            return {
                'signal': 'HOLD',
                'reason': f'Volatility COMPRESSED ({vol_percentile:.0f}th %ile < {self.compression_percentile}). Waiting for breakout...',
                'price': current_price
            }
        
        return {
            'signal': 'HOLD',
            'reason': f'Normal volatility ({vol_percentile:.0f}th %ile). No compression/breakout detected.',
            'price': current_price
        }
