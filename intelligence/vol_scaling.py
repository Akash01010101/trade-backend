"""
Volatility Scaling (Risk Parity) — adjusts position sizes based on
current market volatility to maintain a constant level of risk.

High volatility → reduce position size
Low volatility  → increase position size
"""
import numpy as np
import pandas as pd


class VolatilityScaler:
    """
    Scales position sizes to target a constant portfolio volatility.
    
    Formula: scaled_size = (target_vol / current_vol) * base_size
    Clamped to [0.3x, 2.0x] to avoid extremes.
    """
    
    def __init__(self, target_daily_vol: float = 0.01, vol_window: int = 20):
        """
        Args:
            target_daily_vol: target daily portfolio volatility (1% = 0.01)
            vol_window: rolling window for volatility calculation
        """
        self.target_daily_vol = target_daily_vol
        self.vol_window = vol_window
        self.min_scale = 0.3
        self.max_scale = 2.0
    
    def compute_scale(self, df: pd.DataFrame) -> dict:
        """
        Compute position size scaling factor based on current volatility.
        
        Returns dict with scale factor and diagnostics.
        """
        if len(df) < self.vol_window + 5:
            return {
                "scale": 1.0,
                "current_vol": 0,
                "target_vol": self.target_daily_vol,
                "reason": "Not enough data for volatility scaling"
            }
        
        closes = df['close']
        
        # Calculate daily volatility from 5m candles
        # Each day has 288 five-minute candles, so annualize appropriately
        log_returns = np.log(closes / closes.shift(1)).dropna()
        
        # Rolling volatility (per-bar)
        current_vol_per_bar = float(log_returns.rolling(window=self.vol_window).std().iloc[-1])
        
        if current_vol_per_bar <= 0 or np.isnan(current_vol_per_bar):
            return {
                "scale": 1.0,
                "current_vol": 0,
                "target_vol": self.target_daily_vol,
                "reason": "Cannot compute volatility"
            }
        
        # Convert per-bar vol to daily vol (288 5m bars per day)
        current_daily_vol = current_vol_per_bar * np.sqrt(288)
        
        # Scale factor
        raw_scale = self.target_daily_vol / current_daily_vol
        clamped_scale = float(np.clip(raw_scale, self.min_scale, self.max_scale))
        
        return {
            "scale": round(clamped_scale, 3),
            "current_vol": round(current_daily_vol, 6),
            "target_vol": self.target_daily_vol,
            "raw_scale": round(raw_scale, 3),
            "reason": f"Daily vol={current_daily_vol:.4f}, target={self.target_daily_vol}, scale={clamped_scale:.2f}x"
        }


# Singleton
vol_scaler = VolatilityScaler()
