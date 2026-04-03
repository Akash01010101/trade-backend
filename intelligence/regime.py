import numpy as np
import pandas as pd


class RegimeDetector:
    """
    Market Regime Detection using:
    1. Hurst Exponent — trending vs mean-reverting vs random walk
    2. Volatility Regime — low / normal / high based on rolling std dev percentile
    3. Volatility Clustering — detects if current vol is spiking vs average
    
    Returns one of: TRENDING, RANGING, VOLATILE, RANDOM
    """
    
    REGIMES = {
        "TRENDING": "Momentum/breakout strategies favored",
        "RANGING": "Mean reversion/grid strategies favored",
        "VOLATILE": "Reduce exposure, tighten stops",
        "RANDOM": "No exploitable structure — avoid trading"
    }
    
    def __init__(self, vol_window: int = 20, hurst_window: int = 100):
        self.vol_window = vol_window
        self.hurst_window = hurst_window
    
    @staticmethod
    def hurst_exponent(series: np.ndarray, max_lag: int = 20) -> float:
        """
        Calculate the Hurst exponent using R/S (Rescaled Range) analysis.
        H > 0.6  → Trending (persistent)
        H < 0.4  → Mean-reverting (anti-persistent)
        0.4-0.6  → Random walk
        """
        if len(series) < max_lag * 2:
            return 0.5  # Default to random walk if not enough data
        
        lags = range(2, max_lag)
        rs_values = []
        
        for lag in lags:
            # Split series into chunks of size `lag`
            chunks = [series[i:i+lag] for i in range(0, len(series) - lag + 1, lag)]
            rs_per_chunk = []
            
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                mean = np.mean(chunk)
                deviations = chunk - mean
                cumulative = np.cumsum(deviations)
                R = np.max(cumulative) - np.min(cumulative)
                S = np.std(chunk, ddof=1)
                if S > 0:
                    rs_per_chunk.append(R / S)
            
            if rs_per_chunk:
                rs_values.append(np.mean(rs_per_chunk))
            else:
                rs_values.append(1.0)
        
        # Fit log(R/S) vs log(lag) to get Hurst exponent
        log_lags = np.log(list(lags))
        log_rs = np.log(rs_values)
        
        # Linear regression
        coeffs = np.polyfit(log_lags, log_rs, 1)
        hurst = coeffs[0]
        
        return float(np.clip(hurst, 0.0, 1.0))
    
    def detect_volatility_regime(self, df: pd.DataFrame) -> dict:
        """
        Classify volatility as LOW, NORMAL, or HIGH based on 
        current rolling vol vs historical distribution.
        """
        closes = df['close']
        log_returns = np.log(closes / closes.shift(1)).dropna()
        
        rolling_vol = log_returns.rolling(window=self.vol_window).std()
        current_vol = rolling_vol.iloc[-1]
        hist_vol = rolling_vol.dropna()
        
        if len(hist_vol) < 20 or np.isnan(current_vol):
            return {"level": "NORMAL", "percentile": 50, "current_vol": 0}
        
        vol_percentile = float((hist_vol < current_vol).sum() / len(hist_vol) * 100)
        avg_vol = float(hist_vol.mean())
        vol_ratio = float(current_vol / avg_vol) if avg_vol > 0 else 1.0
        
        if vol_percentile > 80 or vol_ratio > 2.0:
            level = "HIGH"
        elif vol_percentile < 20:
            level = "LOW"
        else:
            level = "NORMAL"
        
        return {
            "level": level,
            "percentile": round(vol_percentile, 1),
            "current_vol": round(float(current_vol), 6),
            "avg_vol": round(avg_vol, 6),
            "vol_ratio": round(vol_ratio, 2)
        }
    
    def detect(self, df: pd.DataFrame) -> dict:
        """
        Full regime detection combining Hurst exponent and volatility analysis.
        Returns regime name + diagnostic details.
        """
        if len(df) < self.hurst_window:
            return {
                "regime": "RANDOM",
                "hurst": 0.5,
                "volatility": {"level": "NORMAL", "percentile": 50},
                "reason": "Not enough data for regime detection"
            }
        
        # Hurst exponent on recent closes
        closes = df['close'].iloc[-self.hurst_window:].values
        hurst = self.hurst_exponent(closes)
        
        # Volatility regime
        vol_info = self.detect_volatility_regime(df)
        
        # Decision logic
        if vol_info["level"] == "HIGH":
            regime = "VOLATILE"
            reason = f"High volatility ({vol_info['percentile']:.0f}th %ile, {vol_info['vol_ratio']:.1f}x avg). Hurst={hurst:.3f}"
        elif hurst > 0.6:
            regime = "TRENDING"
            reason = f"Hurst={hurst:.3f} (persistent/trending). Vol={vol_info['level']} ({vol_info['percentile']:.0f}th %ile)"
        elif hurst < 0.4:
            regime = "RANGING"
            reason = f"Hurst={hurst:.3f} (anti-persistent/mean-reverting). Vol={vol_info['level']} ({vol_info['percentile']:.0f}th %ile)"
        else:
            regime = "RANDOM"
            reason = f"Hurst={hurst:.3f} (random walk). Vol={vol_info['level']} ({vol_info['percentile']:.0f}th %ile)"
        
        return {
            "regime": regime,
            "hurst": round(hurst, 4),
            "volatility": vol_info,
            "reason": reason,
            "strategy_guidance": self.REGIMES[regime]
        }
    
    def get_allowed_strategies(self, regime: str) -> list:
        """
        Return which strategy classes should be active under the given regime.
        """
        if regime == "TRENDING":
            return ['MACrossover', 'ReturnMomentum', 'SRBreakout', 'Supertrend', 'VolBreakout', 'Momentum', 'MachineLearning']
        elif regime == "RANGING":
            return ['MeanReversion', 'Grid', 'BBReversion', 'RSIReversion', 'Regression', 'MachineLearning']
        elif regime == "VOLATILE":
            # All strategies allowed but with reduced position sizes
            return ['MeanReversion', 'MACrossover', 'RSIReversion', 'BBReversion', 'Supertrend', 
                    'Grid', 'ReturnMomentum', 'VolBreakout', 'Regression', 'SRBreakout',
                    'Momentum', 'EMARibbon', 'MachineLearning']
        else:  # RANDOM
            return []  # No trading in random walk regime
    
    def get_position_scale(self, regime: str) -> float:
        """
        Position size multiplier based on regime.
        """
        if regime == "TRENDING":
            return 1.0       # Full size
        elif regime == "RANGING":
            return 1.0       # Full size
        elif regime == "VOLATILE":
            return 0.5       # Half size
        else:
            return 0.0       # No trading


regime_detector = RegimeDetector()
