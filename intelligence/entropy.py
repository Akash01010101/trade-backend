import numpy as np
import pandas as pd


class EntropyFilter:
    """
    Shannon Entropy analysis of market price returns.
    
    High entropy → market is random → avoid trading
    Low entropy  → market has exploitable structure → trade
    
    Uses discretized returns binned into categories 
    and calculates Shannon entropy of the distribution.
    """
    
    def __init__(self, window: int = 50, num_bins: int = 10, threshold: float = 0.85):
        self.window = window
        self.num_bins = num_bins
        self.threshold = threshold  # Normalized entropy threshold (0-1)
    
    @staticmethod
    def shannon_entropy(series: np.ndarray, num_bins: int = 10) -> float:
        """
        Calculate normalized Shannon entropy of a return series.
        Returns value between 0 (perfectly predictable) and 1 (perfectly random).
        """
        if len(series) < 5:
            return 1.0  # Assume random if too few data points
        
        # Discretize returns into bins
        hist, _ = np.histogram(series, bins=num_bins)
        
        # Convert to probabilities
        probs = hist / hist.sum()
        probs = probs[probs > 0]  # Remove zero-probability bins
        
        if len(probs) <= 1:
            return 0.0
        
        # Shannon entropy
        entropy = -np.sum(probs * np.log2(probs))
        
        # Normalize by max possible entropy (uniform distribution)
        max_entropy = np.log2(num_bins)
        normalized = entropy / max_entropy if max_entropy > 0 else 0
        
        return float(normalized)
    
    def analyze(self, df: pd.DataFrame) -> dict:
        """
        Analyze the recent market entropy.
        Returns whether trading is advisable.
        """
        if len(df) < self.window:
            return {
                "should_trade": False,
                "entropy": 1.0,
                "reason": "Not enough data for entropy analysis"
            }
        
        closes = df['close'].iloc[-self.window:]
        returns = closes.pct_change().dropna().values
        
        if len(returns) < 10:
            return {
                "should_trade": False,
                "entropy": 1.0,
                "reason": "Not enough returns data"
            }
        
        entropy = self.shannon_entropy(returns, self.num_bins)
        
        should_trade = entropy < self.threshold
        
        if should_trade:
            reason = f"Entropy={entropy:.3f} (below {self.threshold}). Market has exploitable structure."
        else:
            reason = f"Entropy={entropy:.3f} (above {self.threshold}). Market is too random — avoid trading."
        
        return {
            "should_trade": should_trade,
            "entropy": round(entropy, 4),
            "threshold": self.threshold,
            "reason": reason
        }


entropy_filter = EntropyFilter()
