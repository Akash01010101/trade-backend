import pandas as pd

class VolumeFilter:
    def __init__(self, period: int = 20, multiplier: float = 1.5):
        """
        Filters out 'fakeout' signals by ensuring the current bar's volume
        is significantly higher than the rolling average volume.
        
        :param period: Lookback period for average volume.
        :param multiplier: Required volume spike (e.g. 1.5x average).
        """
        self.period = period
        self.multiplier = multiplier

    def is_valid_volume(self, df: pd.DataFrame) -> bool:
        """
        Returns True if the very last closed candle in the dataframe 
        has a volume spike. Otherwise False.
        """
        if df.empty or len(df) <= self.period:
            return True  # Not enough data to filter, allow trade
            
        if 'volume' not in df.columns:
            return True
            
        try:
            # We look at the rolling volume up to the previous bar
            # so the current bar is compared against the *recent* average, not including itself.
            avg_vol = df['volume'].rolling(window=self.period).mean().shift(1).iloc[-1]
            current_vol = df['volume'].iloc[-1]
            
            if pd.isna(avg_vol) or avg_vol == 0:
                return True
                
            is_anomaly = current_vol > (avg_vol * self.multiplier)
            return is_anomaly
            
        except Exception as e:
            print(f"Volume Filter Error: {e}")
            return True

volume_filter = VolumeFilter()
