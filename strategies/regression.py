import pandas as pd
import numpy as np
from .base_strategy import BaseStrategy

class Regression(BaseStrategy):
    """
    Linear regression channel strategy.
    Fits a linear regression line to recent prices and trades
    deviations from the predicted price.
    
    BUY when price is far below the regression line.
    SELL when price is far above the regression line.
    Pure numpy — no indicator library.
    """
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("Regression", symbol, parameters)
        self.window = self.parameters.get("window", 50)
        self.dev_threshold = self.parameters.get("dev_threshold", 2.0)
        
    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) <= self.window:
            return {'signal': 'HOLD', 'reason': 'Not enough data', 'price': 0}

        closes = df['close'].iloc[-self.window:].values
        current_price = closes[-1]
        
        # Fit linear regression: y = mx + b
        x = np.arange(len(closes))
        coeffs = np.polyfit(x, closes, 1)  # [slope, intercept]
        slope = coeffs[0]
        
        # Predicted values along the regression line
        predicted = np.polyval(coeffs, x)
        
        # Residuals
        residuals = closes - predicted
        residual_std = np.std(residuals)
        
        if residual_std == 0:
            return {'signal': 'HOLD', 'reason': 'Zero residual std — perfectly linear', 'price': current_price}
        
        # Current deviation from regression line (in standard deviations)
        current_predicted = predicted[-1]
        deviation = (current_price - current_predicted) / residual_std
        
        # Slope direction for context
        slope_pct = (slope / current_price) * 100 * self.window  # approx % change over window
        trend = "Uptrend" if slope > 0 else "Downtrend"
        
        if deviation <= -self.dev_threshold:
            return {
                'signal': 'BUY',
                'reason': f'Price {deviation:.2f}σ BELOW regression ({trend}, slope {slope_pct:+.2f}%). Predicted: ${current_predicted:.0f}',
                'price': current_price,
                'confidence': min(abs(deviation) / 3 * 100, 100)
            }
        elif deviation >= self.dev_threshold:
            return {
                'signal': 'SELL',
                'reason': f'Price {deviation:.2f}σ ABOVE regression ({trend}, slope {slope_pct:+.2f}%). Predicted: ${current_predicted:.0f}',
                'price': current_price,
                'confidence': min(abs(deviation) / 3 * 100, 100)
            }
        
        return {
            'signal': 'HOLD',
            'reason': f'Deviation={deviation:+.2f}σ (threshold ±{self.dev_threshold}σ). {trend} (slope {slope_pct:+.2f}%). Predicted=${current_predicted:.0f}',
            'price': current_price
        }
