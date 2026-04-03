import pandas as pd
from abc import ABC, abstractmethod

class BaseStrategy(ABC):
    def __init__(self, name: str, symbol: str, parameters: dict = None):
        self.name = name
        self.symbol = symbol
        self.parameters = parameters if parameters else {}
        self.current_position = None # None, "LONG", "SHORT"
        
    @abstractmethod
    def evaluate(self, df: pd.DataFrame) -> dict:
        """
        Takes OHLCV dataframe and returns:
        { 'signal': 'BUY' | 'SELL' | 'HOLD', 'reason': '...', 'price': float }
        """
        pass
