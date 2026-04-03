import pandas as pd
import numpy as np
from typing import Dict, List, Any
import datetime

# Import strategies
from strategies.ma_crossover import MACrossover
from strategies.rsi_reversion import RSIReversion
from strategies.ema_ribbon import EMARibbon
from strategies.bb_reversion import BBReversion
from strategies.supertrend import Supertrend
from strategies.grid import Grid
from strategies.momentum import Momentum
from strategies.mean_reversion import MeanReversion
from strategies.return_momentum import ReturnMomentum
from strategies.vol_breakout import VolBreakout
from strategies.regression import Regression

# Import intelligence modules
from intelligence.regime import regime_detector
from intelligence.entropy import entropy_filter

class Backtester:
    def __init__(self):
        self.strategy_classes = {
            'MACrossover': MACrossover,
            'RSIReversion': RSIReversion,
            'EMARibbon': EMARibbon,
            'Supertrend': Supertrend,
            'BBReversion': BBReversion,
            'Grid': Grid,
            'Momentum': Momentum,
            'MeanReversion': MeanReversion,
            'ReturnMomentum': ReturnMomentum,
            'VolBreakout': VolBreakout,
            'Regression': Regression
        }

    def run_backtest(self, df: pd.DataFrame, strategy_name: str, symbol: str, initial_capital: float = 1000.0, apply_intelligence: bool = True) -> Dict[str, Any]:
        """
        Runs a vectorized/iterative backtest of a single strategy over historical data.
        """
        if strategy_name not in self.strategy_classes:
            return {"error": f"Strategy {strategy_name} not found"}
            
        if df.empty or len(df) < 100:
            return {"error": "Not enough data for backtesting (minimum 100 periods required)"}
            
        strategy = self.strategy_classes[strategy_name](symbol)
        
        # Backtest state
        capital = initial_capital
        position = 0      # 1 for Long, -1 for Short, 0 for Flat
        entry_price = 0.0
        trades: List[Dict] = []
        equity_curve = [initial_capital]
        
        initial_balance = initial_capital
        
        TP_PCT = 2.5 / 100  # Default 2.5%
        SL_PCT = 1.5 / 100  # Default 1.5%
        
        # We will hold one trade at a time for backtesting simplicityrade
        
        # Engine settings
        FEE_PCT = 0.001     # Binance default 0.1% per trade

        # We need to simulate the engine's 60-second loop. 
        # For backtesting, we iterate through the dataframe bar by bar starting from a safe offset
        start_idx = 100
        
        for i in range(start_idx, len(df)):
            current_bar = df.iloc[i]
            current_price = current_bar['close']
            current_time = current_bar.name if isinstance(current_bar.name, datetime.datetime) else current_bar.get('timestamp', i)
            
            # 1. Check open positions for TP/SL using HIGH/LOW of the bar
            if position != 0:
                high_price = current_bar['high']
                low_price = current_bar['low']
                
                # Check for Long TP/SL
                if position == 1:
                    tp_price = entry_price * (1 + TP_PCT)
                    sl_price = entry_price * (1 - SL_PCT)
                    
                    if high_price >= tp_price:
                        # TP Hit
                        pnl = (tp_price - entry_price) / entry_price
                        pnl_val = capital * pnl
                        fee = capital * FEE_PCT * 2 # Entry and Exit
                        capital += pnl_val - fee
                        trades.append({"type": "WIN", "side": "LONG", "entry": entry_price, "exit": tp_price, "pnl_pct": pnl, "pnl_val": pnl_val - fee, "time": current_time, "reason": "TP"})
                        position = 0
                    elif low_price <= sl_price:
                        # SL Hit
                        pnl = (sl_price - entry_price) / entry_price
                        pnl_val = capital * pnl
                        fee = capital * FEE_PCT * 2
                        capital += pnl_val - fee
                        trades.append({"type": "LOSS", "side": "LONG", "entry": entry_price, "exit": sl_price, "pnl_pct": pnl, "pnl_val": pnl_val - fee, "time": current_time, "reason": "SL"})
                        position = 0
                
                # Check for Short TP/SL (simulated)
                elif position == -1:
                    tp_price = entry_price * (1 - TP_PCT)
                    sl_price = entry_price * (1 + SL_PCT)
                    
                    if low_price <= tp_price:
                        # TP Hit
                        pnl = (entry_price - tp_price) / entry_price
                        pnl_val = capital * pnl
                        fee = capital * FEE_PCT * 2
                        capital += pnl_val - fee
                        trades.append({"type": "WIN", "side": "SHORT", "entry": entry_price, "exit": tp_price, "pnl_pct": pnl, "pnl_val": pnl_val - fee, "time": current_time, "reason": "TP"})
                        position = 0
                    elif high_price >= sl_price:
                        # SL Hit
                        pnl = (entry_price - sl_price) / entry_price
                        pnl_val = capital * pnl
                        fee = capital * FEE_PCT * 2
                        capital += pnl_val - fee
                        trades.append({"type": "LOSS", "side": "SHORT", "entry": entry_price, "exit": sl_price, "pnl_pct": pnl, "pnl_val": pnl_val - fee, "time": current_time, "reason": "SL"})
                        position = 0

            # 2. Strategy Evaluation (if not in position)
            # Pass a slice of the dataframe up to the current bar to simulate historical evaluation
            if position == 0:
                history_df = df.iloc[:i+1]
                
                # Apply Market Intelligence filters
                skip_trade = False
                if apply_intelligence:
                    regime_info = regime_detector.detect(history_df)
                    regime = regime_info["regime"]
                    
                    entropy_info = entropy_filter.analyze(history_df)
                    if not entropy_info.get("should_trade", True) and regime == "RANDOM":
                        skip_trade = True
                    
                    allowed = regime_detector.get_allowed_strategies(regime)
                    if allowed and strategy_name not in allowed:
                        skip_trade = True
                        
                    if regime_detector.get_position_scale(regime) == 0:
                        skip_trade = True
                
                if not skip_trade:
                    result = strategy.evaluate(history_df)
                    signal = result['signal']
                    
                    if signal == 'BUY':
                        position = 1
                        entry_price = current_price
                    elif signal == 'SELL':
                        position = -1
                        entry_price = current_price

            equity_curve.append(capital)

        # 3. Calculate Meta Metrics
        win_count = sum(1 for t in trades if t["type"] == "WIN")
        loss_count = sum(1 for t in trades if t["type"] == "LOSS")
        total_trades = win_count + loss_count
        win_rate = win_count / total_trades * 100 if total_trades > 0 else 0
        
        gross_profit = sum(t["pnl_val"] for t in trades if t["type"] == "WIN")
        gross_loss = abs(sum(t["pnl_val"] for t in trades if t["type"] == "LOSS"))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)
        
        total_return_pct = ((capital - initial_capital) / initial_capital) * 100
        
        # Max Drawdown
        equity_series = pd.Series(equity_curve)
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = abs(drawdown.min() * 100) if not drawdown.empty else 0.0
        
        return {
            "strategy": strategy_name,
            "symbol": symbol,
            "initial_capital": initial_capital,
            "final_capital": round(capital, 2),
            "total_return_pct": round(total_return_pct, 2),
            "total_trades": total_trades,
            "win_rate": round(win_rate, 2),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "trades": trades
        }

backtester_engine = Backtester()
