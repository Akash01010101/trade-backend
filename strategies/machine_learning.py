import pandas as pd
import numpy as np
import json
import os
import joblib
import ta
from .base_strategy import BaseStrategy
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy.orm import Session
import database

class MachineLearning(BaseStrategy):
    def __init__(self, symbol: str, parameters: dict = None):
        super().__init__("MachineLearning", symbol, parameters)
        self.model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        self.is_trained = False
        self.last_trained_time = None
        self.update_interval = 50 # Retrain every 50 evaluations
        self.evals_since_train = 0
        
        # Override with 100k base brain if exists
        path = "intelligence/models/ml_base.pkl"
        if os.path.exists(path):
            try:
                self.model = joblib.load(path)
                self.is_trained = True
                print(f"   [ML Robot] Loaded robust 100k-sample Base Brain from {path}!")
            except Exception as e:
                print(f"   [ML Robot] Failed to load base brain: {e}")
        
    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df_f = df.copy()
        
        # Technical Indicators
        df_f['rsi'] = ta.momentum.RSIIndicator(df_f['close'], window=14).rsi()
        macd = ta.trend.MACD(df_f['close'])
        df_f['macd'] = macd.macd()
        df_f['macd_signal'] = macd.macd_signal()
        
        bb = ta.volatility.BollingerBands(df_f['close'])
        df_f['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
        
        df_f['atr'] = ta.volatility.AverageTrueRange(df_f['high'], df_f['low'], df_f['close'], window=14).average_true_range()
        
        # Volume features
        df_f['vol_ratio'] = df_f['volume'] / df_f['volume'].rolling(20).mean()
        
        # Quantitative / Mathematically proven predictors
        df_f['log_return'] = np.log(df_f['close'] / df_f['close'].shift(1))
        df_f['return_volatility'] = df_f['log_return'].rolling(window=20).std()
        df_f['price_z_score'] = (df_f['close'] - df_f['close'].rolling(window=20).mean()) / df_f['close'].rolling(window=20).std()
        df_f['hl_spread_norm'] = (df_f['high'] - df_f['low']) / df_f['close']
        df_f['oc_spread_norm'] = (df_f['close'] - df_f['open']) / df_f['close']
        
        # Forward targets for initial base intelligence training (predict if close will be higher in 3 candles)
        df_f['target_up'] = (df_f['close'].shift(-3) > df_f['close']).astype(int)
        
        df_f.dropna(inplace=True)
        return df_f

    def train_model(self, df: pd.DataFrame):
        try:
            print(f"   [ML Robot] Collecting base intelligence & historical trades for {self.symbol}...")
            # 1. Base Intelligence from historical candles
            df_feat = self._add_features(df)
            
            # Predictors
            features = [
                'rsi', 'macd', 'macd_signal', 'bb_width', 'atr', 'vol_ratio',
                'log_return', 'return_volatility', 'price_z_score', 'hl_spread_norm', 'oc_spread_norm'
            ]
            
            X_base = df_feat[features].values[:-3] # Drop last 3 where target is unknown
            y_base = df_feat['target_up'].values[:-3]
            
            X_data = list(X_base)
            y_data = list(y_base)
            
            # 2. Continuous Learning from Database (Reinforcement)
            db = database.SessionLocal()
            try:
                trades = db.query(database.Trade).filter(
                    database.Trade.symbol == self.symbol,
                    database.Trade.status == "CLOSED",
                    database.Trade.features_json.isnot(None),
                    database.Trade.profile.has(database.Profile.strategy_name == self.name)
                ).all()
                
                closed_count = 0
                for t in trades:
                    try:
                        f = json.loads(t.features_json)
                        # Ensure features exist
                        if all(k in f for k in features):
                            is_win = 1 if (t.pnl and t.pnl > 0) else 0
                            
                            row = [f[k] for k in features]
                            X_data.append(row)
                            
                            # If it was a WIN, reinforce the side taken.
                            # Since target=1 means Up (BUY), and 0 means Down (SELL).
                            if t.side == "BUY":
                                y_data.append(1 if is_win else 0)
                            else: # SELL
                                y_data.append(0 if is_win else 1)
                            closed_count += 1
                    except:
                        pass
                if closed_count > 0:
                    print(f"   [ML Robot] Reinforced dynamically with {closed_count} past trades.")
            finally:
                db.close()
                
            if len(X_data) > 0:
                self.model.fit(X_data, y_data)
                self.is_trained = True
                print(f"   [ML Robot] Training complete on {len(X_data)} samples. (Accuracy Base: {self.model.score(X_data, y_data):.2%})")
        except Exception as e:
            print(f"   [ML Robot Error] Failed to train: {e}")

    def evaluate(self, df: pd.DataFrame) -> dict:
        if len(df) < 50:
            return {'signal': 'HOLD', 'reason': 'Not enough data for ML', 'price': 0}
            
        current_price = df['close'].iloc[-1]
        
        # Train or periodic retrain
        if not self.is_trained or self.evals_since_train >= self.update_interval:
            self.train_model(df)
            self.evals_since_train = 0
            
        self.evals_since_train += 1
        
        if not self.is_trained:
            return {'signal': 'HOLD', 'reason': 'Model not trained yet', 'price': current_price}
        
        df_feat = self._add_features(df)
        if len(df_feat) == 0:
            return {'signal': 'HOLD', 'reason': 'Calculated features missing', 'price': current_price}
            
        latest = df_feat.iloc[-1]
        
        feature_keys = [
            'rsi', 'macd', 'macd_signal', 'bb_width', 'atr', 'vol_ratio',
            'log_return', 'return_volatility', 'price_z_score', 'hl_spread_norm', 'oc_spread_norm'
        ]
        X_current = [latest[k] for k in feature_keys]
        
        # Predict Probability
        probs = self.model.predict_proba([X_current])[0]
        prob_down, prob_up = probs[0], probs[1]
        
        min_confidence = 0.55
        
        signal = 'HOLD'
        reason = f"Confidence Up: {prob_up:.1%}, Down: {prob_down:.1%} (< 55% req)"
        
        if prob_up > min_confidence and prob_up > prob_down:
            signal = 'BUY'
            reason = f"[ML Robot] UP prediction confidence {prob_up:.1%} > {min_confidence*100}%"
        elif prob_down > min_confidence and prob_down > prob_up:
            signal = 'SELL'
            reason = f"[ML Robot] DOWN prediction confidence {prob_down:.1%} > {min_confidence*100}%"
            
        # Dynamically set TP and SL based on local volatility (ATR)
        # Assuming ATR is available in latest
        atr_value = latest['atr']
        atr_pct = (atr_value / current_price) * 100
        
        custom_sl_pct = atr_pct * 1.5
        custom_tp_pct = atr_pct * 2.5
        
        # We ensure they are minimum sensible values (e.g., Min 0.5% SL, 1.0% TP)
        custom_sl_pct = max(0.5, round(custom_sl_pct, 2))
        custom_tp_pct = max(1.0, round(custom_tp_pct, 2))
        
        # Package snapshot so the engine can save it in features_json for reinforcement later
        snapshot = {k: float(latest[k]) for k in feature_keys}
        
        return {
            'signal': signal,
            'reason': reason,
            'price': current_price,
            'custom_sl': custom_sl_pct,
            'custom_tp': custom_tp_pct,
            'snapshot': snapshot
        }
