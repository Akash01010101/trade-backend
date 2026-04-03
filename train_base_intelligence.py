import asyncio
import pandas as pd
import numpy as np
import time
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from market_data import market_data
from strategies.machine_learning import MachineLearning

async def fetch_100k_data(symbol="BTC/USDT", timeframe="15m", target_samples=300000):
    print(f"[*] Starting paginated fetch for {target_samples} samples of {symbol}...")
    
    # 15m * 60 * 1000 = 900,000 ms per candle
    ms_per_candle = 15 * 60 * 1000
    
    # Start time safely maxes out roughly 100,000 candles ago from now
    now = int(time.time() * 1000)
    since = now - (target_samples * ms_per_candle)
    
    all_ohlcv = []
    
    while len(all_ohlcv) < target_samples:
        try:
            # fetch 1000 exactly
            chunk = await market_data.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            if not chunk:
                break
                
            all_ohlcv.extend(chunk)
            
            # Move the window purely forward
            since = chunk[-1][0] + 1
            
            print(f"  -> Fetched {len(all_ohlcv)} / {target_samples}")
            
            # Terminate securely if we reach present time boundary
            if chunk[-1][0] >= now - ms_per_candle:
                break 
                
            await asyncio.sleep(0.5) # Critical rate limit protection
            
        except Exception as e:
            print(f"[!] Network error fetching chunk: {e}")
            await asyncio.sleep(2)
            
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Standardize dataset completely
    df = df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    return df

async def main():
    try:
        df = await fetch_100k_data()
        
        print(f"[*] Total valid fetching complete. Aggregated {len(df)} candles.")
        print(f"[*] Engaging Technical Base Logic & Deep Features...")
        
        dummy = MachineLearning(symbol="BTC/USDT")
        df_feat = dummy._add_features(df)
        
        features = [
            'rsi', 'macd', 'macd_signal', 'bb_width', 'atr', 'vol_ratio',
            'log_return', 'return_volatility', 'price_z_score', 'hl_spread_norm', 'oc_spread_norm'
        ]
        
        X_base = df_feat[features].values[:-3]
        y_base = df_feat['target_up'].values[:-3]
        
        print(f"[*] Deep training RandomForest across {len(X_base)} valid sample rows...")
        
        # Instantiate a slightly heavier offline model since engine lag is no longer risky
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        model.fit(X_base, y_base)
        
        accuracy = model.score(X_base, y_base)
        print(f"[*] Base Brain successfully synchronized. Statistical Baseline Acc: {accuracy:.2%}")
        
        os.makedirs("intelligence/models", exist_ok=True)
        path = "intelligence/ml_base.pkl"
        joblib.dump(model, path)
        print(f"[*] Deep brain flawlessly dumped to '{path}'!")
        
    finally:
        await market_data.close()

if __name__ == "__main__":
    asyncio.run(main())
