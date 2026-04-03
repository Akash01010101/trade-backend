import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# =====================
# CONFIG (STRICT MODE)
# =====================
INITIAL_CAPITAL = 1000
FEE = 0.0005

MIN_PRED = 0.012
MIN_SCORE = 1.5
TREND_THRESHOLD = 0.000

# =====================
# LOAD DATA
# =====================
def load_data():
    df = pd.read_csv("data/BTCUSDT_15m.csv")  # make sure file exists
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values("timestamp")
    return df

# =====================ss
# FEATURES
# =====================
def add_features(df):
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['momentum'] = df['close'] / df['close'].shift(5) - 1
    df['volatility'] = df['log_return'].rolling(20).std()

    # ATR
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift())
    df['low_close'] = abs(df['low'] - df['close'].shift())
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()

    # Trend
    ema = df['close'].ewm(span=50).mean()
    df['trend_strength'] = abs(df['close'] - ema) / ema

    # Volume
    df['vol_ratio'] = df['volume'] / df['volume'].rolling(20).mean()

    # Time
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.dayofweek

    # =====================
    # MULTI-TIMEFRAME
    # =====================
    df_1h = df.set_index('timestamp').resample('1h').agg({
        'close': 'last'
    }).dropna()

    df_1h['htf_return'] = df_1h['close'].pct_change()
    df_1h = df_1h[['htf_return']]

    df = df.merge(df_1h, left_on='timestamp', right_index=True, how='left')
    df['htf_return'] = df['htf_return'].fillna(0)

    # Funding rate (optional)
    if 'funding_rate' not in df.columns:
        df['funding_rate'] = 0

    return df

# =====================
# TARGETS
# =====================
def add_targets(df):
    df['future_return'] = df['close'].shift(-10) / df['close'] - 1

    # ATR normalized target
    df['target'] = df['future_return'] / (df['atr'] / df['close'])

    # STRONG meta-labeling (only big moves)
    df['meta_target'] = (
        abs(df['future_return']) > 1.5 * (df['atr'] / df['close'])
    ).astype(int)

    return df.dropna()

# =====================
# FEATURES LIST
# =====================
FEATURES = [
    'log_return',
    'momentum',
    'volatility',
    'atr',
    'trend_strength',
    'vol_ratio',
    'hour',
    'htf_return',
    'funding_rate'
]

# =====================
# TRAIN MODELS
# =====================
def train_models(X, y, meta_y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    xgb = XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05
    )

    rf = RandomForestRegressor(
        n_estimators=120,
        max_depth=6
    )

    xgb.fit(X_scaled, y)
    rf.fit(X_scaled, y)

    meta = RandomForestClassifier(
        n_estimators=120,
        max_depth=5
    )

    meta.fit(X_scaled, meta_y)

    return scaler, xgb, rf, meta

# =====================
# SCORING FUNCTION
# =====================
def compute_score(row, pred):
    return (
        2.0 * pred +
        1.5 * row['trend_strength'] +
        1.2 * (row['vol_ratio'] - 1) +
        1.0 * row['momentum'] +
        0.5 * row['funding_rate']
    )

# =====================
# BACKTEST
# =====================
def backtest(df, scaler, xgb, rf, meta):
    capital = INITIAL_CAPITAL
    returns = []
    trades = 0

    X = scaler.transform(df[FEATURES])

    for i in range(len(df) - 1):
        row = df.iloc[i]
        x = X[i].reshape(1, -1)

        pred = (xgb.predict(x)[0] + rf.predict(x)[0]) / 2
        trade_ok = meta.predict(x)[0]

        if trade_ok == 0:
            continue

        # =====================
        # STRICT FILTERS
        # =====================
        if abs(pred) < MIN_PRED:
            continue

        if row['trend_strength'] < TREND_THRESHOLD:
            continue

        if row['vol_ratio'] < 1.2:
            continue

        # HTF alignment
        if pred > 0 and row['htf_return'] < 0:
            continue
        if pred < 0 and row['htf_return'] > 0:
            continue

        score = compute_score(row, pred)

        if abs(score) < MIN_SCORE:
            continue

        direction = 1 if pred > 0 else -1

        if direction == 1 and score < 2.8:
            continue
        if direction == -1 and score > -2.8:
            continue

        # =====================
        # POSITION SIZING
        # =====================
        risk = min(0.03, abs(pred))
        position_size = capital * risk

        future_ret = df.iloc[i+1]['future_return']

        pnl = position_size * direction * future_ret
        pnl -= position_size * FEE

        capital += pnl
        returns.append(pnl / capital)
        trades += 1

    # =====================
    # METRICS
    # =====================
    if len(returns) > 0:
        sharpe = np.mean(returns) / (np.std(returns) + 1e-9)
    else:
        sharpe = 0

    print(f"Trades: {trades}")
    print(f"Sharpe: {sharpe:.2f}")
    print(f"Capital: {capital:.2f}")

    return capital

# =====================
# WALK FORWARD
# =====================
def walk_forward(df):
    results = []

    for start in range(0, len(df) - 40000, 20000):
        print(f"\n[WF] {start}")

        train = df.iloc[start:start+20000]
        test = df.iloc[start+20000:start+40000]

        X_train = train[FEATURES]
        y_train = train['target']
        meta_y = train['meta_target']

        scaler, xgb, rf, meta = train_models(X_train, y_train, meta_y)

        capital = backtest(test, scaler, xgb, rf, meta)
        results.append(capital)

    return results

# =====================
# MAIN
# =====================
def main():
    print("[*] Running V9.1 system...")

    df = load_data()
    df = add_features(df)
    df = add_targets(df)

    results = walk_forward(df)

    print("\n💰 Results:", results)

    # Save final model
    scaler, xgb, rf, meta = train_models(
        df[FEATURES],
        df['target'],
        df['meta_target']
    )

    joblib.dump(
        (scaler, xgb, rf, meta),
        "intelligence/pro_trading_model_v9_1.pkl"
    )

    print("Saved → intelligence/pro_trading_model_v9_1.pkl")


if __name__ == "__main__":
    main()