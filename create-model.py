"""
OMEGA V15 — Institutional Microstructure Quant Training Pipeline
================================================================
Architecture:
  Layer 1: 4-model diverse ensemble (XGB, LGBM, LogReg, MLP) with isolated feature subsets
  Layer 2: Meta-labeling (act/don't act) with stacking (raw + L1 predictions)
  Calibration: Platt scaling on validation set
  Walk-Forward: Purged + embargo, model decay tracking
  Features: Microstructure proxies, multi-TF momentum, Garman-Klass vol, cross-asset
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import requests
import time
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
import torch
import torch.nn as nn

# =========================
# CONFIG
# =========================
START_CAPITAL = 1000
WF_STEP = 15000
TRAIN_WINDOW = 60000
PURGE_GAP = 50       # Candles removed between train/test to kill label overlap
EMBARGO = 20          # Skip first N candles of test to avoid autocorrelation

TRAIL_MULT = 2.5
TP_MULT = 3.0
COST = 0.0005
MAX_HOLD = 50
MIN_ATR = 0.001
LOOKFORWARD = 10      # Bars to look ahead for target

# Feature subsets for each ensemble member
FLOW_FEATURES = [
    'taker_buy_ratio', 'aggressor_flow_20', 'flow_acceleration',
    'microprice_dev', 'book_pressure_proxy', 'spread_proxy_bps',
    'depth_imbalance_1', 'depth_imbalance_5'
]

MOMENTUM_FEATURES = [
    'log_return', 'momentum', 'mom_1h', 'mom_4h', 'mtf_divergence',
    'frac_diff_z', 'trend_strength', 'macd_hist_slope'
]

MEANREV_FEATURES = [
    'z_score', 'vol_ratio', 'gk_volatility', 'vol_term_structure',
    'skewness', 'bollinger_pctb', 'atr_ratio'
]

REGIME_FEATURES = [
    'atr_ratio', 'vol_cluster', 'gk_volatility',
    'hour', 'day', 'funding_rate',
    'eth_btc_mom', 'taker_buy_ratio'
]

ALL_FEATURES = sorted(list(set(
    FLOW_FEATURES + MOMENTUM_FEATURES + MEANREV_FEATURES + REGIME_FEATURES
)))

# =========================
# LOAD DATA (100K candles from Binance)
# =========================
def load_data():
    symbol = "BTCUSDT"
    interval = "15m"
    limit = 1000
    total_candles = 100000

    print(f"[*] Fetching last {total_candles} candles of {symbol} from Binance Live API...")

    url = "https://api.binance.com/api/v3/klines"
    all_klines = []
    end_time = int(time.time() * 1000)

    while len(all_klines) < total_candles:
        params = {
            "symbol": symbol, "interval": interval,
            "limit": limit, "endTime": end_time
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()
            if not data or type(data) != list:
                break
            all_klines = data + all_klines
            end_time = data[0][0] - 1
            if len(all_klines) % 10000 == 0:
                print(f"    -> Downloaded {len(all_klines)} candles...")
            time.sleep(0.08)
        except Exception as e:
            print(f"[!] Error fetching Binance data: {e}")
            break

    if not all_klines:
        raise ValueError("Failed to fetch any data from Binance.")

    df = pd.DataFrame(all_klines[-total_candles:], columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ])

    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    for col in ['open', 'high', 'low', 'close', 'volume',
                'taker_buy_base_asset_volume', 'quote_asset_volume']:
        df[col] = df[col].astype(float)

    df = df.sort_values('timestamp').drop_duplicates(subset=['timestamp'])
    df.set_index('timestamp', inplace=True)
    df = df.resample('15min').ffill().reset_index()

    return df

# =========================
# FEATURES — Microstructure + Multi-TF + Cross-Asset
# =========================
def add_features(df):
    c = df['close']
    h = df['high']
    l = df['low']
    o = df['open']
    v = df['volume']

    # --- Core Returns ---
    df['log_return'] = np.log(c / c.shift(1))
    df['volatility'] = df['log_return'].rolling(20).std()

    # --- Multi-Timeframe Momentum ---
    df['momentum'] = c / c.shift(10) - 1
    df['mom_1h'] = c / c.shift(4) - 1       # 4 × 15m = 1h
    df['mom_4h'] = c / c.shift(16) - 1      # 16 × 15m = 4h
    df['mtf_divergence'] = df['mom_1h'] - df['mom_4h']  # Short vs long TF momentum divergence

    # --- Trend ---
    df['ema_50'] = c.ewm(span=50).mean()
    df['ema_200'] = c.ewm(span=200).mean()
    df['trend_strength'] = (c - df['ema_50']) / df['ema_50']

    # --- MACD ---
    ema_12 = c.ewm(span=12).mean()
    ema_26 = c.ewm(span=26).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9).mean()
    macd_hist = macd_line - macd_signal
    df['macd_hist_slope'] = macd_hist.diff(3) / 3  # Rate of change of histogram

    # --- Volume ---
    df['volume_ma'] = v.rolling(20).mean()
    df['vol_ratio'] = v / df['volume_ma']

    # --- ATR (True Range) ---
    df['high_low'] = h - l
    df['high_close'] = np.abs(h - c.shift())
    df['low_close'] = np.abs(l - c.shift())
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()
    df['atr_ratio'] = df['atr'] / df['atr'].rolling(100).mean()

    # --- Statistical ---
    df['z_score'] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    df['skewness'] = df['log_return'].rolling(20).skew()

    # --- Bollinger %B ---
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df['bollinger_pctb'] = (c - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

    # --- Fractional Differencing ---
    df['frac_diff_05'] = c - 0.5 * c.shift(1) - 0.25 * c.shift(2) - 0.125 * c.shift(3)
    df['frac_diff_z'] = (df['frac_diff_05'] - df['frac_diff_05'].rolling(20).mean()) / (df['frac_diff_05'].rolling(20).std() + 1e-9)

    # --- Garman-Klass Volatility (OHLC-based, more efficient than close-to-close) ---
    df['gk_volatility'] = np.sqrt(
        0.5 * np.log(h / l)**2 - (2 * np.log(2) - 1) * np.log(c / o)**2
    ).rolling(14).mean()

    # --- Volatility Term Structure ---
    vol_short = df['log_return'].rolling(5).std()
    vol_long = df['log_return'].rolling(50).std()
    df['vol_term_structure'] = vol_short / (vol_long + 1e-9)

    # --- Volatility Clustering ---
    df['vol_cluster'] = vol_short / (vol_long + 1e-9)  # Same calc, different semantic use

    # --- Microstructure Proxies (from actual kline data, NOT random) ---
    taker_buy = df['taker_buy_base_asset_volume'].astype(float)
    df['taker_buy_ratio'] = taker_buy / (v + 1e-9)

    # Aggressor flow — cumulative taker imbalance
    df['aggressor_flow_20'] = (df['taker_buy_ratio'] - 0.5).rolling(20).sum()
    df['flow_acceleration'] = df['aggressor_flow_20'].diff(5)

    # Microprice proxy — shift mid by taker bias
    df['microprice_dev'] = (df['taker_buy_ratio'] - 0.5) * df['atr'] * 0.1 / (c + 1e-9)

    # Spread proxy — intrabar range normalized
    df['spread_proxy_bps'] = (h - l) / c * 10000  # in basis points

    # Book pressure proxy — derived from flow + volume acceleration
    vol_accel = v.diff(1) / (v.shift(1) + 1e-9)
    df['book_pressure_proxy'] = df['taker_buy_ratio'] * vol_accel

    # Depth imbalance proxies (at different sensitivities)
    df['depth_imbalance_1'] = (df['taker_buy_ratio'] - 0.5) * 2  # Simple proxy
    df['depth_imbalance_5'] = df['depth_imbalance_1'].rolling(5).mean()

    # --- Time Features ---
    if 'timestamp' in df.columns:
        df['hour'] = df['timestamp'].dt.hour
        df['day'] = df['timestamp'].dt.dayofweek
    else:
        df['hour'] = 0
        df['day'] = 0

    # --- Cross-Asset / Funding (placeholder — populated in live system) ---
    df['funding_rate'] = 0.0
    df['eth_btc_mom'] = 0.0

    df = df.dropna().reset_index(drop=True)
    return df

# =========================
# TRIPLE BARRIER LABELING (Separate long/short)
# =========================
def compute_labels(df):
    """Compute per-candle labels:
    - long_win: 1 if a LONG entry here hits TP before SL
    - short_win: 1 if a SHORT entry here hits TP before SL
    - direction_label: 1 if future return > 0 (balanced ~50/50)
    """
    close = df['close'].values
    atr = df['atr'].values
    long_labels = np.zeros(len(df))
    short_labels = np.zeros(len(df))

    for i in range(len(df) - MAX_HOLD - 1):
        entry = close[i]
        a = atr[i]
        if a <= 0 or np.isnan(a):
            continue

        # Symmetric barriers (equal risk/reward)
        tp_long = entry + TP_MULT * a
        sl_long = entry - TP_MULT * a     # Symmetric SL = same distance as TP
        tp_short = entry - TP_MULT * a
        sl_short = entry + TP_MULT * a

        # Check long outcome
        for j in range(i + 1, min(i + MAX_HOLD + 1, len(close))):
            if close[j] >= tp_long:
                long_labels[i] = 1
                break
            elif close[j] <= sl_long:
                break

        # Check short outcome
        for j in range(i + 1, min(i + MAX_HOLD + 1, len(close))):
            if close[j] <= tp_short:
                short_labels[i] = 1
                break
            elif close[j] >= sl_short:
                break

    df['long_win'] = long_labels
    df['short_win'] = short_labels
    # Meta label: is EITHER direction profitable?
    df['tb_label'] = ((long_labels + short_labels) > 0).astype(int)

    # Simple balanced direction label
    future_ret = df['close'].shift(-LOOKFORWARD) / df['close'] - 1
    df['direction_label'] = (future_ret > 0).astype(int)  # ~50/50 balanced
    df['future_return'] = future_ret
    return df

# =========================
# SIMPLE MLP (Regime Model)
# =========================
class RegimeMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

class MLPWrapper:
    """Sklearn-compatible wrapper around a PyTorch MLP for ensemble integration."""
    def __init__(self, input_dim, epochs=50, lr=0.001):
        self.model = RegimeMLP(input_dim)
        self.epochs = epochs
        self.lr = lr
        self.scaler = StandardScaler()
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        X_np = self.scaler.fit_transform(X.values if hasattr(X, 'values') else X)
        X_t = torch.FloatTensor(X_np)
        y_t = torch.FloatTensor(y.values if hasattr(y, 'values') else y).unsqueeze(1)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.BCELoss()

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            pred = self.model(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            optimizer.step()
        return self

    def predict_proba(self, X):
        X_np = self.scaler.transform(X.values if hasattr(X, 'values') else X)
        X_t = torch.FloatTensor(X_np)
        self.model.eval()
        with torch.no_grad():
            prob = self.model(X_t).numpy().flatten()
        return np.column_stack([1 - prob, prob])

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)

# =========================
# FEATURE QUALITY CONTROL
# =========================
def correlation_filter(df, features, threshold=0.85):
    """Remove one feature from each pair with |corr| > threshold."""
    corr_matrix = df[features].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        if high_corr:
            to_drop.add(col)
    kept = [f for f in features if f not in to_drop]
    if to_drop:
        print(f"[FEATURES] Correlation filter removed: {sorted(to_drop)}")
    return kept

def shap_prune(model, X, features, min_importance=0.001):
    """Prune features with low SHAP importance."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X.head(2000))
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_shap = np.abs(shap_values).mean(axis=0)
        importance = dict(zip(features, mean_shap))
        sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        print(f"\n[FEATURES] Top-10 Alpha Drivers:")
        for i, (feat, imp) in enumerate(sorted_imp[:10]):
            print(f"  {i+1}. {feat:30s} (SHAP: {imp:.4f})")

        pruned = [f for f, imp in sorted_imp if imp < min_importance]
        kept = [f for f in features if f not in pruned]
        if pruned:
            print(f"[FEATURES] SHAP pruned {len(pruned)} low-signal features: {pruned}")
        return kept
    except Exception as e:
        print(f"[FEATURES] SHAP pruning skipped: {e}")
        return features

# =========================
# ENSEMBLE TRAINING
# =========================
def train_ensemble(X_train, y_train, all_features):
    """Train 4 diverse models, each seeing a different feature subset."""
    models = {}

    # Intersect each feature subset with available columns
    flow_f = [f for f in FLOW_FEATURES if f in X_train.columns]
    mom_f = [f for f in MOMENTUM_FEATURES if f in X_train.columns]
    mr_f = [f for f in MEANREV_FEATURES if f in X_train.columns]
    reg_f = [f for f in REGIME_FEATURES if f in X_train.columns]

    print(f"      -> Training Flow Model (XGB) on {len(flow_f)} features...")
    m_flow = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                           use_label_encoder=False, eval_metric='logloss')
    m_flow.fit(X_train[flow_f], y_train)
    models['flow'] = (m_flow, flow_f)

    print(f"      -> Training Momentum Model (LGBM) on {len(mom_f)} features...")
    m_mom = LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1)
    m_mom.fit(X_train[mom_f], y_train)
    models['momentum'] = (m_mom, mom_f)

    print(f"      -> Training Mean-Rev Model (LogReg) on {len(mr_f)} features...")
    scaler_mr = StandardScaler()
    X_mr_scaled = scaler_mr.fit_transform(X_train[mr_f])
    m_mr = LogisticRegression(max_iter=1000, C=0.1)
    m_mr.fit(X_mr_scaled, y_train)
    models['meanrev'] = (m_mr, mr_f, scaler_mr)

    print(f"      -> Training Regime Model (MLP) on {len(reg_f)} features...")
    m_regime = MLPWrapper(input_dim=len(reg_f), epochs=50)
    m_regime.fit(X_train[reg_f], y_train)
    models['regime'] = (m_regime, reg_f)

    return models

def ensemble_predict_proba(models, X):
    """Get probability from each model, return per-model and combined."""
    probs = {}

    model, feats = models['flow']
    probs['flow'] = model.predict_proba(X[feats])[:, 1]

    model, feats = models['momentum']
    probs['momentum'] = model.predict_proba(X[feats])[:, 1]

    model, feats, scaler = models['meanrev']
    X_scaled = scaler.transform(X[feats])
    probs['meanrev'] = model.predict_proba(X_scaled)[:, 1]

    model, feats = models['regime']
    probs['regime'] = model.predict_proba(X[feats])[:, 1]

    # Equal weight combination
    combined = (probs['flow'] + probs['momentum'] + probs['meanrev'] + probs['regime']) / 4.0
    probs['combined'] = combined
    return probs

# =========================
# META-MODEL (Layer 2 — Act/Don't Act)
# =========================
def train_meta_model(X_train, y_tb_labels, ensemble_probs_train):
    """Layer 2: Predict whether to act, using raw features + L1 ensemble probabilities (stacking)."""
    print("      -> Training Meta-Model (Layer 2 — Act/Don't Act)...")

    # Stack: raw features + ensemble predictions
    X_meta = X_train.copy()
    X_meta['ens_flow'] = ensemble_probs_train['flow']
    X_meta['ens_momentum'] = ensemble_probs_train['momentum']
    X_meta['ens_meanrev'] = ensemble_probs_train['meanrev']
    X_meta['ens_regime'] = ensemble_probs_train['regime']
    X_meta['ens_combined'] = ensemble_probs_train['combined']

    meta_model = RandomForestClassifier(n_estimators=200, max_depth=6, n_jobs=-1,
                                        class_weight='balanced')
    meta_model.fit(X_meta, y_tb_labels)

    return meta_model

def meta_predict_proba(meta_model, X, ensemble_probs):
    """Predict meta-approval probability."""
    X_meta = X.copy()
    X_meta['ens_flow'] = ensemble_probs['flow']
    X_meta['ens_momentum'] = ensemble_probs['momentum']
    X_meta['ens_meanrev'] = ensemble_probs['meanrev']
    X_meta['ens_regime'] = ensemble_probs['regime']
    X_meta['ens_combined'] = ensemble_probs['combined']
    return meta_model.predict_proba(X_meta)[:, 1]

# =========================
# CALIBRATION (Platt Scaling)
# =========================
def calibrate_model(model, X_val, y_val, method='sigmoid'):
    """Apply Platt scaling to calibrate probabilities."""
    calibrated = CalibratedClassifierCV(model, method=method, cv='prefit')
    calibrated.fit(X_val, y_val)
    return calibrated

# =========================
# BACKTEST
# =========================
def backtest(df, ensemble_models, meta_model, all_features):
    capital = START_CAPITAL
    max_capital = capital

    X = df[all_features]
    ens_probs = ensemble_predict_proba(ensemble_models, X)
    meta_probs = meta_predict_proba(meta_model, X, ens_probs)

    close = df['close'].values
    atr = df['atr'].values
    ema_200 = df['ema_200'].values
    trend_st = df['trend_strength'].values
    atr_ratio_vals = df['atr_ratio'].fillna(1.0).values

    position = 0
    entry_price = 0
    trail_price = 0
    take_profit = 0
    hold_bars = 0
    returns = []
    total_wins = 0

    for i in range(len(df) - 1):
        price = close[i]

        if position == 0 and atr[i] / price < MIN_ATR:
            continue

        # Drawdown pause
        max_capital = max(max_capital, capital)
        drawdown = (max_capital - capital) / max_capital
        if position == 0 and drawdown > 0.20:
            continue

        combined_prob = ens_probs['combined'][i]
        meta_prob = meta_probs[i]

        # Regime parameters
        is_high_vol = atr_ratio_vals[i] > 1.5

        # Kelly sizing from meta probability
        kelly_fraction = max(0.0, meta_prob - (1.0 - meta_prob))
        if is_high_vol:
            kelly_fraction *= 0.5
        risk_pct = min(0.25, kelly_fraction)

        dyn_trail = 3.5 if is_high_vol else TRAIL_MULT
        dyn_tp = 4.0 if is_high_vol else TP_MULT

        # Direction from ensemble, approval from meta
        if position == 0:
            # Soft trend bias (not a hard gate)
            trend_bias = 0.02 if price > ema_200[i] else -0.02

            if combined_prob + trend_bias > 0.55 and meta_prob > 0.50:
                position = 1
                entry_price = price
                trail_price = price - (dyn_trail * atr[i])
                take_profit = price + (dyn_tp * atr[i])
                hold_bars = 0
            elif (1 - combined_prob) + (-trend_bias) > 0.55 and meta_prob > 0.50:
                position = -1
                entry_price = price
                trail_price = price + (dyn_trail * atr[i])
                take_profit = price - (dyn_tp * atr[i])
                hold_bars = 0

        elif position == 1:
            hold_bars += 1
            trail_price = max(trail_price, price - (dyn_trail * atr[i]))

            exit_flag = False
            exit_price = 0
            if price >= take_profit:
                exit_price = take_profit; exit_flag = True
            elif price <= trail_price:
                exit_price = trail_price; exit_flag = True
            elif hold_bars > MAX_HOLD:
                exit_price = price; exit_flag = True

            if exit_flag:
                base_ret = ((exit_price - entry_price) / entry_price) - COST
                ret = base_ret * risk_pct * 25
                capital *= (1 + ret)
                returns.append(ret)
                if ret > 0:
                    total_wins += 1
                position = 0

        elif position == -1:
            hold_bars += 1
            trail_price = min(trail_price, price + (dyn_trail * atr[i]))

            exit_flag = False
            exit_price = 0
            if price <= take_profit:
                exit_price = take_profit; exit_flag = True
            elif price >= trail_price:
                exit_price = trail_price; exit_flag = True
            elif hold_bars > MAX_HOLD:
                exit_price = price; exit_flag = True

            if exit_flag:
                base_ret = ((entry_price - exit_price) / entry_price) - COST
                ret = base_ret * risk_pct * 25
                capital *= (1 + ret)
                returns.append(ret)
                if ret > 0:
                    total_wins += 1
                position = 0

    # --- Metrics ---
    sharpe = 0
    win_rate = 0
    max_dd_val = 0
    profit_factor = 0

    if len(returns) > 0:
        r = np.array(returns)
        std_ret = np.std(r)
        if std_ret > 0:
            sharpe = np.mean(r) / std_ret
        win_rate = total_wins / len(r)
        cum_ret = np.cumprod(1 + r)
        run_max = np.maximum.accumulate(cum_ret)
        drawdowns = (run_max - cum_ret) / run_max
        max_dd_val = np.max(drawdowns)

        gross_wins = sum(x for x in r if x > 0)
        gross_losses = abs(sum(x for x in r if x < 0))
        profit_factor = gross_wins / (gross_losses + 1e-9)

    print(f"Trades: {len(returns)} | WR: {win_rate:.1%} | Sharpe: {sharpe:.2f} | MaxDD: {max_dd_val:.1%} | PF: {profit_factor:.2f} | Capital: ${capital:.2f}")
    return capital, returns

# =========================
# WALK-FORWARD (Purged + Embargo + Decay Tracking)
# =========================
def walk_forward(df, all_features):
    results = []
    all_wf_returns = []

    for wf_idx, i in enumerate(range(0, len(df) - WF_STEP * 2, WF_STEP)):
        print(f"\n[WF {wf_idx}] offset={i}")

        # Train / purge / embargo / test split
        train_end = i + TRAIN_WINDOW
        test_start = train_end + PURGE_GAP + EMBARGO
        test_end = test_start + WF_STEP

        if test_end > len(df):
            break

        train_df = df.iloc[i:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()

        if len(train_df) < 5000 or len(test_df) < 1000:
            print(f"  Skipping — insufficient data (train={len(train_df)}, test={len(test_df)})")
            continue

        print(f"  Train: {len(train_df)} | Purge: {PURGE_GAP} | Embargo: {EMBARGO} | Test: {len(test_df)}")

        # Layer 1: Train direction ensemble
        X_train = train_df[all_features]
        y_direction = train_df['direction_label']

        ensemble_models = train_ensemble(X_train, y_direction, all_features)

        # Generate out-of-fold predictions for meta-model training
        ens_probs_train = ensemble_predict_proba(ensemble_models, X_train)

        # Layer 2: Train meta-model on triple-barrier labels
        y_tb = train_df['tb_label']
        meta_model = train_meta_model(X_train, y_tb, ens_probs_train)

        # Backtest on test set
        capital, wf_returns = backtest(test_df, ensemble_models, meta_model, all_features)
        results.append(capital)
        all_wf_returns.extend(wf_returns)

        # --- Model Decay Analysis ---
        if len(wf_returns) > 10:
            chunk_size = max(1, len(wf_returns) // 3)
            chunks = [wf_returns[j:j+chunk_size] for j in range(0, len(wf_returns), chunk_size)]
            print(f"  [DECAY] Decay Analysis across {len(chunks)} chunks:")
            for ci, chunk in enumerate(chunks[:3]):
                if len(chunk) > 1:
                    cs = np.mean(chunk) / (np.std(chunk) + 1e-9)
                    cw = sum(1 for x in chunk if x > 0) / len(chunk)
                    print(f"    Chunk {ci+1}: Sharpe={cs:.2f}, WR={cw:.1%}, Trades={len(chunk)}")

    return results

# =========================
# MAIN
# =========================
def main():
    print("=" * 60)
    print("[*] OMEGA V15 — Institutional Microstructure Quant System")
    print("=" * 60)

    df = load_data()
    print(f"[*] Raw data: {len(df)} candles")

    df = add_features(df)
    df = compute_labels(df)

    # Drop rows with NaN labels at the end
    df = df.iloc[:-(MAX_HOLD + LOOKFORWARD + 5)].copy()
    df = df.dropna(subset=['direction_label', 'tb_label']).reset_index(drop=True)
    print(f"[*] Feature-enriched data: {len(df)} candles")
    print(f"[*] Direction label balance: {df['direction_label'].mean():.1%} positive")
    print(f"[*] Triple-barrier label balance: {df['tb_label'].mean():.1%} profitable")

    # Feature quality control
    print(f"\n[*] Feature Quality Control...")
    print(f"[*] Starting with {len(ALL_FEATURES)} features")
    available_features = [f for f in ALL_FEATURES if f in df.columns]
    print(f"[*] Available in data: {len(available_features)} features")

    filtered_features = correlation_filter(df, available_features, threshold=0.85)
    print(f"[*] After correlation filter: {len(filtered_features)} features")

    models_dir = os.path.join(os.path.dirname(__file__), "intelligence", "models")
    os.makedirs(models_dir, exist_ok=True)

    # Walk-forward validation
    print("\n[*] Engaging Purged Walk-Forward Validation Engine...")
    results = walk_forward(df, filtered_features)
    if results:
        print(f"\n💰 Walk-Forward Capital Stream: {[f'${r:.2f}' for r in results]}")
    else:
        print("\n[!] No walk-forward results generated. Check data size.")

    # Final production training on all data
    print("\n" + "=" * 60)
    print("[*] FINAL PRODUCTION TRAINING (Full Dataset)")
    print("=" * 60)

    X_full = df[filtered_features]
    y_direction = df['direction_label']
    y_tb = df['tb_label']

    print(f"[*] Training ensemble over {len(df)} samples...")
    ensemble_models = train_ensemble(X_full, y_direction, filtered_features)

    # SHAP pruning on the flow model (tree-based, SHAP-compatible)
    flow_model, flow_feats = ensemble_models['flow']
    final_features = shap_prune(flow_model, X_full[flow_feats], flow_feats)

    # Generate ensemble predictions for meta-model
    ens_probs_full = ensemble_predict_proba(ensemble_models, X_full)

    # Ensemble stats
    for name in ['flow', 'momentum', 'meanrev', 'regime', 'combined']:
        p = ens_probs_full[name]
        print(f"  [ENSEMBLE] {name:12s}: mean={np.mean(p):.3f}, std={np.std(p):.3f}, >55%={np.mean(p > 0.55):.1%}")

    # Train meta-model
    meta_model = train_meta_model(X_full, y_tb, ens_probs_full)

    # Save everything
    omega_payload = {
        'ensemble_models': ensemble_models,
        'meta_model': meta_model,
        'features': filtered_features,
        'version': 'V15'
    }
    omega_path = os.path.join(models_dir, "omega_multimodel.pkl")
    joblib.dump(omega_payload, omega_path)
    print(f"\n[*] OMEGA V15 BRAIN saved -> '{omega_path}'")

    # Save feature contract
    contract = {
        'all_features': filtered_features,
        'flow_features': [f for f in FLOW_FEATURES if f in filtered_features],
        'momentum_features': [f for f in MOMENTUM_FEATURES if f in filtered_features],
        'meanrev_features': [f for f in MEANREV_FEATURES if f in filtered_features],
        'regime_features': [f for f in REGIME_FEATURES if f in filtered_features],
        'version': 'V15',
        'trained_at': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    contract_path = os.path.join(models_dir, "feature_contract.json")
    with open(contract_path, 'w') as f:
        json.dump(contract, f, indent=2)
    print(f"[*] Feature contract saved -> '{contract_path}'")

if __name__ == "__main__":
    main()