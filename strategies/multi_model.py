"""
OMEGA V15 — Live Evaluation Strategy (Institutional Microstructure)
===================================================================
Consumes the V15 ensemble (Flow+Momentum+MeanRev+Regime) plus Meta-Model.
Features real L2 order book data, cross-asset context, and full diagnostic logging.
"""

import pandas as pd
import numpy as np
import joblib
import os
import time
import subprocess
import threading
import requests
import json

class MultiModel:
    def __init__(self, symbol):
        self.symbol = symbol
        self.name = "MultiModel"
        self.model_path = os.path.join(os.path.dirname(__file__), '..', 'intelligence', 'models', 'omega_multimodel.pkl')
        self.contract_path = os.path.join(os.path.dirname(__file__), '..', 'intelligence', 'models', 'feature_contract.json')

        self.omega = None          # Full V15 payload
        self.feature_contract = None
        self.load_models()
        self.evals_count = 0
        self.last_retrain = time.time()

        # RL position state tracking
        self._rl_position = 0
        self._rl_entry_price = 0.0
        self._rl_bars_held = 0

        # Cross-asset cache (refresh every 5 min)
        self._eth_price = None
        self._funding_rate = 0.0
        self._cross_asset_ts = 0

    def load_models(self):
        if os.path.exists(self.model_path):
            payload = joblib.load(self.model_path)
            if isinstance(payload, dict) and 'version' in payload and payload['version'] == 'V15':
                self.omega = payload
                print(f"[MultiModel] Omega V15 Brain loaded for {self.symbol} (Ensemble: Flow+Mom+MR+Regime)")
            elif isinstance(payload, list) and len(payload) == 2:
                # Legacy V13 fallback
                print(f"[MultiModel] WARNING: Found legacy V13 model. Please retrain with V15 pipeline.")
                self.omega = None
            else:
                self.omega = None
        else:
            print(f"[MultiModel] WARNING: Omega model not found at {self.model_path}")

        if os.path.exists(self.contract_path):
            with open(self.contract_path, 'r') as f:
                self.feature_contract = json.load(f)
                print(f"[MultiModel] Feature contract loaded: {len(self.feature_contract.get('all_features', []))} features")

    def retrain_background(self):
        def run_script():
            try:
                print(f"[MultiModel] Triggering async retraining...")
                script_path = os.path.join(os.path.dirname(__file__), '..', 'create-model.py')
                subprocess.run(["python", script_path], check=True)
                print(f"[MultiModel] Retraining complete! Reloading models...")
                self.load_models()
            except Exception as e:
                print(f"[MultiModel] Retraining error: {e}")

        thread = threading.Thread(target=run_script)
        thread.start()

    # ============================================
    # CROSS-ASSET DATA (ETH/BTC + Funding Rate)
    # ============================================
    def _refresh_cross_asset(self):
        """Fetch ETH price and BTC funding rate every 5 minutes."""
        if time.time() - self._cross_asset_ts < 300:
            return

        try:
            # ETH price
            resp = requests.get("https://api.binance.com/api/v3/ticker/price?symbol=ETHUSDT", timeout=3)
            self._eth_price = float(resp.json()['price'])
        except Exception:
            self._eth_price = None

        try:
            # BTC funding rate (futures)
            resp = requests.get("https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=1", timeout=3)
            data = resp.json()
            if data and len(data) > 0:
                self._funding_rate = float(data[0]['fundingRate'])
        except Exception:
            self._funding_rate = 0.0

        self._cross_asset_ts = time.time()

    # ============================================
    # LIVE L2 MICROSTRUCTURE (Real Order Book)
    # ============================================
    def _fetch_l2_features(self, price):
        """Compute real microstructure features from Binance L2 order book."""
        micro = {
            'microprice_dev': 0.0,
            'book_pressure_live': 0.0,
            'spread_bps_live': 3.0,
            'depth_imbalance_1_live': 0.0,
            'depth_imbalance_5_live': 0.0,
            'depth_imbalance_10_live': 0.0,
        }
        try:
            # Fetch 20 levels of order book
            symbol_clean = self.symbol.replace("/", "").replace("-", "")
            url = f"https://api.binance.com/api/v3/depth?symbol={symbol_clean}&limit=20"
            resp = requests.get(url, timeout=3).json()
            bids = np.array(resp.get('bids', []), dtype=float)
            asks = np.array(resp.get('asks', []), dtype=float)

            if len(bids) > 0 and len(asks) > 0:
                top_bid = bids[0][0]
                top_ask = asks[0][0]
                mid_price = (top_bid + top_ask) / 2

                bid_vol_1 = bids[0][1]
                ask_vol_1 = asks[0][1]
                bid_vol_5 = np.sum(bids[:min(5, len(bids)), 1])
                ask_vol_5 = np.sum(asks[:min(5, len(asks)), 1])
                bid_vol_10 = np.sum(bids[:min(10, len(bids)), 1])
                ask_vol_10 = np.sum(asks[:min(10, len(asks)), 1])

                # Microprice — volume-weighted fair value
                microprice = (top_bid * ask_vol_1 + top_ask * bid_vol_1) / (bid_vol_1 + ask_vol_1 + 1e-9)
                micro['microprice_dev'] = (microprice - mid_price) / (mid_price + 1e-9)

                # Book pressure — multi-level asymmetry
                micro['book_pressure_live'] = (bid_vol_5 - ask_vol_5) / (bid_vol_5 + ask_vol_5 + 1e-9)

                # Spread in basis points
                micro['spread_bps_live'] = (top_ask - top_bid) / mid_price * 10000

                # Depth imbalance at multiple levels
                micro['depth_imbalance_1_live'] = (bid_vol_1 - ask_vol_1) / (bid_vol_1 + ask_vol_1 + 1e-9)
                micro['depth_imbalance_5_live'] = (bid_vol_5 - ask_vol_5) / (bid_vol_5 + ask_vol_5 + 1e-9)
                micro['depth_imbalance_10_live'] = (bid_vol_10 - ask_vol_10) / (bid_vol_10 + ask_vol_10 + 1e-9)

        except Exception:
            pass

        return micro

    # ============================================
    # FEATURE ENGINEERING (Must match create-model.py)
    # ============================================
    def add_live_features(self, df):
        features_df = df.copy()
        c = features_df['close']
        h = features_df['high']
        l = features_df['low']
        o = features_df['open']
        v = features_df['volume']

        # Core
        features_df['log_return'] = np.log(c / c.shift(1))
        features_df['volatility'] = features_df['log_return'].rolling(20).std()

        # Multi-TF Momentum
        features_df['momentum'] = c / c.shift(10) - 1
        features_df['mom_1h'] = c / c.shift(4) - 1
        features_df['mom_4h'] = c / c.shift(16) - 1
        features_df['mtf_divergence'] = features_df['mom_1h'] - features_df['mom_4h']

        # Trend
        features_df['ema_50'] = c.ewm(span=50).mean()
        features_df['ema_200'] = c.ewm(span=200).mean()
        features_df['trend_strength'] = (c - features_df['ema_50']) / features_df['ema_50']

        # MACD
        ema_12 = c.ewm(span=12).mean()
        ema_26 = c.ewm(span=26).mean()
        macd_hist = (ema_12 - ema_26) - (ema_12 - ema_26).ewm(span=9).mean()
        features_df['macd_hist_slope'] = macd_hist.diff(3) / 3

        # Volume
        features_df['volume_ma'] = v.rolling(20).mean()
        features_df['vol_ratio'] = v / features_df['volume_ma']

        # ATR
        features_df['high_low'] = h - l
        features_df['high_close'] = np.abs(h - c.shift())
        features_df['low_close'] = np.abs(l - c.shift())
        features_df['tr'] = features_df[['high_low', 'high_close', 'low_close']].max(axis=1)
        features_df['atr'] = features_df['tr'].rolling(14).mean()
        features_df['atr_ratio'] = features_df['atr'] / features_df['atr'].rolling(100).mean()

        # Statistical
        features_df['z_score'] = (c - c.rolling(20).mean()) / c.rolling(20).std()
        features_df['skewness'] = features_df['log_return'].rolling(20).skew()

        # Bollinger %B
        bb_mid = c.rolling(20).mean()
        bb_std = c.rolling(20).std()
        features_df['bollinger_pctb'] = (c - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)

        # Fractional Differencing
        features_df['frac_diff_05'] = c - 0.5 * c.shift(1) - 0.25 * c.shift(2) - 0.125 * c.shift(3)
        features_df['frac_diff_z'] = (features_df['frac_diff_05'] - features_df['frac_diff_05'].rolling(20).mean()) / (features_df['frac_diff_05'].rolling(20).std() + 1e-9)

        # Garman-Klass Volatility
        features_df['gk_volatility'] = np.sqrt(
            0.5 * np.log(h / l)**2 - (2 * np.log(2) - 1) * np.log(c / o)**2
        ).rolling(14).mean()

        # Volatility Structure
        vol_short = features_df['log_return'].rolling(5).std()
        vol_long = features_df['log_return'].rolling(50).std()
        features_df['vol_term_structure'] = vol_short / (vol_long + 1e-9)
        features_df['vol_cluster'] = vol_short / (vol_long + 1e-9)

        # Microstructure from OHLCV (matching training proxies)
        if 'taker_buy_base_asset_volume' in features_df.columns:
            tbv = features_df['taker_buy_base_asset_volume'].astype(float)
        else:
            tbv = v * 0.5  # fallback

        features_df['taker_buy_ratio'] = tbv / (v + 1e-9)
        features_df['aggressor_flow_20'] = (features_df['taker_buy_ratio'] - 0.5).rolling(20).sum()
        features_df['flow_acceleration'] = features_df['aggressor_flow_20'].diff(5)
        features_df['microprice_dev'] = (features_df['taker_buy_ratio'] - 0.5) * features_df['atr'] * 0.1 / (c + 1e-9)
        features_df['spread_proxy_bps'] = (h - l) / c * 10000
        vol_accel = v.diff(1) / (v.shift(1) + 1e-9)
        features_df['book_pressure_proxy'] = features_df['taker_buy_ratio'] * vol_accel
        features_df['depth_imbalance_1'] = (features_df['taker_buy_ratio'] - 0.5) * 2
        features_df['depth_imbalance_5'] = features_df['depth_imbalance_1'].rolling(5).mean()

        # Time
        if 'timestamp' in features_df.columns:
            features_df['timestamp'] = pd.to_datetime(features_df['timestamp'])
            features_df['hour'] = features_df['timestamp'].dt.hour
            features_df['day'] = features_df['timestamp'].dt.dayofweek
        else:
            features_df['hour'] = 0
            features_df['day'] = 0

        # Cross-asset
        self._refresh_cross_asset()
        btc_price = c.iloc[-1]
        if self._eth_price and btc_price > 0:
            features_df['eth_btc_mom'] = 0.0  # Would need historical ETH data for momentum
            # For live: just set current ratio change
            features_df.loc[features_df.index[-1], 'eth_btc_mom'] = 0.0
        else:
            features_df['eth_btc_mom'] = 0.0

        features_df['funding_rate'] = self._funding_rate

        return features_df

    # ============================================
    # EVALUATE — Main Signal Generation
    # ============================================
    def evaluate(self, df):
        if self.omega is None:
            return {"signal": "HOLD", "reason": "Omega V15 Brain not loaded (retrain needed)", "price": df.iloc[-1]['close'] if not df.empty else 0.0}

        self.evals_count += 1
        self._rl_bars_held += 1

        # Retrain check (3 days)
        if time.time() - self.last_retrain > 259200:
            self.retrain_background()
            self.last_retrain = time.time()

        if len(df) < 200:
            return {"signal": "HOLD", "reason": "Warming up (need 200+ candles)", "price": df.iloc[-1]['close']}

        features_df = self.add_live_features(df)
        price = features_df['close'].iloc[-1]
        curr_atr = features_df['atr'].iloc[-1]
        ema_200 = features_df['ema_200'].iloc[-1]

        atr_pct = curr_atr / price if price > 0 else 0
        if atr_pct < 0.001:
            print(f"   [OMEGA DIAG] #{self.evals_count} | Price=${price:.2f} | ATR%={atr_pct:.5f} → BLOCKED: Low Vol")
            return {"signal": "HOLD", "reason": "Low Volatility Regime", "price": price}

        # RL exit check
        if self._rl_position != 0:
            rl_exit = self._check_rl_exit(features_df.iloc[-1:], price)
            if rl_exit is not None:
                return rl_exit

        # Get feature list from contract
        all_features = self.omega.get('features', [])
        if not all_features:
            print(f"   [OMEGA DIAG] No feature contract found!")
            return {"signal": "HOLD", "reason": "No feature contract", "price": price}

        # Build feature row
        last_row = features_df.iloc[-1:]
        X_live = last_row[all_features].fillna(0)

        # Fetch live L2 microstructure
        l2 = self._fetch_l2_features(price)

        # Run ensemble
        ensemble_models = self.omega['ensemble_models']
        meta_model = self.omega['meta_model']

        ens_probs = self._ensemble_predict(ensemble_models, X_live)
        meta_prob = self._meta_predict(meta_model, X_live, ens_probs)

        combined = ens_probs['combined']

        # Regime analysis
        atr_ratio = features_df['atr_ratio'].iloc[-1]
        trend_st = features_df['trend_strength'].iloc[-1]
        vol_cluster = features_df['vol_cluster'].iloc[-1] if 'vol_cluster' in features_df.columns else 1.0
        is_high_vol = atr_ratio > 1.5
        regime_label = "HIGH_VOL" if is_high_vol else ("LOW_VOL" if vol_cluster < 0.7 else "NORMAL")

        # Soft trend bias (not a hard gate!)
        ema_pos = "ABOVE" if price > ema_200 else "BELOW"
        trend_bias = 0.02 if price > ema_200 else -0.02

        # Direction determination
        long_prob = combined + trend_bias
        short_prob = (1 - combined) + (-trend_bias)

        # Kelly sizing from calibrated meta probability
        kelly_fraction = max(0.0, meta_prob - (1.0 - meta_prob))
        if is_high_vol:
            kelly_fraction *= 0.5
        allocation = min(0.25, kelly_fraction)

        # Confidence-scaled TP/SL
        if meta_prob > 0.75:
            tp_mult, sl_mult = 4.0, 2.0
        elif meta_prob > 0.60:
            tp_mult, sl_mult = 3.0, 2.5
        else:
            tp_mult, sl_mult = 2.0, 3.0

        if is_high_vol:
            tp_mult += 0.5
            sl_mult += 0.5

        # ========== DIAGNOSTIC LOGGING ==========
        print(f"   [OMEGA DIAG] #{self.evals_count} | Price=${price:.2f} | EMA200=${ema_200:.2f} ({ema_pos})")
        print(f"                 Ensemble: Flow={ens_probs['flow']:.1%} Mom={ens_probs['momentum']:.1%} MR={ens_probs['meanrev']:.1%} Reg={ens_probs['regime']:.1%} → Combined={combined:.1%}")
        print(f"                 Meta Approval={meta_prob:.1%} | Kelly={kelly_fraction:.3f} | Alloc={allocation:.1%}")
        print(f"                 L2: Microprice_dev={l2['microprice_dev']:+.6f} | BookPressure={l2['book_pressure_live']:+.3f} | Spread={l2['spread_bps_live']:.1f}bps")
        print(f"                 Regime={regime_label} | Trend={trend_st:+.5f} | VolCluster={vol_cluster:.2f} | Funding={self._funding_rate:.4%}")

        # Signal decision
        signal = "HOLD"
        reason = ""

        if long_prob > 0.55 and meta_prob > 0.50:
            signal = "BUY"
            reason = f"Omega V15 LONG [RL pending] (Ens={combined:.1%}, Meta={meta_prob:.1%}, Kelly={allocation:.1%})"
        elif short_prob > 0.55 and meta_prob > 0.50:
            signal = "SELL"
            reason = f"Omega V15 SHORT [RL pending] (Ens={combined:.1%}, Meta={meta_prob:.1%}, Kelly={allocation:.1%})"
        else:
            blockers = []
            if long_prob <= 0.55 and short_prob <= 0.55:
                blockers.append(f"Ensemble indecisive (L={long_prob:.1%}, S={short_prob:.1%}, need >55%)")
            if meta_prob <= 0.50:
                blockers.append(f"Meta rejected ({meta_prob:.1%} < 50%)")
            reason = " | ".join(blockers) if blockers else "No setup"
            print(f"                 → HOLD: {reason}")
            return {"signal": "HOLD", "reason": reason, "price": price}

        print(f"                 → SIGNAL: {signal} (passing to RL gate...)")

        payload = {
            "signal": signal,
            "reason": reason,
            "custom_tp": price + (tp_mult * curr_atr) if signal == "BUY" else price - (tp_mult * curr_atr),
            "custom_sl": price - (sl_mult * curr_atr) if signal == "BUY" else price + (sl_mult * curr_atr),
            "confidence": allocation,
            "price": price
        }
        return self.apply_rl_execution(payload, last_row)

    # ============================================
    # ENSEMBLE INFERENCE
    # ============================================
    def _ensemble_predict(self, models, X):
        """Run all 4 models, return per-model probabilities."""
        probs = {}

        try:
            model, feats = models['flow']
            available = [f for f in feats if f in X.columns]
            probs['flow'] = float(model.predict_proba(X[available])[:, 1][0]) if available else 0.5
        except Exception:
            probs['flow'] = 0.5

        try:
            model, feats = models['momentum']
            available = [f for f in feats if f in X.columns]
            probs['momentum'] = float(model.predict_proba(X[available])[:, 1][0]) if available else 0.5
        except Exception:
            probs['momentum'] = 0.5

        try:
            model, feats, scaler = models['meanrev']
            available = [f for f in feats if f in X.columns]
            if available:
                X_scaled = scaler.transform(X[available])
                probs['meanrev'] = float(model.predict_proba(X_scaled)[:, 1][0])
            else:
                probs['meanrev'] = 0.5
        except Exception:
            probs['meanrev'] = 0.5

        try:
            model, feats = models['regime']
            available = [f for f in feats if f in X.columns]
            probs['regime'] = float(model.predict_proba(X[available])[:, 1][0]) if available else 0.5
        except Exception:
            probs['regime'] = 0.5

        probs['combined'] = (probs['flow'] + probs['momentum'] + probs['meanrev'] + probs['regime']) / 4.0
        return probs

    def _meta_predict(self, meta_model, X, ens_probs):
        """Run meta-model with stacked ensemble predictions."""
        try:
            X_meta = X.copy()
            X_meta['ens_flow'] = ens_probs['flow']
            X_meta['ens_momentum'] = ens_probs['momentum']
            X_meta['ens_meanrev'] = ens_probs['meanrev']
            X_meta['ens_regime'] = ens_probs['regime']
            X_meta['ens_combined'] = ens_probs['combined']
            return float(meta_model.predict_proba(X_meta)[:, 1][0])
        except Exception as e:
            print(f"   [OMEGA] Meta-model error: {e}")
            return 0.5

    # ============================================
    # RL INTEGRATION
    # ============================================
    def _check_rl_exit(self, last_row, price):
        try:
            from execution_rl import get_rl_action
            rl_action = get_rl_action(
                last_row, {"price": price, "confidence": 0.0},
                position=self._rl_position,
                entry_price=self._rl_entry_price,
                bars_held=self._rl_bars_held
            )
            if rl_action == 3:
                side_name = "Long" if self._rl_position == 1 else "Short"
                self._rl_position = 0
                self._rl_entry_price = 0.0
                self._rl_bars_held = 0
                return {"signal": "CLOSE", "reason": f"RL Force-Close ({side_name}, {self._rl_bars_held} bars)", "price": price}
        except ImportError:
            pass
        return None

    def apply_rl_execution(self, payload, last_row):
        try:
            from execution_rl import get_rl_action
            rl_action = get_rl_action(
                last_row, payload,
                position=self._rl_position,
                entry_price=self._rl_entry_price,
                bars_held=self._rl_bars_held
            )

            if rl_action == 0:
                print(f"                 → RL VETOED this entry")
                return {"signal": "HOLD", "reason": "RL Execution Filtered this Entry.", "price": payload['price']}

            # RL approved
            if payload['signal'] == 'BUY':
                self._rl_position = 1
            elif payload['signal'] == 'SELL':
                self._rl_position = -1
            self._rl_entry_price = payload['price']
            self._rl_bars_held = 0

            payload['reason'] = payload['reason'].replace('[RL pending]', '[RL Approved]')
            print(f"                 → RL APPROVED")
        except ImportError:
            payload['reason'] = payload['reason'].replace('[RL pending]', '[No RL]')
        return payload
