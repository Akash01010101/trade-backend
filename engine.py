import asyncio
import json
from sqlalchemy.orm import Session
import database
from market_data import market_data
import datetime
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
from strategies.machine_learning import MachineLearning
from strategies.multi_model import MultiModel
from intelligence.regime import regime_detector
from intelligence.entropy import entropy_filter
from intelligence.bayesian import bayesian_scorer
from intelligence.vol_scaling import vol_scaler
from intelligence.volume import volume_filter
from intelligence.ml_classifier import ml_scorer
from analytics import compute_strategy_stats, compute_adaptive_tp_sl, compute_kelly_fraction
from analysis_logger import log_trade_event

class PaperTradingEngine:
    def __init__(self):
        self.running = False
        self.strategies = {}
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
            'Regression': Regression,
            'MachineLearning': MachineLearning,
            'MultiModel': MultiModel
        }
        # Per-strategy adaptive TP/SL (starts with defaults)
        self.adaptive_tp = {}  # strategy_name -> float
        self.adaptive_sl = {}  # strategy_name -> float
        # Regime state
        self.current_regime = "UNKNOWN"
        self.regime_info = {}

    def fetch_active_profiles(self, db: Session):
        return db.query(database.Profile).filter(database.Profile.status == "active").all()

    async def execute_trade(self, db: Session, profile: database.Profile, side: str, price: float, amount: float, features_json: str = None):
        # ── LIVE TRADING vs PAPER TRADING ──
        if getattr(market_data, 'live_trading', False):
            try:
                await market_data.set_margin_mode(profile.symbol, 'isolated')
                await market_data.set_leverage(profile.symbol, 25)
                
                print(f"   [LIVE API] Submitting Market {side} order on {profile.symbol} for {amount}")
                if side == "BUY":
                    order = await market_data.execute_live_buy(profile.symbol, amount)
                else:
                    order = await market_data.execute_live_sell(profile.symbol, amount)
                
                # Fetch filled attributes
                actual_price = order.get('average') or order.get('price') or price
                print(f"   [LIVE API] Order filled at {actual_price}")
            except Exception as e:
                print(f"   [LIVE API ERROR] Failed to execute {side} order: {e}")
                return None
        else:
            # Simulate 0.05% slippage on entry
            actual_price = price * 1.0005 if side == "BUY" else price * 0.9995
        
        trade = database.Trade(
            profile_id=profile.id,
            symbol=profile.symbol,
            side=side,
            amount=amount,
            entry_price=actual_price,
            highest_price=actual_price,
            lowest_price=actual_price,
            trailing_activated=False,
            features_json=features_json,
            status="OPEN"
        )
        db.add(trade)
        db.commit()
        db.refresh(trade)
        return trade
        
    async def close_trade(self, db: Session, trade: database.Trade, exit_price: float):
        entry_value = trade.entry_price * trade.amount
        
        if getattr(market_data, 'live_trading', False):
            try:
                close_side = "SELL" if trade.side == "BUY" else "BUY"
                print(f"   [LIVE API] Submitting Market {close_side} to close trade #{trade.id} for {trade.amount}")
                if close_side == "SELL":
                    order = await market_data.execute_live_sell(trade.symbol, trade.amount, reduce_only=True)
                else:
                    order = await market_data.execute_live_buy(trade.symbol, trade.amount, reduce_only=True)
                
                actual_exit_price = order.get('average') or order.get('price') or exit_price
                print(f"   [LIVE API] Close filled at {actual_exit_price}")
                
            except Exception as e:
                print(f"   [LIVE API ERROR] Failed to close position #{trade.id}: {e}")
                return # Abort closing if API failed
        else:
            # Simulate 0.05% slippage on exit
            actual_exit_price = exit_price * 0.9995 if trade.side == "BUY" else exit_price * 1.0005
        
        trade.exit_price = actual_exit_price
        trade.exit_time = datetime.datetime.utcnow()
        trade.status = "CLOSED"
        
        if trade.side == "BUY":
            gross_pnl = (actual_exit_price - trade.entry_price) * trade.amount
        else:
            gross_pnl = (trade.entry_price - actual_exit_price) * trade.amount
            
        # Binance Commission (0.1% entry + 0.1% exit fallback)
        exit_value = actual_exit_price * trade.amount
        commission = (entry_value * 0.001) + (exit_value * 0.001)
        
        trade.pnl = gross_pnl - commission
        trade.unrealized_pnl = 0.0
            
        profile = db.query(database.Profile).filter(database.Profile.id == trade.profile_id).first()
        profile.current_balance += trade.pnl
        
        # Update adaptive TP/SL after trade close
        strat_name = profile.strategy_name
        stats = compute_strategy_stats(db, strat_name)
        current_tp = self.adaptive_tp.get(strat_name, 2.5)
        current_sl = self.adaptive_sl.get(strat_name, 1.5)
        adapted = compute_adaptive_tp_sl(stats, current_tp, current_sl)
        if adapted["adjusted"]:
            print(f"   [ADAPT] {strat_name} TP: {current_tp}% → {adapted['tp']}%, SL: {current_sl}% → {adapted['sl']}%")
            self.adaptive_tp[strat_name] = adapted["tp"]
            self.adaptive_sl[strat_name] = adapted["sl"]
        
        # Bayesian update
        is_win = trade.pnl > 0
        bayes_result = bayesian_scorer.update(strat_name, is_win)
        action = bayes_result["action"]
        if action == "PAUSE":
            print(f"   [LEARN] {strat_name} PAUSED — posterior dropped to {bayes_result['new_posterior']:.1%} after {bayes_result['trade_count']} trades")
        elif action == "BOOST":
            print(f"   [LEARN] {strat_name} STRONG — posterior at {bayes_result['new_posterior']:.1%}")
        elif action == "REDUCE":
            print(f"   [LEARN] {strat_name} WEAK — posterior at {bayes_result['new_posterior']:.1%}")
        
        
        # Log the completed trade for AI analysis
        log_trade_event("TRADE_CLOSE", profile.name, trade.symbol, strat_name, {
            "side": trade.side,
            "entry_price": trade.entry_price,
            "exit_price": actual_exit_price,
            "amount": trade.amount,
            "gross_pnl": gross_pnl,
            "commission": commission,
            "net_pnl_value": trade.pnl,
            "pnl_pct_estimate": (trade.pnl / entry_value * 100) if entry_value > 0 else 0,
            "trade_duration_secs": (trade.exit_time - trade.entry_time).total_seconds() if trade.entry_time and trade.exit_time else 0,
            "bayesian_status_after": action
        })

        db.commit()

    # ──────────────────────────────────────────────────────────
    # LOOP 1: Live PNL Ticker + TP/SL — runs every 1 second
    # Uses lightweight fetch_ticker for real-time price
    # Auto-closes trades at adaptive TP/SL thresholds
    # ──────────────────────────────────────────────────────────
    BASE_TP = 2.5   # Default Take Profit
    BASE_SL = 1.5   # Default Stop Loss

    async def pnl_ticker_loop(self):
        print(f"[*] PNL Ticker started (1s interval) | Default TP={self.BASE_TP}% SL={self.BASE_SL}%")
        while self.running:
            db = database.SessionLocal()
            try:
                open_trades = db.query(database.Trade).filter(database.Trade.status == "OPEN").all()
                if not open_trades:
                    await asyncio.sleep(1)
                    db.close()
                    continue
                
                symbols_needed = set(t.symbol for t in open_trades)
                live_prices = {}
                for sym in symbols_needed:
                    ticker = await market_data.fetch_ticker(sym)
                    if ticker and 'last' in ticker:
                        live_prices[sym] = ticker['last']
                
                if not live_prices:
                    await asyncio.sleep(1)
                    db.close()
                    continue

                # Update PNL and check TP/SL for each open trade
                for t in open_trades:
                    price = live_prices.get(t.symbol)
                    if not price:
                        continue
                    
                    if t.side == "BUY":
                        t.unrealized_pnl = (price - t.entry_price) * t.amount
                        pnl_pct = ((price - t.entry_price) / t.entry_price) * 100
                    else:
                        t.unrealized_pnl = (t.entry_price - price) * t.amount
                        pnl_pct = ((t.entry_price - price) / t.entry_price) * 100
                    
                    # Get adaptive SL for this trade's strategy
                    profile = db.query(database.Profile).filter(database.Profile.id == t.profile_id).first()
                    strat_name = profile.strategy_name if profile else ""
                    base_sl = self.adaptive_sl.get(strat_name, self.BASE_SL)
                    
                    custom_tp = None
                    if t.features_json:
                        try:
                            f = json.loads(t.features_json)
                            if 'custom_sl' in f: base_sl = float(f['custom_sl'])
                            if 'custom_tp' in f: custom_tp = float(f['custom_tp'])
                        except:
                            pass
                            
                    # Direct TP check
                    if custom_tp is not None and pnl_pct >= custom_tp:
                        print(f"   [TP] Custom Target Hit #{t.id} ({t.side}) at {pnl_pct:.3f}% (TP={custom_tp}%)")
                        log_trade_event("TP_HIT", profile.name if profile else "", t.symbol, strat_name, {"pnl_pct": pnl_pct})
                        await self.close_trade(db, t, price)
                        continue
                    
                    # Trailing Logic parameters
                    TRAIL_ACTIVATION_PCT = 2.0  # Start trailing when profit hits 2.0%
                    TRAIL_DISTANCE_PCT = 1.0    # Trail by 1.0% behind the high
                    
                    # Update High/Low water marks
                    if t.side == "BUY":
                        if price > t.highest_price:
                            t.highest_price = price
                    elif t.side == "SELL":
                        if price < t.lowest_price:
                            t.lowest_price = price

                    # Check for Trailing Activation
                    if pnl_pct >= TRAIL_ACTIVATION_PCT and not t.trailing_activated:
                        t.trailing_activated = True
                        print(f"   [TRAIL] Trailing Activated for trade #{t.id} (+{pnl_pct:.2f}%)")

                    if t.trailing_activated:
                        # Compute trailing stop price
                        if t.side == "BUY":
                            trail_stop_price = t.highest_price * (1 - (TRAIL_DISTANCE_PCT / 100))
                            if price <= trail_stop_price:
                                print(f"   [T-SL] Trailing Stop Hit! #{t.id} ({t.side}) at +{pnl_pct:.3f}% (Trail Distance: {TRAIL_DISTANCE_PCT}%)")
                                log_trade_event("TRAIL_HIT", profile.name if profile else "", t.symbol, strat_name, {"pnl_pct": pnl_pct})
                                await self.close_trade(db, t, price)
                        else:  # SELL
                            trail_stop_price = t.lowest_price * (1 + (TRAIL_DISTANCE_PCT / 100))
                            if price >= trail_stop_price:
                                print(f"   [T-SL] Trailing Stop Hit! #{t.id} ({t.side}) at +{pnl_pct:.3f}% (Trail Distance: {TRAIL_DISTANCE_PCT}%)")
                                log_trade_event("TRAIL_HIT", profile.name if profile else "", t.symbol, strat_name, {"pnl_pct": pnl_pct})
                                await self.close_trade(db, t, price)
                    else:
                        # Static SL check if trailing not activated
                        if pnl_pct <= -base_sl:
                            print(f"   [SL] Stop Loss Hit #{t.id} ({t.side}) at {pnl_pct:.3f}% (SL={base_sl}%)")
                            log_trade_event("SL_HIT", profile.name if profile else "", t.symbol, strat_name, {"pnl_pct": pnl_pct})
                            await self.close_trade(db, t, price)

                # Aggregate unrealized PNL per profile (only from still-open trades)
                all_profiles = db.query(database.Profile).all()
                for prof in all_profiles:
                    still_open = db.query(database.Trade).filter(
                        database.Trade.profile_id == prof.id,
                        database.Trade.status == "OPEN"
                    ).all()
                    prof.unrealized_pnl = round(sum(t.unrealized_pnl or 0 for t in still_open), 4)
                
                db.commit()
            except Exception as e:
                pass
            finally:
                db.close()
            
            await asyncio.sleep(1)

    # ──────────────────────────────────────────────────────────
    # LOOP 2: Strategy Evaluator — runs every 60 seconds
    # Integrates: Regime Detection, Entropy Filter, Strategy Signals
    # ──────────────────────────────────────────────────────────
    async def strategy_loop(self):
        print("[*] Strategy Evaluator started (60s interval) with Regime + Entropy intelligence")
        while self.running:
            db = database.SessionLocal()
            try:
                profiles = self.fetch_active_profiles(db)
                if not profiles:
                    await asyncio.sleep(5)
                    db.close()
                    continue

                symbols = set(p.symbol for p in profiles)
                ohlcv_data = {}
                macro_trends = {}
                
                for sym in symbols:
                    # 15m for strategy entries (Fetch 1000 candles for robust ML training)
                    df = await market_data.fetch_ohlcv(sym, timeframe='15m', limit=1000)
                    if not df.empty:
                        ohlcv_data[sym] = df
                        
                    # 1D for macro trend alignment
                    df_1d = await market_data.fetch_ohlcv(sym, timeframe='1d', limit=20)
                    if not df_1d.empty and len(df_1d) >= 10:
                        sma_10 = df_1d['close'].rolling(10).mean().iloc[-1]
                        current_price = df_1d['close'].iloc[-1]
                        macro_trends[sym] = "BULL" if current_price > sma_10 else "BEAR"
                    else:
                        macro_trends[sym] = "UNKNOWN"
                
                ts = datetime.datetime.utcnow().strftime('%H:%M:%S')
                
                # ── REGIME DETECTION ──
                for sym, df in ohlcv_data.items():
                    self.regime_info[sym] = regime_detector.detect(df)
                    regime = self.regime_info[sym]["regime"]
                    if regime != self.current_regime:
                        old = self.current_regime
                        self.current_regime = regime
                        print(f"   [REGIME] {sym} shifted: {old} → {regime} | {self.regime_info[sym]['reason']}")
                    
                # ── ENTROPY CHECK ──
                entropy_results = {}
                for sym, df in ohlcv_data.items():
                    entropy_results[sym] = entropy_filter.analyze(df)
                
                print(f"[{ts}] Regime={self.current_regime} | Evaluating {len(profiles)} profiles...")
                
                # ── RE-EVALUATE PAUSED STRATEGIES ──
                reactivated = bayesian_scorer.reevaluate_paused()
                for s in reactivated:
                    print(f"   [LEARN] {s} RE-ACTIVATED for re-evaluation (posterior reset to 35%)")
                
                # ── VOLATILITY SCALING ──
                vol_scales = {}
                for sym, df in ohlcv_data.items():
                    vol_scales[sym] = vol_scaler.compute_scale(df)
                
                for profile in profiles:
                    df = ohlcv_data.get(profile.symbol)
                    if df is None or df.empty:
                        continue
                    
                    # Get regime for this symbol
                    sym_regime = self.regime_info.get(profile.symbol, {})
                    regime = sym_regime.get("regime", "RANDOM")
                    
                    # Check entropy — skip if market is too random
                    entropy_info = entropy_results.get(profile.symbol, {})
                    if not entropy_info.get("should_trade", True) and regime == "RANDOM":
                        print(f"   -> [{profile.name}] SKIPPED | {entropy_info.get('reason', 'High entropy')}")
                        continue
                    
                    # Check if strategy is allowed in current regime
                    if profile.strategy_name not in ["MultiModel"]:
                        allowed = regime_detector.get_allowed_strategies(regime)
                        if allowed and profile.strategy_name not in allowed:
                            print(f"   -> [{profile.name}] SKIPPED | {profile.strategy_name} not suitable for {regime} regime")
                            continue
                    
                    # Check if Bayesian system has paused this strategy
                    if bayesian_scorer.is_paused(profile.strategy_name):
                        print(f"   -> [{profile.name}] PAUSED BY LEARNER | posterior={bayesian_scorer.get_prior(profile.strategy_name):.1%}")
                        continue
                    
                    strat_class = self.strategy_classes.get(profile.strategy_name)
                    if not strat_class:
                        continue
                    
                    # Cache strategy instances so RL state and counters persist
                    cache_key = f"{profile.id}_{profile.strategy_name}"
                    if cache_key not in self.strategies:
                        self.strategies[cache_key] = strat_class(profile.symbol)
                    strategy = self.strategies[cache_key]
                    result = strategy.evaluate(df)
                    
                    # Intercept via 1D Macro Trend Alignment
                    if profile.strategy_name not in ["MultiModel"]:
                        macro_trend = macro_trends.get(profile.symbol, "UNKNOWN")
                        if macro_trend == "BULL" and result['signal'] == 'SELL':
                            result['signal'] = 'HOLD'
                            result['reason'] = f"{result['reason']} (Blocked: Counter to 1D Bull Trend)"
                        elif macro_trend == "BEAR" and result['signal'] == 'BUY':
                            result['signal'] = 'HOLD'
                            result['reason'] = f"{result['reason']} (Blocked: Counter to 1D Bear Trend)"
                    
                    # Intercept BUY/SELL signals via Volume Filter (bypass for MultiModel — has own filters)
                    if result['signal'] in ['BUY', 'SELL'] and profile.strategy_name not in ['MultiModel']:
                        valid_volume = volume_filter.is_valid_volume(df)
                        if not valid_volume:
                            result['signal'] = 'HOLD'
                            result['reason'] = f"{result['reason']} (Blocked: Low Volume Fakeout)"
                    
                    # Intercept via Machine Learning Classifier
                    ml_features_json = None
                    if result['signal'] in ['BUY', 'SELL']:
                        # Prepare context features
                        rsi_val = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50.0
                        atr_val = df['atr'].iloc[-1] if 'atr' in df.columns else 0.0
                        
                        vol_ratio = 1.0
                        if 'volume' in df.columns and len(df) > 20:
                            avg_vol = df['volume'].rolling(20).mean().shift(1).iloc[-1]
                            curr_vol = df['volume'].iloc[-1]
                            vol_ratio = curr_vol / avg_vol if avg_vol > 0 else 1.0
                            
                        ml_features = {
                            "rsi": float(rsi_val),
                            "atr": float(atr_val),
                            "vol_ratio": float(vol_ratio),
                            "regime": regime
                        }
                        
                        if 'custom_tp' in result:
                            ml_features['custom_tp'] = result['custom_tp']
                            ml_features['custom_sl'] = result['custom_sl']
                        if 'snapshot' in result:
                            ml_features.update(result['snapshot'])
                        
                        prob_win = ml_scorer.get_win_probability(ml_features)
                        
                        if profile.strategy_name in ['MachineLearning', 'MultiModel']:
                            prob_win = 1.0 # Bypass — these have superior internal filters
                        
                        if prob_win < 0.55: # Min 55% probability of winning required
                            result['signal'] = 'HOLD'
                            result['reason'] = f"{result['reason']} (Blocked: ML Win Prob {prob_win:.1%})"
                        else:
                            ml_features_json = json.dumps(ml_features)
                            if profile.strategy_name != 'MachineLearning':
                                result['reason'] = f"{result['reason']} (ML Win Prob {prob_win:.1%})"
                    
                    print(f"   -> [{profile.name}] {result['signal']} @ ${result['price']:.2f} | {result['reason']}")
                    
                    # Position size scaling based on regime
                    position_scale = regime_detector.get_position_scale(regime)
                    if position_scale == 0:
                        if result['signal'] in ['BUY', 'SELL']:
                            print(f"      [BLOCKED] No trading in {regime} regime")
                        continue
                    
                    # Position size: Kelly × Regime Scale × Bayesian Multiplier × Vol Scale
                    stats = compute_strategy_stats(db, profile.strategy_name)
                    kelly_pct = compute_kelly_fraction(stats)
                    bayes_mult = bayesian_scorer.get_position_multiplier(profile.strategy_name)
                    vol_scale_info = vol_scales.get(profile.symbol, {"scale": 1.0})
                    vol_mult = vol_scale_info["scale"]
                    risk_pct = kelly_pct * position_scale * bayes_mult * vol_mult
                    
                    # Manage Open Trades
                    open_trades = db.query(database.Trade).filter(
                        database.Trade.profile_id == profile.id, 
                        database.Trade.status == "OPEN"
                    ).all()
                    open_count = len(open_trades)
                    
                    if open_count > 0:
                        current_side = open_trades[0].side
                        
                        if result['signal'] == 'CLOSE':
                            print(f"      [RL VETO] Force Closing active {current_side} trade due to Agent override.")
                            for t in open_trades:
                                await self.close_trade(db, t, result.get('price', current_price))
                            continue
                            
                        if result['signal'] in ['BUY', 'SELL'] and current_side != result['signal']:
                            # Prevent Whipsawing: Ignore opposite signals while a trade is active. Let TP/SL handle the exit.
                            print(f"      [IGNORE] Ignoring {result['signal']} reverse signal. Waiting for TP/SL on active {open_count} {current_side} trades.")
                        elif result['signal'] == current_side and open_count < 4:
                            # Futures Sizing with 25x Leverage
                            leverage = 25
                            capital_to_use = profile.current_balance * (risk_pct / 100)
                            notional_size = capital_to_use * leverage
                            if notional_size < 6.0: notional_size = 6.0 # Clamp to Binance Min Limit
                            amount = notional_size / result['price']
                            
                            print(f"      ADDING {result['signal']} trade ({open_count + 1}/4) [K={kelly_pct:.0f}% B={bayes_mult:.1f}x R={regime} Size=${notional_size:.2f}]")
                            
                            log_trade_event("TRADE_OPEN", profile.name, profile.symbol, profile.strategy_name, {
                                "side": result['signal'], "price": result['price'], "amount": amount,
                                "reason": result['reason'], "ml_probability": prob_win if 'prob_win' in locals() else None,
                                "kelly_scale": kelly_pct, "bayes_scale": bayes_mult, "vol_scale": vol_mult, "regime": regime
                            })
                            await self.execute_trade(db, profile, result['signal'], result['price'], amount, features_json=ml_features_json)
                        elif result['signal'] == current_side and open_count >= 4:
                            print(f"      [MAX] {profile.name} at 4/4 trades")
                    else:
                        if result['signal'] in ['BUY', 'SELL']:
                            # Futures Sizing with 25x Leverage
                            leverage = 25
                            capital_to_use = profile.current_balance * (risk_pct / 100)
                            notional_size = capital_to_use * leverage
                            if notional_size < 6.0: notional_size = 6.0 # Clamp to Binance Min Limit
                            amount = notional_size / result['price']
                            
                            print(f"      OPENING {result['signal']} (1/4) [K={kelly_pct:.0f}% B={bayes_mult:.1f}x R={regime} Size=${notional_size:.2f}]")
                            
                            log_trade_event("TRADE_OPEN", profile.name, profile.symbol, profile.strategy_name, {
                                "side": result['signal'], "price": result['price'], "amount": amount,
                                "reason": result['reason'], "ml_probability": prob_win if 'prob_win' in locals() else None,
                                "kelly_scale": kelly_pct, "bayes_scale": bayes_mult, "vol_scale": vol_mult, "regime": regime
                            })
                            
                            await self.execute_trade(db, profile, result['signal'], result['price'], amount, features_json=ml_features_json)

                db.commit()
            except Exception as e:
                print(f"Strategy Error: {e}")
                import traceback
                traceback.print_exc()
            finally:
                db.close()
            
            print(f"[{datetime.datetime.utcnow().strftime('%H:%M:%S')}] Next strategy evaluation in 60s...")
            await asyncio.sleep(60)

    # ──────────────────────────────────────────────────────────
    # Main entry point — launches both loops concurrently
    # ──────────────────────────────────────────────────────────
    async def run_loop(self):
        self.running = True
        print(f"[*] Engine started — dual-loop mode (1s PNL + 60s Strategy)")
        print(f"[*] Intelligence: Regime + Entropy + Bayesian Learning + Adaptive TP/SL + Kelly + VolScale")
        await asyncio.gather(
            self.pnl_ticker_loop(),
            self.strategy_loop()
        )


engine = PaperTradingEngine()

