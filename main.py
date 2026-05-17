import asyncio
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
from pydantic import BaseModel
import database
from engine import engine as trading_engine
from ml_trainer import train_model
from intelligence.ml_classifier import ml_scorer

app = FastAPI(title="Crypto Paper Trading Bot API")

async def ml_training_loop():
    print("[*] ML Auto-Trainer loop started (runs every 12 hours)")
    while True:
        await asyncio.sleep(43200)  # Wait 12 hours before training
        print("[*] Triggering automated ML retraining...")
        # Run synchronous scikit-learn training off the main thread
        await asyncio.to_thread(train_model)
        # Hot-reload the new model into memory
        ml_scorer._load_model()

@app.on_event("startup")
async def startup_event():
    # Seed default strategy profiles
    db = database.SessionLocal()
    default_strats = [
        ("Moving Average Crossover", "MACrossover"),
        ("EMA Ribbon", "EMARibbon"),
        ("Supertrend", "Supertrend"),
        ("RSI Overbought/Oversold", "RSIReversion"),
        ("Bollinger Bands Reversion", "BBReversion"),
        ("Grid Trading", "Grid"),
        ("Scalping / Momentum", "Momentum"),
        ("Mean Reversion (Z-Score)", "MeanReversion"),
        ("Return Momentum", "ReturnMomentum"),
        ("Volatility Breakout", "VolBreakout"),
        ("Regression Channel", "Regression"),
        ("Machine Learning Robot", "MachineLearning"),
        ("Omega MultiModel Bot", "MultiModel"),
    ]
    for name, strat_code in default_strats:
        exists = db.query(database.Profile).filter(database.Profile.strategy_name == strat_code).first()
        if not exists:
            new_prof = database.Profile(
                name=f"{name} Bot",
                strategy_name=strat_code,
                symbol="BTC/USDT",
                initial_capital=10.0,
                current_balance=10.0,
                max_drawdown_limit=10.0,
                risk_per_trade=25.0,
                status="paused"
            )
            db.add(new_prof)
    db.commit()
    db.close()
    
    # Start the continuous paper trading loop in the background
    asyncio.create_task(trading_engine.run_loop())
    
    # Start the automated ML retraining loop
    asyncio.create_task(ml_training_loop())

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Pydantic Schemas
class CapitalUpdate(BaseModel):
    amount: float

class ProfileCreate(BaseModel):
    name: str
    strategy_name: str
    symbol: str = "BTC/USDT"
    initial_capital: float = 10.0
    max_drawdown_limit: float = 10.0
    risk_per_trade: float = 25.0

class ProfileResponse(ProfileCreate):
    id: int
    current_balance: float
    unrealized_pnl: float
    status: str
    
    class Config:
        from_attributes = True

@app.get("/api/profiles", response_model=List[ProfileResponse])
def get_profiles(db: Session = Depends(get_db)):
    return db.query(database.Profile).all()

@app.post("/api/profiles", response_model=ProfileResponse)
def create_profile(profile: ProfileCreate, db: Session = Depends(get_db)):
    db_profile = database.Profile(
        name=profile.name,
        strategy_name=profile.strategy_name,
        symbol=profile.symbol,
        initial_capital=profile.initial_capital,
        current_balance=profile.initial_capital,
        max_drawdown_limit=profile.max_drawdown_limit,
        risk_per_trade=profile.risk_per_trade
    )
    db.add(db_profile)
    db.commit()
    db.refresh(db_profile)
    return db_profile

@app.post("/api/profiles/{profile_id}/start")
def start_profile(profile_id: int, db: Session = Depends(get_db)):
    profile = db.query(database.Profile).filter(database.Profile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    profile.status = "active"
    db.commit()
    return {"message": f"Profile {profile_id} activated"}

@app.post("/api/profiles/{profile_id}/pause")
def pause_profile(profile_id: int, db: Session = Depends(get_db)):
    profile = db.query(database.Profile).filter(database.Profile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    profile.status = "paused"
    db.commit()
    return {"message": f"Profile {profile_id} paused"}

@app.get("/api/profiles/{profile_id}/trades")
def get_trades(profile_id: int, db: Session = Depends(get_db)):
    return db.query(database.Trade).filter(database.Trade.profile_id == profile_id).all()

@app.get("/api/trades/open")
def get_all_open_trades(db: Session = Depends(get_db)):
    trades = db.query(database.Trade).filter(database.Trade.status == "OPEN").all()
    result = []
    for t in trades:
        profile = db.query(database.Profile).filter(database.Profile.id == t.profile_id).first()
        entry_value = t.entry_price * t.amount if t.entry_price and t.amount else 0
        pnl_pct = ((t.unrealized_pnl or 0) / entry_value * 100) if entry_value > 0 else 0
        result.append({
            "id": t.id,
            "profile_id": t.profile_id,
            "profile_name": profile.name if profile else "Unknown",
            "symbol": t.symbol,
            "side": t.side,
            "amount": t.amount,
            "entry_price": t.entry_price,
            "unrealized_pnl": t.unrealized_pnl or 0.0,
            "pnl_percent": round(pnl_pct, 4),
            "entry_time": str(t.entry_time),
            "status": t.status,
        })
    return result

@app.post("/api/profiles/{profile_id}/reset")
def reset_profile(profile_id: int, db: Session = Depends(get_db)):
    profile = db.query(database.Profile).filter(database.Profile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    
    # Delete all trades for this profile
    db.query(database.Trade).filter(database.Trade.profile_id == profile_id).delete()
    
    # Reset capital and status
    profile.current_balance = profile.initial_capital
    profile.unrealized_pnl = 0.0
    profile.status = "paused"
    db.commit()
    return {"message": f"Profile {profile_id} reset to initial capital"}

@app.post("/api/profiles/{profile_id}/deposit")
def deposit_capital(profile_id: int, payload: CapitalUpdate, db: Session = Depends(get_db)):
    profile = db.query(database.Profile).filter(database.Profile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    
    profile.current_balance += payload.amount
    profile.initial_capital += payload.amount
    db.commit()
    return {"message": "Success"}

# ──────────────────────────────────────────────────────────
# Analytics & Intelligence Endpoints
# ──────────────────────────────────────────────────────────
from analytics import compute_all_strategy_stats
from intelligence.bayesian import bayesian_scorer

@app.get("/api/analytics/strategies")
def get_strategy_analytics(db: Session = Depends(get_db)):
    """Per-strategy performance stats with Kelly, Bayesian, and adaptive TP/SL."""
    from analytics import compute_kelly_fraction
    stats = compute_all_strategy_stats(db)
    bayes_scores = bayesian_scorer.get_all_scores()
    for s in stats:
        sn = s["strategy_name"]
        s["kelly_fraction"] = compute_kelly_fraction(s)
        s["adaptive_tp"] = trading_engine.adaptive_tp.get(sn, 2.5)
        s["adaptive_sl"] = trading_engine.adaptive_sl.get(sn, 1.5)
        b = bayes_scores.get(sn, {})
        s["bayesian_posterior"] = b.get("posterior", 0.5)
        s["bayesian_status"] = b.get("status", "NORMAL")
        s["bayesian_multiplier"] = b.get("multiplier", 1.0)
    return stats

@app.get("/api/intelligence/regime")
def get_regime():
    """Current market regime detection results."""
    return {
        "current_regime": trading_engine.current_regime,
        "details": trading_engine.regime_info
    }

@app.get("/api/intelligence/bayesian")
def get_bayesian():
    """Bayesian learning state for all strategies."""
    return bayesian_scorer.get_all_scores()

@app.get("/api/intelligence/engine-state")
def get_engine_state():
    """Full engine state: regime, adaptive TP/SL, Bayesian, running status."""
    return {
        "running": trading_engine.running,
        "current_regime": trading_engine.current_regime,
        "regime_info": trading_engine.regime_info,
        "adaptive_tp": trading_engine.adaptive_tp,
        "adaptive_sl": trading_engine.adaptive_sl,
        "bayesian_scores": bayesian_scorer.get_all_scores(),
    }

@app.get("/api/trades/history")
def get_trade_history(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    """Paginated trade history across all profiles."""
    trades = db.query(database.Trade).order_by(
        database.Trade.entry_time.desc()
    ).offset(offset).limit(limit).all()
    
    total = db.query(database.Trade).count()
    
    result = []
    for t in trades:
        profile = db.query(database.Profile).filter(database.Profile.id == t.profile_id).first()
        entry_value = t.entry_price * t.amount if t.entry_price and t.amount else 0
        pnl_pct = 0
        if t.status == "CLOSED" and entry_value > 0:
            pnl_pct = ((t.pnl or 0) / entry_value * 100)
        elif t.status == "OPEN" and entry_value > 0:
            pnl_pct = ((t.unrealized_pnl or 0) / entry_value * 100)
        
        result.append({
            "id": t.id,
            "profile_id": t.profile_id,
            "profile_name": profile.name if profile else "Unknown",
            "strategy_name": profile.strategy_name if profile else "Unknown",
            "symbol": t.symbol,
            "side": t.side,
            "amount": t.amount,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "pnl": t.pnl,
            "pnl_percent": round(pnl_pct, 4),
            "unrealized_pnl": t.unrealized_pnl or 0,
            "status": t.status,
            "entry_time": str(t.entry_time),
            "exit_time": str(t.exit_time) if t.exit_time else None,
        })
    
    return {"trades": result, "total": total, "limit": limit, "offset": offset}

# ──────────────────────────────────────────────────────────
# Backtesting Endpoint
# ──────────────────────────────────────────────────────────
from pydantic import BaseModel
from backtester import backtester_engine
from market_data import market_data

class BacktestRequest(BaseModel):
    strategy_name: str
    symbol: str = "BTC/USDT"
    timeframe: str = "5m"
    limit: int = 1500  # Number of historical candles (max ~1500 per single ccxt fetch usually)
    initial_capital: float = 1000.0

@app.post("/api/backtest")
async def run_backtest(req: BacktestRequest):
    """Run a historical backtest of a strategy."""
    # Fetch historical data
    df = await market_data.fetch_ohlcv(req.symbol, timeframe=req.timeframe, limit=req.limit)
    if df.empty:
        raise HTTPException(status_code=400, detail="Failed to fetch historical data for backtesting")
        
    # Run simulation
    result = backtester_engine.run_backtest(
        df=df,
        strategy_name=req.strategy_name,
        symbol=req.symbol,
        initial_capital=req.initial_capital
    )
    
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
        
    return result
