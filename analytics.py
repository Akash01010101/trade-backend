"""
Trade Analytics — computes per-strategy performance stats from trade history.
Used by the adaptive TP/SL and Kelly Criterion modules.
"""
from sqlalchemy.orm import Session
import database


def compute_strategy_stats(db: Session, strategy_name: str) -> dict:
    """
    Analyze all closed trades for a given strategy and compute performance metrics.
    """
    # Get all profiles using this strategy
    profiles = db.query(database.Profile).filter(
        database.Profile.strategy_name == strategy_name
    ).all()
    
    if not profiles:
        return _empty_stats(strategy_name)
    
    profile_ids = [p.id for p in profiles]
    
    # Get all closed trades across those profiles
    closed_trades = db.query(database.Trade).filter(
        database.Trade.profile_id.in_(profile_ids),
        database.Trade.status == "CLOSED"
    ).all()
    
    if not closed_trades:
        return _empty_stats(strategy_name)
    
    wins = [t for t in closed_trades if (t.pnl or 0) > 0]
    losses = [t for t in closed_trades if (t.pnl or 0) < 0]
    
    total = len(closed_trades)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total * 100) if total > 0 else 0
    
    avg_win = sum(t.pnl for t in wins) / win_count if win_count > 0 else 0
    avg_loss = abs(sum(t.pnl for t in losses) / loss_count) if loss_count > 0 else 0
    
    # Win percentages (relative to position size)
    win_pcts = []
    for t in wins:
        entry_val = t.entry_price * t.amount if t.entry_price and t.amount else 1
        win_pcts.append((t.pnl / entry_val * 100) if entry_val > 0 else 0)
    
    loss_pcts = []
    for t in losses:
        entry_val = t.entry_price * t.amount if t.entry_price and t.amount else 1
        loss_pcts.append(abs(t.pnl / entry_val * 100) if entry_val > 0 else 0)
    
    avg_win_pct = sum(win_pcts) / len(win_pcts) if win_pcts else 0
    avg_loss_pct = sum(loss_pcts) / len(loss_pcts) if loss_pcts else 0
    
    # Profit factor = gross wins / gross losses
    gross_wins = sum(t.pnl for t in wins)
    gross_losses = abs(sum(t.pnl for t in losses))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float('inf') if gross_wins > 0 else 0
    
    # Total PNL
    total_pnl = sum(t.pnl or 0 for t in closed_trades)
    
    return {
        "strategy_name": strategy_name,
        "total_trades": total,
        "win_count": win_count,
        "loss_count": loss_count,
        "win_rate": round(win_rate, 2),
        "avg_win": round(avg_win, 6),
        "avg_loss": round(avg_loss, 6),
        "avg_win_pct": round(avg_win_pct, 4),
        "avg_loss_pct": round(avg_loss_pct, 4),
        "profit_factor": round(profit_factor, 3) if profit_factor != float('inf') else 999.0,
        "total_pnl": round(total_pnl, 6),
        "gross_wins": round(gross_wins, 6),
        "gross_losses": round(gross_losses, 6),
        "has_enough_data": total >= 10
    }


def compute_all_strategy_stats(db: Session) -> list:
    """
    Compute stats for every strategy that has at least one profile.
    """
    strategies = db.query(database.Profile.strategy_name).distinct().all()
    return [compute_strategy_stats(db, s[0]) for s in strategies]


def _empty_stats(strategy_name: str) -> dict:
    return {
        "strategy_name": strategy_name,
        "total_trades": 0,
        "win_count": 0,
        "loss_count": 0,
        "win_rate": 0,
        "avg_win": 0,
        "avg_loss": 0,
        "avg_win_pct": 0,
        "avg_loss_pct": 0,
        "profit_factor": 0,
        "total_pnl": 0,
        "gross_wins": 0,
        "gross_losses": 0,
        "has_enough_data": False
    }


def compute_kelly_fraction(stats: dict) -> float:
    """
    Kelly Criterion: optimal fraction of capital to risk.
    f* = (win_rate * avg_win - loss_rate * avg_loss) / avg_win
    
    Requires minimum 20 trades. Returns default 25% otherwise.
    """
    if stats["total_trades"] < 20 or stats["avg_win_pct"] == 0:
        return 25.0  # Default 25% until enough data
    
    win_rate = stats["win_rate"] / 100
    loss_rate = 1 - win_rate
    
    kelly = (win_rate * stats["avg_win_pct"] - loss_rate * stats["avg_loss_pct"]) / stats["avg_win_pct"]
    
    # Half-Kelly for safety and clamp to [5%, 50%]
    half_kelly = kelly * 0.5 * 100
    return round(max(5.0, min(50.0, half_kelly)), 2)


def compute_adaptive_tp_sl(stats: dict, current_tp: float = 2.5, current_sl: float = 1.5) -> dict:
    """
    Adjusts the active TP and SL for a strat based on recent metrics.formance.
    Adjusts every 10 trades.
    
    Win rate > 55% → widen TP, tighten SL (let winners run)
    Win rate < 45% → tighten TP, widen SL (take profits faster)
    """
    if stats["total_trades"] < 10:
        return {"tp": current_tp, "sl": current_sl, "adjusted": False}
    
    win_rate = stats["win_rate"]
    
    if win_rate > 55:
        new_tp = min(current_tp + 0.05, 2.0)
        new_sl = max(current_sl - 0.02, 0.2)
    elif win_rate < 45:
        new_tp = max(current_tp - 0.05, 0.3)
        new_sl = min(current_sl + 0.02, 1.0)
    else:
        new_tp = current_tp
        new_sl = current_sl
    
    return {
        "tp": round(new_tp, 3),
        "sl": round(new_sl, 3),
        "adjusted": new_tp != current_tp or new_sl != current_sl
    }
