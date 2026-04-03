"""
Bayesian Strategy Scoring — updates belief about strategy effectiveness
as new trade data arrives. Implements strategy auto-pause and re-evaluation.
"""
import math


class BayesianScorer:
    """
    Maintains a Bayesian posterior probability of 'strategy is profitable'
    for each strategy. Updates after every trade close.
    
    Prior: start at 50% (uninformed)
    Likelihood model:
      P(win | good_strategy) = 0.55  (good strategies win slightly above coin flip)
      P(win | bad_strategy)  = 0.40  (bad strategies lose more often)
    
    After each trade, update posterior using Bayes' theorem.
    """
    
    # Likelihood parameters
    P_WIN_GIVEN_GOOD = 0.55
    P_WIN_GIVEN_BAD = 0.40
    
    # Thresholds
    BOOST_THRESHOLD = 0.70    # Posterior > 70% → increase allocation
    REDUCE_THRESHOLD = 0.40   # Posterior < 40% → reduce allocation
    PAUSE_THRESHOLD = 0.25    # Posterior < 25% → auto-pause strategy
    MIN_TRADES_TO_PAUSE = 7   # Need at least 7 trades before pausing
    
    # Re-evaluation
    REEVALUATE_CYCLES = 100   # Check paused strategies every 100 engine cycles
    
    def __init__(self):
        # strategy_name -> posterior probability that strategy is good
        self.posteriors = {}
        # strategy_name -> number of trades evaluated
        self.trade_counts = {}
        # strategy_name -> True if auto-paused by Bayesian system
        self.paused_strategies = {}
        # Cycle counter for re-evaluation
        self.cycle_count = 0
    
    def get_prior(self, strategy_name: str) -> float:
        """Get current posterior (or default prior of 0.5)."""
        return self.posteriors.get(strategy_name, 0.5)
    
    def update(self, strategy_name: str, is_win: bool) -> dict:
        """
        Update posterior after a trade closes.
        Returns the update result with old/new posteriors and any actions.
        """
        prior = self.get_prior(strategy_name)
        count = self.trade_counts.get(strategy_name, 0) + 1
        self.trade_counts[strategy_name] = count
        
        if is_win:
            # P(good | win) = P(win|good) * P(good) / P(win)
            p_win = (self.P_WIN_GIVEN_GOOD * prior + 
                     self.P_WIN_GIVEN_BAD * (1 - prior))
            if p_win > 0:
                posterior = (self.P_WIN_GIVEN_GOOD * prior) / p_win
            else:
                posterior = prior
        else:
            # P(good | loss) = P(loss|good) * P(good) / P(loss)
            p_loss_good = 1 - self.P_WIN_GIVEN_GOOD
            p_loss_bad = 1 - self.P_WIN_GIVEN_BAD
            p_loss = (p_loss_good * prior + p_loss_bad * (1 - prior))
            if p_loss > 0:
                posterior = (p_loss_good * prior) / p_loss
            else:
                posterior = prior
        
        old_posterior = prior
        self.posteriors[strategy_name] = posterior
        
        # Determine action
        action = None
        if posterior < self.PAUSE_THRESHOLD and count >= self.MIN_TRADES_TO_PAUSE:
            action = "PAUSE"
            self.paused_strategies[strategy_name] = True
        elif posterior > self.BOOST_THRESHOLD:
            action = "BOOST"
        elif posterior < self.REDUCE_THRESHOLD:
            action = "REDUCE"
        
        return {
            "strategy_name": strategy_name,
            "old_posterior": round(old_posterior, 4),
            "new_posterior": round(posterior, 4),
            "trade_count": count,
            "is_win": is_win,
            "action": action
        }
    
    def get_position_multiplier(self, strategy_name: str) -> float:
        """
        Position size multiplier based on Bayesian posterior.
        
        > 70%: 1.2x (boost proven winners)
        40-70%: 1.0x (normal)
        25-40%: 0.6x (reduce exposure for underperformers)
        < 25%: 0.0x (paused)
        """
        if self.paused_strategies.get(strategy_name, False):
            return 0.0
        
        posterior = self.get_prior(strategy_name)
        
        if posterior > self.BOOST_THRESHOLD:
            return 1.2
        elif posterior > self.REDUCE_THRESHOLD:
            return 1.0
        elif posterior > self.PAUSE_THRESHOLD:
            return 0.6
        else:
            return 0.3
    
    def is_paused(self, strategy_name: str) -> bool:
        """Check if a strategy has been auto-paused."""
        return self.paused_strategies.get(strategy_name, False)
    
    def reevaluate_paused(self) -> list:
        """
        Periodically reset paused strategies to give them another chance.
        Called every REEVALUATE_CYCLES engine cycles.
        """
        self.cycle_count += 1
        if self.cycle_count < self.REEVALUATE_CYCLES:
            return []
        
        self.cycle_count = 0
        reactivated = []
        
        for strat_name in list(self.paused_strategies.keys()):
            if self.paused_strategies[strat_name]:
                # Reset to moderate skepticism (35%) instead of full 50%
                self.posteriors[strat_name] = 0.35
                self.paused_strategies[strat_name] = False
                reactivated.append(strat_name)
        
        return reactivated
    
    def get_all_scores(self) -> dict:
        """Get all Bayesian scores for API/UI display."""
        result = {}
        for strat_name in set(list(self.posteriors.keys()) + list(self.trade_counts.keys())):
            result[strat_name] = {
                "posterior": round(self.posteriors.get(strat_name, 0.5), 4),
                "trade_count": self.trade_counts.get(strat_name, 0),
                "is_paused": self.paused_strategies.get(strat_name, False),
                "multiplier": self.get_position_multiplier(strat_name),
                "status": self._get_status(strat_name)
            }
        return result
    
    def _get_status(self, strategy_name: str) -> str:
        if self.paused_strategies.get(strategy_name, False):
            return "PAUSED"
        posterior = self.posteriors.get(strategy_name, 0.5)
        if posterior > self.BOOST_THRESHOLD:
            return "STRONG"
        elif posterior > self.REDUCE_THRESHOLD:
            return "NORMAL"
        else:
            return "WEAK"


# Singleton
bayesian_scorer = BayesianScorer()
