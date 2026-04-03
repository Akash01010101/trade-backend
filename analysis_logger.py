import logging
import json
from datetime import datetime
import os

LOG_FILE = "trade_analysis.log"

# Setup a dedicated logger that writes JSON lines to a file
logger = logging.getLogger("TradeAnalysis")
logger.setLevel(logging.INFO)

# Ensure no duplicate handlers if imported multiple times
if not logger.handlers:
    # Use standard FileHandler, we don't need formatting since we write raw JSON
    fh = logging.FileHandler(LOG_FILE)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

def log_trade_event(event_type: str, profile_name: str, symbol: str, strategy: str, data: dict):
    """
    Logs an event (OPEN, CLOSE, TRAIL_ACTIVATED, REJECTED) to the analysis file.
    Always uses JSON format so the AI can easily parse it later to calculate why losses occurred.
    """
    try:
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "event": event_type,
            "profile": profile_name,
            "symbol": symbol,
            "strategy": strategy,
            **data
        }
        logger.info(json.dumps(log_entry))
    except Exception as e:
        print(f"Failed to log trade analysis event: {e}")
