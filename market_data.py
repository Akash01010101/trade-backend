import ccxt.async_support as ccxt
import pandas as pd
import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

class MarketData:
    def __init__(self, exchange_id='binance'):
        exchange_class = getattr(ccxt, exchange_id)
        
        self.api_key = os.getenv("BINANCE_API_KEY", "")
        self.secret = os.getenv("BINANCE_API_SECRET", "")
        self.live_trading = os.getenv("LIVE_TRADING", "False").lower() in ("true", "1", "yes")
        
        config = {
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
            }
        }
        
        if self.live_trading and self.api_key and self.secret:
            config['apiKey'] = self.api_key
            config['secret'] = self.secret
        
        self.exchange = exchange_class(config)
    
    async def set_leverage(self, symbol, leverage=25):
        """Set leverage for symbol."""
        if not self.live_trading: return
        try:
            await self.exchange.set_leverage(leverage, symbol)
        except Exception as e:
            # Often throws error if already set, which is fine to ignore
            pass

    async def set_margin_mode(self, symbol, margin_type='isolated'):
        """Set margin mode (isolated/cross)."""
        if not self.live_trading: return
        try:
            await self.exchange.set_margin_mode(margin_type, symbol)
        except Exception as e:
            # Often throws MarginModeAlreadySet error which can be safely suppressed
            pass

    async def execute_live_buy(self, symbol, amount, reduce_only=False):
        """Execute a live market buy order via CCXT."""
        try:
            params = {'reduceOnly': True} if reduce_only else {}
            return await self.exchange.create_market_buy_order(symbol, amount, params)
        except Exception as e:
            print(f"[LIVE API ERROR] BUY {symbol} for {amount} failed: {e}")
            raise e

    async def execute_live_sell(self, symbol, amount, reduce_only=False):
        """Execute a live market sell order via CCXT."""
        try:
            params = {'reduceOnly': True} if reduce_only else {}
            return await self.exchange.create_market_sell_order(symbol, amount, params)
        except Exception as e:
            print(f"[LIVE API ERROR] SELL {symbol} for {amount} failed: {e}")
            raise e
    
    async def fetch_ohlcv(self, symbol='BTC/USDT', timeframe='1m', limit=100):
        try:
            # fetch ohlcv from exchange
            ohlcv = await self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            print(f"Error fetching market data for {symbol}: {e}")
            return pd.DataFrame()

    async def fetch_ticker(self, symbol='BTC/USDT'):
        try:
            ticker = await self.exchange.fetch_ticker(symbol)
            return ticker
        except Exception as e:
            print(f"Error fetching ticker for {symbol}: {e}")
            return None

    async def close(self):
        await self.exchange.close()

# Singleton instance
market_data = MarketData()
