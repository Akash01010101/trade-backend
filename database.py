from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./paper_trading.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class Profile(Base):
    __tablename__ = "profiles"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    strategy_name = Column(String)
    symbol = Column(String, default="BTC/USDT")
    initial_capital = Column(Float, default=100.0)
    current_balance = Column(Float, default=100.0)
    unrealized_pnl = Column(Float, default=0.0)
    status = Column(String, default="paused") # active, paused, stopped
    max_drawdown_limit = Column(Float, default=10.0) # percentage
    risk_per_trade = Column(Float, default=25.0) # percentage
    
    trades = relationship("Trade", back_populates="profile")

class Trade(Base):
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, index=True)
    profile_id = Column(Integer, ForeignKey("profiles.id"))
    symbol = Column(String)
    side = Column(String) # BUY or SELL
    amount = Column(Float)
    entry_price = Column(Float)
    exit_price = Column(Float, nullable=True)
    pnl = Column(Float, nullable=True)
    unrealized_pnl = Column(Float, default=0.0)
    status = Column(String, default="OPEN") # OPEN or CLOSED
    entry_time = Column(DateTime, default=datetime.datetime.utcnow)
    exit_time = Column(DateTime, nullable=True)
    
    # Trailing Stop-Loss Tracking
    highest_price = Column(Float, nullable=True)
    lowest_price = Column(Float, nullable=True)
    trailing_activated = Column(Boolean, default=False)
    
    # ML Features (Snapshot of market indicators at time of entry)
    features_json = Column(String, nullable=True)

    profile = relationship("Profile", back_populates="trades")

Base.metadata.create_all(bind=engine)
