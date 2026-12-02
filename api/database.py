"""SQLAlchemy database configuration and prediction persistence (PRD Section 12.1 & 14)."""
import os
from datetime import UTC, datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/vantara.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class CustomerPredictionRecord(Base):
    """Persisted customer predictions and segment assignments."""

    __tablename__ = "customer_predictions"

    customer_id = Column(Integer, primary_key=True, index=True)
    country = Column(String(64), nullable=False, default="United Kingdom")
    recency_days = Column(Float, nullable=False)
    frequency = Column(Integer, nullable=False)
    monetary_total = Column(Float, nullable=False)
    engagement_score = Column(Float, nullable=False)
    churn_probability = Column(Float, nullable=False)
    churn_predicted = Column(Integer, nullable=False)
    risk_tier = Column(String(16), nullable=False)
    predicted_clv_90d = Column(Float, nullable=False)
    segment_id = Column(Integer, nullable=False)
    segment_label = Column(String(64), nullable=False)
    anomaly_score = Column(Float, nullable=False, default=0.0)
    is_anomaly = Column(Integer, nullable=False, default=0)
    plain_language_explanation = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC))


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """Yield a database session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()