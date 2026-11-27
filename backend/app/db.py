"""Database models (SQLAlchemy). SQLite locally, PostgreSQL in the cloud - same code."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine)
from sqlalchemy.orm import declarative_base, sessionmaker

from .settings import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Device(Base):
    __tablename__ = "devices"
    id = Column(String(64), primary_key=True)          # e.g. "node-01"
    name = Column(String(128), default="")
    location = Column(String(256), default="")
    created_at = Column(DateTime(timezone=True), default=utcnow)
    last_seen = Column(DateTime(timezone=True), nullable=True)
    last_sample = Column(JSON, nullable=True)           # most recent raw reading (for live tiles)


class WindowRecord(Base):
    """One analysed window = averaged readings + the AI decision."""
    __tablename__ = "windows"
    id = Column(Integer, primary_key=True, autoincrement=True)
    device_id = Column(String(64), ForeignKey("devices.id"), index=True)
    ts = Column(DateTime(timezone=True), default=utcnow, index=True)
    n_samples = Column(Integer)
    # averaged physical readings
    vpv = Column(Float); ipv = Column(Float); ppv = Column(Float)
    vac = Column(Float); iac = Column(Float); pac = Column(Float)
    freq = Column(Float); efficiency = Column(Float)
    temp = Column(Float, nullable=True); irradiance = Column(Float, nullable=True)
    # AI decision
    status = Column(String(32)); label = Column(String(64)); fault_group = Column(String(32))
    confidence = Column(Float); anomaly_score = Column(Float); is_anomaly = Column(Boolean)
    health = Column(Float, nullable=True); health_band = Column(String(16))
    probabilities = Column(JSON); issues = Column(JSON); recommendation = Column(Text)


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, autoincrement=True)
    device_id = Column(String(64), ForeignKey("devices.id"), index=True)
    ts = Column(DateTime(timezone=True), default=utcnow, index=True)
    severity = Column(String(16))                       # info | warning | critical
    status = Column(String(32)); label = Column(String(64))
    message = Column(Text); recommendation = Column(Text)
    confidence = Column(Float); health = Column(Float, nullable=True)
    acknowledged = Column(Boolean, default=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
