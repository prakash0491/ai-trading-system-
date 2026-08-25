"""Time utilities for market hours and candle synchronization"""
import pytz
from datetime import datetime, time, timedelta
from typing import Optional

from app.config import get_settings


IST = pytz.timezone("Asia/Kolkata")


def now_ist() -> datetime:
    """Get current time in IST"""
    return datetime.now(IST)


def is_market_hours(settings=None) -> bool:
    """Check if current time is within market hours (09:15-15:15 IST)"""
    if settings is None:
        settings = get_settings()
    
    now = now_ist().time()
    market_open = time(9, 15)
    market_close = time(15, 15)
    
    return market_open <= now <= market_close


def get_candle_boundaries(
    current_time: datetime,
    interval_minutes: int,
    market_open: time = time(9, 15)
) -> tuple[datetime, datetime]:
    """
    Calculate the previous completed candle boundary and next boundary
    
    Returns:
        (previous_candle_end, next_candle_end)
    """
    # Ensure timezone aware
    if current_time.tzinfo is None:
        current_time = IST.localize(current_time)
    
    # Minutes since market open
    minutes_since_open = (current_time.hour - market_open.hour) * 60 + (current_time.minute - market_open.minute)
    
    if minutes_since_open < 0:
        # Before market open
        prev_boundary = IST.localize(datetime.combine(current_time.date(), market_open))
        next_boundary = prev_boundary + timedelta(minutes=interval_minutes)
        return prev_boundary, next_boundary
    
    # Completed intervals since open
    completed_intervals = minutes_since_open // interval_minutes
    
    prev_boundary = IST.localize(datetime.combine(current_time.date(), market_open)) + timedelta(minutes=completed_intervals * interval_minutes)
    next_boundary = prev_boundary + timedelta(minutes=interval_minutes)
    
    return prev_boundary, next_boundary


def round_to_candle_boundary(dt: datetime, interval_minutes: int) -> datetime:
    """Round datetime down to the nearest candle boundary"""
    if dt.tzinfo is None:
        dt = IST.localize(dt)
    
    minute = dt.minute
    rounded_minute = (minute // interval_minutes) * interval_minutes
    
    return dt.replace(minute=rounded_minute, second=0, microsecond=0)


def wait_until_next_candle(interval_minutes: int = 5) -> datetime:
    """
    Calculate seconds to wait until next candle boundary
    Returns the next boundary time
    """
    now = now_ist()
    _, next_boundary = get_candle_boundaries(now, interval_minutes)
    
    wait_seconds = (next_boundary - now).total_seconds()
    if wait_seconds > 0:
        import time as time_module
        time_module.sleep(wait_seconds)
    
    return next_boundary


def get_last_completed_candle_time(interval_minutes: int = 5) -> datetime:
    """Get the timestamp of the last completed candle"""
    now = now_ist()
    prev_boundary, _ = get_candle_boundaries(now, interval_minutes)
    return prev_boundary


def time_until_market_open() -> timedelta:
    """Time until next market open"""
    now = now_ist()
    today_open = IST.localize(datetime.combine(now.date(), time(9, 15)))
    
    if now < today_open:
        return today_open - now
    
    # Next trading day (simplified - doesn't handle weekends/holidays)
    next_day = now + timedelta(days=1)
    next_open = IST.localize(datetime.combine(next_day.date(), time(9, 15)))
    return next_open - now


def format_ist(dt: datetime) -> str:
    """Format datetime as IST string"""
    if dt.tzinfo is None:
        dt = IST.localize(dt)
    return dt.strftime("%Y-%m-%d %H:%M:%S %Z")